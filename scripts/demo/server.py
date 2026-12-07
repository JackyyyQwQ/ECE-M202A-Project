"""Local web interface for the physical Nano replay runner."""
import argparse
from collections import defaultdict
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
from urllib.parse import urlsplit
from uuid import uuid4
import wave

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/raw/dcase2019_public_eval"
RUNS = ROOT / "output/web-demo"
MIN_SECONDS = 9.584


def catalog():
    labels = defaultdict(list)
    with (DATA / "public.tsv").open() as file:
        for row in csv.DictReader(file, delimiter="\t"):
            events = labels[row["filename"]]
            if row["event_label"]:
                events.append({"name": row["event_label"], "start": float(row["onset"]), "end": float(row["offset"])})
    clips = []
    for name, events in sorted(labels.items()):
        path = DATA / "wav" / name
        if not path.is_file() or path.name != name:
            continue
        with wave.open(str(path)) as wav:
            seconds = wav.getnframes() / wav.getframerate()
        clips.append({"id": len(clips), "name": name, "seconds": seconds, "events": events,
                      "eligible": seconds >= MIN_SECONDS})
    return clips


class DemoServer(ThreadingHTTPServer):
    def __init__(self, address, serial_port):
        self.clips = catalog()
        self.serial_port = serial_port
        self.lock = threading.Lock()
        self.job = None
        super().__init__(address, Handler)

    def start_run(self, clip, link):
        with self.lock:
            if self.job and self.job["process"].poll() is None:
                return self.job["id"], False
            job_id = uuid4().hex
            dest = RUNS / job_id
            RUNS.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, "-u", str(ROOT / "scripts/batch/run.py"),
                   "--port", self.serial_port, "--link", link, "--annotations",
                   str(DATA / "public.tsv"), "--out", str(dest), str(DATA / "wav" / clip["name"])]
            mpl = RUNS / "matplotlib"
            mpl.mkdir(exist_ok=True)
            env = dict(os.environ, MPLCONFIGDIR=str(mpl))
            with (RUNS / f"{job_id}.log").open("xb") as log:
                process = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            self.job = {"id": job_id, "process": process, "clip": clip, "link": link}
            return job_id, True


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, code=200):
        raw = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def local_host(self):
        port = self.server.server_port
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def do_GET(self):
        if not self.local_host():
            return self.reply({"error": "Use the demo's localhost URL."}, 403)
        path = urlsplit(self.path).path
        if path in ("/", "/app.js", "/style.css"):
            name, mime = {"/": ("index.html", "text/html; charset=utf-8"),
                          "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                          "/style.css": ("style.css", "text/css; charset=utf-8")}[path]
            content = Path(__file__).with_name(name).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        elif path == "/api/catalog":
            return self.reply({"clips": self.server.clips, "port": self.server.serial_port,
                               "connected": Path(self.server.serial_port).exists(),
                               "firmware": (ROOT / "output/batch-ble/zephyr.bin").is_file()})
        elif path == "/api/latest":
            job = self.server.job
            if job:
                return self.reply({"id": job["id"]})
            completed = [p for p in RUNS.glob("*/paired.json")
                         if re.fullmatch(r"[0-9a-f]{32}", p.parent.name)]
            return self.reply({"id": max(completed, key=lambda p: p.stat().st_mtime).parent.name if completed else None})
        elif match := re.fullmatch(r"/audio/(\d{1,4})", path):
            index = int(match[1])
            if index < len(self.server.clips):
                return self.audio(DATA / "wav" / self.server.clips[index]["name"])
        elif match := re.fullmatch(r"/api/run/([0-9a-f]{32})", path):
            job = self.server.job
            if job and job["id"] == match[1]:
                return self.run_status(job)
            summary = RUNS / match[1] / "paired.json"
            if summary.is_file():
                result = json.loads(summary.read_text())
                clip = next((c for c in self.server.clips
                             if c["name"] == result["planned_recordings"][0]), None)
                if clip:
                    return self.run_status({"id": match[1], "process": None, "clip": clip,
                                            "link": result["transport"]})
        else:
            return self.reply({"error": "Not found"}, 404)
        return self.reply({"error": "Not found"}, 404)

    def do_POST(self):
        if self.path != "/api/run" or not self.local_host() or self.headers.get("Origin") != f"http://{self.headers.get('Host')}":
            return self.reply({"error": "Open the local demo to start a run."}, 403)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024 or self.headers.get_content_type() != "application/json":
                raise ValueError()
            body = json.loads(self.rfile.read(length))
            index, link = body["clip"], body["link"]
            if type(index) is not int or not 0 <= index < len(self.server.clips) or link not in ("usb", "ble"):
                raise ValueError()
        except (ValueError, TypeError, KeyError):
            return self.reply({"error": "Choose a recording and a link."}, 400)
        clip = self.server.clips[index]
        if not clip["eligible"]:
            return self.reply({"error": "This firmware requires a 9.584-second excerpt."}, 422)
        if not Path(self.server.serial_port).exists():
            return self.reply({"error": "Connect the Nano and check its USB port."}, 409)
        job_id, started = self.server.start_run(clip, link)
        return self.reply({"id": job_id, "started": started}, 202 if started else 200)

    def run_status(self, job):
        dest = RUNS / job["id"]
        log = (RUNS / f'{job["id"]}.log').read_text(errors="replace")
        rc = job["process"].poll() if job["process"] is not None else 0
        policy = next((line.rsplit(" ", 1)[1] for line in reversed(log.splitlines())
                       if line.startswith(job["clip"]["name"] + " ")), None)
        report = {"state": "running" if rc is None else "done" if rc == 0 else "failed",
                  "policy": policy, "clip": job["clip"], "link": job["link"]}
        if rc is not None:
            summary = dest / "paired.json"
            if summary.is_file():
                report["summary"] = json.loads(summary.read_text())
            report["traces"] = {}
            for name in ("REPORT", "V1.3"):
                path = dest / f"0000-{name}.json"
                if path.is_file():
                    trace = json.loads(path.read_text())
                    report["traces"][name] = {k: trace[k] for k in
                        ("events", "frames", "actions", "refinements", "coverage_samples", "sample_rate_hz")}
            if rc != 0:
                report["error"] = next((line for line in reversed(log.splitlines())
                                        if line.startswith(("ValueError:", "TimeoutError:", "OSError:", "ConnectionError:"))),
                                       "The runner ended before both policies completed.")
        return self.reply(report)

    def audio(self, path):
        total = path.stat().st_size
        start, end = 0, total - 1
        byte_range = self.headers.get("Range")
        if byte_range:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", byte_range)
            if match and (match[1] or match[2]):
                if match[1]:
                    start = int(match[1])
                    end = min(end, int(match[2])) if match[2] else end
                else:
                    start = max(0, total - int(match[2]))
            else:
                start = total
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{total}")
                self.end_headers()
                return
        self.send_response(206 if byte_range else 200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if byte_range:
            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
        self.end_headers()
        with path.open("rb") as src:
            src.seek(start)
            self.wfile.write(src.read(end - start + 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765, help="localhost HTTP port")
    parser.add_argument("--serial-port", default="/dev/cu.usbmodem101")
    args = parser.parse_args()
    with DemoServer(("127.0.0.1", args.port), args.serial_port) as server:
        print(f"Local demo: http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
