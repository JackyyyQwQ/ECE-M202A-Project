"""Request a 250 ms PCM interval over macOS USB and verify its sample bytes."""

import argparse
import array
import fcntl
import os
import re
import select
import struct
import termios
import time
import tty
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class UsbReader:
    def __init__(self, fd):
        self.fd = fd
        self.buffer = bytearray()

    def fill(self, deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([self.fd], [], [], remaining)[0]:
            raise TimeoutError("Timed out waiting for Nano USB data")
        data = os.read(self.fd, 4096)
        if not data:
            raise OSError("Nano USB port disconnected")
        self.buffer.extend(data)

    def take(self, count, deadline):
        while len(self.buffer) < count:
            self.fill(deadline)
        data = bytes(self.buffer[:count])
        del self.buffer[:count]
        return data

    def line(self, deadline):
        while b"\n" not in self.buffer:
            if len(self.buffer) > 1024:
                raise ValueError("Unterminated USB header")
            self.fill(deadline)
        return self.take(self.buffer.index(b"\n") + 1, deadline)


@contextmanager
def open_usb(port):
    fd = os.open(port, os.O_RDWR | os.O_NONBLOCK | os.O_NOCTTY)
    try:
        tty.setraw(fd)
        attrs = termios.tcgetattr(fd)
        attrs[4] = attrs[5] = termios.B115200
        termios.tcsetattr(fd, termios.TCSANOW, attrs)
        fcntl.ioctl(fd, termios.TIOCMBIS, array.array("i", [termios.TIOCM_DTR]))
        yield UsbReader(fd)
    finally:
        os.close(fd)


def read_features(reader, line, deadline):
    fields = line.split()
    if len(fields) != 5 or fields[0] != b"FEAT":
        raise ValueError(f"Unexpected feature header: {line!r}")
    first, captured, ready_ms, size = map(int, fields[1:])
    if first < 0 or captured < first or ready_ms < 0 or size != 5 * 128:
        raise ValueError(f"Invalid feature metadata: {line!r}")
    return first, captured, ready_ms, reader.take(size, deadline)



def request(reader, request_id, first, count, timeout, on_feature=None):
    command = f"READ {request_id} {first} {count}\n".encode("ascii")
    begin = time.monotonic()
    deadline = begin + timeout
    if os.write(reader.fd, command) != len(command):
        raise OSError("Incomplete USB request write")
    payload = bytearray()
    wire_bytes = len(command)
    while True:
        line = reader.line(deadline)
        if line.startswith(b"FEAT ") and on_feature is not None:
            on_feature(line, deadline)
            continue
        wire_bytes += len(line)
        fields = line.split()
        if fields[:3] == [b"PCM", b"END", str(request_id).encode()] and len(fields) == 4:
            status = fields[3].decode("ascii")
            if status == "OK" and len(payload) != 2 * count:
                raise ValueError(f"Unexpected payload length for {status}")
            return status, bytes(payload) if status == "OK" else b"", (time.monotonic() - begin) * 1000, wire_bytes
        if len(fields) != 5 or fields[:3] != [b"PCM", b"DATA", str(request_id).encode()]:
            raise ValueError(f"Unexpected response header: {line!r}")
        offset, samples = map(int, fields[3:])
        if offset * 2 != len(payload) or not (0 < samples <= 256 and offset + samples <= count):
            raise ValueError(f"Invalid chunk offset or length: {line!r}")
        payload.extend(reader.take(2 * samples, deadline))
        wire_bytes += 2 * samples


def fixture_array(text, name):
    match = re.search(rf"{name}\[\]\s*=\s*\{{([^}}]+)\}}", text)
    if match is None:
        raise ValueError(f"No {name} array in the fixture")
    return [int(value.strip()) for value in match[1].split(",")]


def check_stream(reader, expected_pcm, fixture, timeout, with_request):
    reference = bytes(value & 255 for value in fixture_array(fixture, "expected_output"))
    received = 0
    previous_host = None
    previous_ready = None
    def on_feature(line, deadline):
        nonlocal received, previous_host, previous_ready
        first, captured, ready_ms, block = read_features(reader, line, deadline)
        size = len(block)
        if first != 4096 + received // 640 * 5120:
            raise ValueError(f"Unexpected feature interval: {line!r}")
        now = time.monotonic()
        expected = reference[received:received + size]
        signed = lambda value: (value + 128) % 256 - 128
        if len(expected) != size or any(abs(signed(a) - signed(b)) > 1 for a, b in zip(block, expected)):
            raise ValueError(f"Feature mismatch at sample {first}")
        host_gap = "-" if previous_host is None else f"{(now - previous_host) * 1000:.3f}"
        board_gap = "-" if previous_ready is None else str(ready_ms - previous_ready)
        print(f"feature_first={first} captured={captured} ready_ms={ready_ms} "
              f"board_gap_ms={board_gap} host_gap_ms={host_gap}", flush=True)
        received += size
        previous_host, previous_ready = now, ready_ms

    deadline = time.monotonic() + timeout
    while True:
        line = reader.line(deadline)
        if line == b"PCM STREAM_END PASS\n":
            break
        if line == b"PCM STREAM_END FAIL\n":
            raise ValueError("Nano reported a paced replay check failure")
        if not line.startswith(b"FEAT "):
            raise ValueError(f"Unexpected stream header: {line!r}")
        on_feature(line, deadline)
        if received == 640 and with_request:
            first, count = 2048, 4000
            status, payload, elapsed, wire_bytes = request(reader, 1, first, count, timeout, on_feature)
            if status != "OK" or payload != expected_pcm[2 * first:2 * (first + count)]:
                raise ValueError(f"Concurrent PCM retrieval failed ({status})")
            print(f"live_request=1 samples={count} wire_bytes={wire_bytes} rtt_ms={elapsed:.3f}", flush=True)
            deadline = time.monotonic() + timeout
    if received != len(reference):
        raise ValueError(f"Received {received} of {len(reference)} feature bytes")
    print("P13 USB STREAM PASS")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", help="Nano USB CDC port, e.g. /dev/cu.usbmodem1101")
    parser.add_argument("--fixture", type=Path, default=ROOT / "output/nano-probe/fixtures/ds_w0125_window2/pcm_fixture.h")
    parser.add_argument("--timeout", type=float, default=10)
    parser.add_argument("--stream", action="store_true", help="receive live feature batches and request PCM")
    parser.add_argument("--no-request", action="store_true", help="measure the stream without a PCM request")
    args = parser.parse_args()
    if args.no_request and not args.stream:
        parser.error("--no-request requires --stream")
    fixture = args.fixture.read_text()
    samples = fixture_array(fixture, "fixture_pcm")
    expected = struct.pack(f"<{len(samples)}h", *samples)
    with open_usb(args.port) as reader:
        deadline = time.monotonic() + args.timeout
        while True:
            line = reader.line(deadline)
            if line == b"PCM STREAM\n":
                if not args.stream:
                    raise ValueError("Start the receiver with --stream for this firmware")
                check_stream(reader, expected, fixture, args.timeout, not args.no_request)
                return
            if line.startswith(b"PCM READY "):
                if args.stream:
                    raise ValueError("This firmware supports the idle PCM probe. Flash the stream build.")
                captured, capacity = map(int, line.split()[2:])
                break
            if line.startswith(b"P13 PCM FAIL"):
                raise RuntimeError(line.decode().strip())
        if captured * 2 != len(expected) or captured <= capacity:
            raise ValueError("Board recording length or ring capacity does not match this probe")

        for request_id, first, count, expected_status, reference in (
            (1, captured - 4000, 4000, "OK", expected[-8000:]),
            (2, 0, 1, "OVERWRITTEN", b""),
            (3, captured, 1, "FUTURE", b""),
        ):
            status, pcm, elapsed_ms, wire_bytes = request(reader, request_id, first, count, args.timeout)
            if status != expected_status or pcm != reference:
                raise ValueError(f"Request {request_id}: unexpected status or PCM ({status})")
            print(f"request={request_id} status={status} samples={len(pcm) // 2} "
                  f"wire_bytes={wire_bytes} rtt_ms={elapsed_ms:.3f}")
        print("P13 USB PCM PASS")


if __name__ == "__main__":
    main()
