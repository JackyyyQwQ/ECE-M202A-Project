"""Exercise the batch loader handshake using a local full-duplex connection."""
from pathlib import Path
import socket
import sys
import threading
import unittest
import zlib

from run import upload
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "receiver"))
from pcm_usb_probe import UsbReader


class UploadTest(unittest.TestCase):
    def compare(self, cached, link="usb"):
        blob = bytes(range(252)) * 5
        host, device = socket.socketpair()
        self.addCleanup(host.close)
        self.addCleanup(device.close)
        device.settimeout(3)
        received = bytearray()
        commands = []

        def board():
            with device.makefile("rb") as src:
                device.sendall(f"P13 BATCH 1 {len(blob)}\n".encode())
                commands.append(src.readline())
                if not cached:
                    for start in range(0, len(blob), 512):
                        device.sendall(f"SEND {start}\n".encode())
                        received.extend(src.read(min(512, len(blob) - start)))
                device.sendall(b"LOADED\n")

        worker = threading.Thread(target=board)
        worker.start()
        count = upload(UsbReader(host.fileno()), blob, link)
        worker.join(3)
        self.assertFalse(worker.is_alive())
        prefix = "BLE " if link == "ble" else ""
        self.assertEqual(commands, [f"{prefix}LOAD {len(blob)} {zlib.crc32(blob):08x}\n".encode()])
        self.assertEqual(received, b"" if cached else blob)
        self.assertEqual(count, len(received))

    def test_ble_selection(self):
        self.compare(True, "ble")

    def test_new_recording(self):
        self.compare(False)

    def test_reuse_recording(self):
        self.compare(True)


if __name__ == "__main__":
    unittest.main()
