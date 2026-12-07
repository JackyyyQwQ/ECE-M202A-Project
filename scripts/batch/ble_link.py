"""Carry the frozen receiver byte stream over Nordic UART Service on macOS."""
import asyncio
from concurrent.futures import Future
from contextlib import contextmanager
import socket
import threading

SERVICE = "6e400001-b5a3-f393-e0a9-e50e24dcca9e"
RX = SERVICE.replace("0001-", "0002-")
TX = SERVICE.replace("0001-", "0003-")


async def bridge(sock, ready, stats):
    from bleak import BleakClient, BleakScanner
    device = await BleakScanner.find_device_by_filter(
        lambda dev, ad: ad.local_name == "P13-Nano" and SERVICE in ad.service_uuids,
        timeout=12, service_uuids=[SERVICE])
    if device is None:
        raise TimeoutError("P13-Nano did not advertise the Nordic UART Service")
    loop = asyncio.get_running_loop()
    sock.setblocking(False)
    incoming = asyncio.Queue(maxsize=256)
    disconnected = asyncio.Event()

    def notify(_, data):
        try:
            incoming.put_nowait(bytes(data))
            stats["notification_bytes"] += len(data)
            stats["notifications"] += 1
        except asyncio.QueueFull:
            disconnected.set()

    async def forward_notifications():
        while True:
            await loop.sock_sendall(sock, await incoming.get())

    async with BleakClient(device, disconnected_callback=lambda _: disconnected.set()) as client:
        async def forward_requests():
            while True:
                data = await loop.sock_recv(sock, 20)
                if not data:
                    return
                await client.write_gatt_char(RX, data, response=True)
                stats["request_command_bytes"] += len(data)

        await client.start_notify(TX, notify)
        await client.write_gatt_char(RX, b"G", response=True)
        ready.set_result(True)
        tasks = [asyncio.create_task(coro) for coro in
                 (forward_notifications(), forward_requests(), disconnected.wait())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
            if disconnected.is_set():
                raise ConnectionError("BLE disconnected or its notification queue overflowed")
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


@contextmanager
def open_ble():
    from pcm_usb_probe import UsbReader
    local, remote = socket.socketpair()
    ready = Future()
    errors = []
    stats = {"notifications": 0, "notification_bytes": 0, "request_command_bytes": 0}

    def worker():
        try:
            asyncio.run(bridge(remote, ready, stats))
        except Exception as exc:
            errors.append(exc)
            if not ready.done():
                ready.set_exception(exc)
        finally:
            remote.close()

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        ready.result(timeout=28)
        yield UsbReader(local.fileno()), stats
    finally:
        local.close()
        thread.join(timeout=6)
    if thread.is_alive():
        raise TimeoutError("BLE bridge did not close")
    if errors:
        raise errors[0]
