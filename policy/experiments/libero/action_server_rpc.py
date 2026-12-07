import pickle
import socket
import struct
from typing import Any


_HEADER = struct.Struct("!Q")


def _recvall(sock: socket.socket, nbytes: int) -> bytes:
    chunks = []
    remaining = nbytes
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError(f"Socket closed with {remaining} bytes remaining.")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def send_message(sock: socket.socket, payload: Any) -> None:
    data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(_HEADER.pack(len(data)))
    sock.sendall(data)


def recv_message(sock: socket.socket) -> Any:
    header = _recvall(sock, _HEADER.size)
    (size,) = _HEADER.unpack(header)
    data = _recvall(sock, size)
    return pickle.loads(data)


def request(host: str, port: int, payload: Any, timeout_s: float = 600.0) -> Any:
    with socket.create_connection((host, port), timeout=timeout_s) as sock:
        sock.settimeout(timeout_s)
        send_message(sock, payload)
        return recv_message(sock)
