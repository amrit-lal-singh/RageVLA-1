"""Lightweight socket protocol (JSON header + raw numpy array bytes, no pickle)."""
import json
import struct
import numpy as np


def _exact(sock, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        c = sock.recv(min(n - len(buf), 1 << 20))
        if not c:
            raise ConnectionError("socket closed")
        buf += c
    return bytes(buf)


def send(sock, d: dict) -> None:
    meta, bufs = {}, []
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            b = np.ascontiguousarray(v).tobytes()
            meta[k] = ["a", str(v.dtype), list(v.shape), len(b)]
            bufs.append(b)
        else:
            meta[k] = ["j", v]
    h = json.dumps(meta).encode()
    sock.sendall(struct.pack("!I", len(h)) + h + b"".join(bufs))


def recv(sock) -> dict:
    (hl,) = struct.unpack("!I", _exact(sock, 4))
    meta = json.loads(_exact(sock, hl).decode())
    d = {}
    for k, m in meta.items():
        if m[0] == "a":
            d[k] = np.frombuffer(_exact(sock, m[3]), dtype=np.dtype(m[1])).reshape(m[2]).copy()
        else:
            d[k] = m[1]
    return d
