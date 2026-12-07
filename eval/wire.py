"""Tiny socket protocol between the simulator workers (libero env, python 3.8, numpy 1.x) and the policy server (vla_train env, python 3.11): a JSON header + raw array bytes.
No pickle, so the two environments never have to agree on a numpy version. send(sock, dict) / recv(sock) -> dict; values are numpy arrays or JSON-able scalars/strings/lists."""
import json, struct
import numpy as np


def _exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        c = sock.recv(min(n - len(buf), 1 << 20))
        if not c: raise ConnectionError("socket closed")
        buf += c
    return bytes(buf)


def send(sock, d):
    meta, bufs = {}, []
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            b = np.ascontiguousarray(v).tobytes(); meta[k] = ["a", str(v.dtype), list(v.shape), len(b)]; bufs.append(b)
        else: meta[k] = ["j", v]
    h = json.dumps(meta).encode(); sock.sendall(struct.pack("!I", len(h)) + h + b"".join(bufs))


def recv(sock):
    (hl,) = struct.unpack("!I", _exact(sock, 4)); meta = json.loads(_exact(sock, hl).decode()); d = {}
    for k, m in meta.items():
        if m[0] == "a": d[k] = np.frombuffer(_exact(sock, m[3]), dtype=np.dtype(m[1])).reshape(m[2]).copy()
        else: d[k] = m[1]
    return d
