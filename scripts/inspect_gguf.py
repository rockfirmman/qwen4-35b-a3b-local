#!/usr/bin/env python3
"""Print GGUF metadata keys and tensor names (stdlib only).

Useful for verifying a Qwen4 quant before loading it:
    python scripts/inspect_gguf.py models/.../xxx-00001-of-00002.gguf
"""
import struct
import sys


class Reader:
    def __init__(self, f):
        self.f = f

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError("unexpected end of file")
        return b

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def i8(self):
        return struct.unpack("<b", self.read(1))[0]

    def string(self):
        n = self.u64()
        return self.read(n).decode("utf-8", "replace")


def value(r, t):
    if t == 0:
        return r.read(1)[0]
    if t == 1:
        return r.i8()
    if t == 2:
        return struct.unpack("<H", r.read(2))[0]
    if t == 3:
        return struct.unpack("<h", r.read(2))[0]
    if t == 4:
        return r.u32()
    if t == 5:
        return struct.unpack("<i", r.read(4))[0]
    if t == 6:
        return struct.unpack("<f", r.read(4))[0]
    if t == 7:
        return r.read(1)[0] != 0
    if t == 8:
        return r.string()
    if t == 9:
        et = r.u32()
        n = r.u64()
        return [value(r, et) for _ in range(n)]
    if t == 10:
        return r.u64()
    if t == 11:
        return struct.unpack("<q", r.read(8))[0]
    if t == 12:
        return struct.unpack("<d", r.read(8))[0]
    raise ValueError(f"unknown gguf value type {t}")


def main(path):
    with open(path, "rb") as f:
        r = Reader(f)
        magic = r.read(4)
        if magic != b"GGUF":
            raise SystemExit("not a GGUF file")
        version = r.u32()
        n_tensors = r.u64()
        n_kv = r.u64()
        print(f"GGUF v{version}, {n_tensors} tensors, {n_kv} metadata keys")

        meta = {}
        for _ in range(n_kv):
            key = r.string()
            t = r.u32()
            meta[key] = value(r, t)

        wanted = [k for k in meta if any(s in k for s in
                  ("arch", "context", "block_count", "expert", "head_count", "embedding_length", "token_embd", "general."))]
        for k in wanted:
            v = meta[k]
            if isinstance(v, list) and len(v) > 8:
                v = v[:8] + ["..."]
            print(f"{k} = {v}")

        names = []
        for _ in range(n_tensors):
            name = r.string()
            n_dims = r.u32()
            r.read(8 * n_dims)
            r.u32()  # ggml type
            r.u64()  # offset
            names.append(name)

        print("\ntensors:")
        for n in names:
            print("  " + n)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: inspect_gguf.py <file.gguf>")
    main(sys.argv[1])
