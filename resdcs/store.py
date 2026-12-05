"""The shared resource: a repository of snippets addressed by 24-bit numbers.

A snippet is either
  * one colour component (R, G or B) of one video frame, stored as a
    grayscale JPEG, or
  * the audio belonging to one frame (1/fps second of 16-bit mono PCM).

Encoder and decoder both hold a copy of the store.  A movie "key" is nothing
more than a sequence of snippet numbers.

On disk a store is a directory:

  meta.json      frame geometry, fps, audio rate, capacity, store id
  snippets.bin   all snippet payloads, concatenated
  index.bin      16 bytes per snippet: offset (u64), length (u32), kind (u8)
  hashes.bin     encoder side only: 16-byte digest per snippet (exact reuse)
  sigs.bin       encoder side only: 16x16 thumbnail per video snippet
                 (near-duplicate reuse)

A decoder only needs the first three files.
"""

import hashlib
import json
import mmap
import os
import struct
import uuid

import numpy as np

VIDEO = 0
AUDIO = 1

ID_BITS = 24
MAX_SNIPPETS = 1 << ID_BITS

SIG_SIDE = 16
SIG_LEN = SIG_SIDE * SIG_SIDE

_INDEX = struct.Struct("<QIB3x")
_INDEX_DTYPE = np.dtype(
    [("offset", "<u8"), ("length", "<u4"), ("kind", "u1"), ("pad", "V3")]
)
_SIG_DTYPE = np.dtype([("id", "<u4"), ("sig", "u1", (SIG_LEN,))])

DEFAULTS = dict(
    width=680,
    height=550,
    fps=24,
    audio_rate=24000,
    capacity_bytes=4_000_000_000,
)


class StoreFull(Exception):
    pass


def _digest(kind, data):
    return hashlib.blake2b(bytes([kind]) + bytes(data), digest_size=16).digest()


class Store:
    def __init__(self, path, writable=False):
        self.path = path
        self.writable = writable
        with open(os.path.join(path, "meta.json")) as f:
            self.meta = json.load(f)
        self.width = self.meta["width"]
        self.height = self.meta["height"]
        self.fps = self.meta["fps"]
        self.audio_rate = self.meta["audio_rate"]
        self.capacity_bytes = self.meta["capacity_bytes"]
        self.store_id = uuid.UUID(self.meta["store_id"]).bytes
        if self.audio_rate % self.fps:
            raise ValueError("audio_rate must be a multiple of fps")
        self.samples_per_frame = self.audio_rate // self.fps

        index = np.fromfile(self._p("index.bin"), dtype=_INDEX_DTYPE)
        self._offsets = index["offset"].tolist()
        self._lengths = index["length"].tolist()
        self._kinds = index["kind"].tolist()
        self.size_bytes = os.path.getsize(self._p("snippets.bin"))

        self._mmap = None
        self._data_fd = None
        if writable:
            self._open_writer()
        elif self.size_bytes:
            with open(self._p("snippets.bin"), "rb") as f:
                self._mmap = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

    # ------------------------------------------------------------------ setup

    @classmethod
    def create(cls, path, **settings):
        meta = dict(DEFAULTS)
        meta.update({k: v for k, v in settings.items() if v is not None})
        meta["store_id"] = str(uuid.uuid4())
        meta["format"] = 1
        os.makedirs(path, exist_ok=True)
        if os.path.exists(os.path.join(path, "meta.json")):
            raise FileExistsError("store already exists: %s" % path)
        with open(os.path.join(path, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        for name in ("snippets.bin", "index.bin", "hashes.bin", "sigs.bin"):
            open(os.path.join(path, name), "wb").close()
        return cls(path, writable=True)

    @classmethod
    def open_or_create(cls, path, **settings):
        if os.path.exists(os.path.join(path, "meta.json")):
            return cls(path, writable=True)
        return cls.create(path, **settings)

    def _p(self, name):
        return os.path.join(self.path, name)

    def _open_writer(self):
        n = len(self._offsets)
        hashes = np.fromfile(self._p("hashes.bin"), dtype="V16")
        if len(hashes) != n:
            raise IOError("hashes.bin does not match index.bin; store is damaged")
        self._by_hash = {h.tobytes(): i for i, h in enumerate(hashes)}

        sigs = np.fromfile(self._p("sigs.bin"), dtype=_SIG_DTYPE)
        self._sig_rows = len(sigs)
        cap = max(1024, 2 * self._sig_rows)
        self._sigs = np.zeros((cap, SIG_LEN), dtype=np.uint8)
        self._sigs[: self._sig_rows] = sigs["sig"]
        self._sig_ids = sigs["id"].tolist()
        self._buckets = {}
        for row in range(self._sig_rows):
            key = int(self._sigs[row].mean())
            self._buckets.setdefault(key, []).append(row)

        self._data_fd = os.open(self._p("snippets.bin"), os.O_RDWR | os.O_APPEND)
        self._index_f = open(self._p("index.bin"), "ab")
        self._hash_f = open(self._p("hashes.bin"), "ab")
        self._sig_f = open(self._p("sigs.bin"), "ab")

    def close(self):
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        if self._data_fd is not None:
            os.close(self._data_fd)
            self._data_fd = None
            for f in (self._index_f, self._hash_f, self._sig_f):
                f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------ read

    def __len__(self):
        return len(self._offsets)

    def kind(self, sid):
        return self._kinds[sid]

    def length(self, sid):
        return self._lengths[sid]

    def get(self, sid):
        """Return the payload of snippet number `sid`."""
        offset, length = self._offsets[sid], self._lengths[sid]
        if self._mmap is not None:
            return self._mmap[offset : offset + length]
        fd = self._data_fd
        if fd is None:
            raise IOError("store is empty or closed")
        return os.pread(fd, length, offset)

    def counts(self):
        video = sum(1 for k in self._kinds if k == VIDEO)
        return video, len(self._kinds) - video

    # ------------------------------------------------------------------ write

    def find_exact(self, kind, data):
        return self._by_hash.get(_digest(kind, data))

    def candidates(self, sig, tol, limit=2, average=False):
        """Video snippets whose thumbnail differs from `sig` by at most `tol`
        grey levels in every cell (or, with `average`, on average over the
        cells, which lets through far more), most similar first."""
        sig = np.asarray(sig, dtype=np.uint8).reshape(SIG_LEN)
        mean = float(sig.mean())
        rows = []
        for key in range(int(mean - tol), int(mean + tol) + 1):
            rows.extend(self._buckets.get(key, ()))
        if not rows:
            return []
        rows = np.asarray(rows)
        diff = np.abs(self._sigs[rows].astype(np.int16) - sig.astype(np.int16))
        ok = (diff.mean(axis=1) if average else diff.max(axis=1)) <= tol
        if not ok.any():
            return []
        rows, cost = rows[ok], diff[ok].sum(axis=1)
        order = np.argsort(cost, kind="stable")[:limit]
        return [self._sig_ids[r] for r in rows[order]]

    def add(self, kind, data, sig=None):
        """Append a snippet and return its number."""
        if not self.writable:
            raise IOError("store opened read-only")
        sid = len(self._offsets)
        if sid >= MAX_SNIPPETS:
            raise StoreFull("all %d snippet numbers are in use" % MAX_SNIPPETS)
        if self.size_bytes + len(data) > self.capacity_bytes:
            raise StoreFull(
                "store capacity of %d bytes reached" % self.capacity_bytes
            )
        offset = self.size_bytes
        os.write(self._data_fd, data)
        self.size_bytes += len(data)
        self._offsets.append(offset)
        self._lengths.append(len(data))
        self._kinds.append(kind)
        self._index_f.write(_INDEX.pack(offset, len(data), kind))
        digest = _digest(kind, data)
        self._hash_f.write(digest)
        self._by_hash[digest] = sid

        if kind == VIDEO and sig is not None:
            sig = np.asarray(sig, dtype=np.uint8).reshape(SIG_LEN)
            row = self._sig_rows
            if row == len(self._sigs):
                grown = np.zeros((2 * row, SIG_LEN), dtype=np.uint8)
                grown[:row] = self._sigs
                self._sigs = grown
            self._sigs[row] = sig
            self._sig_ids.append(sid)
            self._sig_rows += 1
            self._buckets.setdefault(int(sig.mean()), []).append(row)
            self._sig_f.write(struct.pack("<I", sid) + sig.tobytes())
        return sid
