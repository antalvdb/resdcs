"""The key: what would go on the chipcard.

A key is a sequence of frames; each frame is four 24-bit snippet numbers
(R, G, B, audio) pointing into the shared store.  In raw form that is
12 bytes per frame.  The sequence can additionally be compressed losslessly:
each of the four streams is delta-coded, split into byte planes and passed
through LZMA.
"""

import lzma
import struct

import numpy as np

from .store import MAX_SNIPPETS

MAGIC = b"SDCK"
VERSION = 1
RAW = 0
DELTA_LZMA = 1

_HEADER = struct.Struct("<4sBBHI16s")

STREAMS = 4  # R, G, B, audio
BYTES_PER_FRAME = STREAMS * 3


class Key:
    def __init__(self, ids, store_id):
        ids = np.asarray(ids, dtype=np.uint32).reshape(-1, STREAMS)
        if ids.size and int(ids.max()) >= MAX_SNIPPETS:
            raise ValueError("snippet number does not fit in 24 bits")
        self.ids = ids
        self.store_id = bytes(store_id)

    def __len__(self):
        return len(self.ids)

    @property
    def raw_size(self):
        """Size in bytes of the uncompressed 24-bit index sequence."""
        return len(self.ids) * BYTES_PER_FRAME

    # ---------------------------------------------------------------- packing

    def _raw_payload(self):
        b = np.ascontiguousarray(self.ids, dtype="<u4").view(np.uint8)
        b = b.reshape(-1, STREAMS, 4)
        return b[:, :, :3].tobytes()

    def _compressed_payload(self):
        streams = self.ids.T.astype(np.int64)  # (4, n)
        delta = np.diff(streams, axis=1, prepend=0) % MAX_SNIPPETS
        b = np.ascontiguousarray(delta, dtype="<u4").view(np.uint8)
        b = b.reshape(STREAMS, -1, 4)
        planes = np.ascontiguousarray(b[:, :, :3].transpose(0, 2, 1))
        return lzma.compress(
            planes.tobytes(),
            format=lzma.FORMAT_XZ,
            check=lzma.CHECK_CRC32,
            preset=9 | lzma.PRESET_EXTREME,
        )

    def to_bytes(self, compress=True):
        payload = self._compressed_payload() if compress else self._raw_payload()
        encoding = DELTA_LZMA if compress else RAW
        header = _HEADER.pack(
            MAGIC, VERSION, encoding, 0, len(self.ids), self.store_id
        )
        return header + payload

    @classmethod
    def from_bytes(cls, blob):
        magic, version, encoding, _, n, store_id = _HEADER.unpack_from(blob)
        if magic != MAGIC or version != VERSION:
            raise ValueError("not an SDCS key")
        payload = blob[_HEADER.size :]
        if encoding == RAW:
            b = np.frombuffer(payload, dtype=np.uint8).reshape(n, STREAMS, 3)
            full = np.zeros((n, STREAMS, 4), dtype=np.uint8)
            full[:, :, :3] = b
            ids = full.view("<u4").reshape(n, STREAMS)
        elif encoding == DELTA_LZMA:
            planes = np.frombuffer(lzma.decompress(payload), dtype=np.uint8)
            planes = planes.reshape(STREAMS, 3, n).transpose(0, 2, 1)
            full = np.zeros((STREAMS, n, 4), dtype=np.uint8)
            full[:, :, :3] = planes
            delta = full.view("<u4").reshape(STREAMS, n).astype(np.int64)
            ids = (np.cumsum(delta, axis=1) % MAX_SNIPPETS).T
        else:
            raise ValueError("unknown key encoding %d" % encoding)
        return cls(ids, store_id)

    def save(self, path, compress=True):
        blob = self.to_bytes(compress)
        with open(path, "wb") as f:
            f.write(blob)
        return len(blob)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            return cls.from_bytes(f.read())
