"""A store that memorises exactly: whole colour components kept as PNG.

The frame-component coder with lossless snippets.  Measures, on real files:
  - the store and key for a film, and that the film comes back bit for bit;
  - that adding a second film leaves the first one's key valid and its
    frames exact (no interference);
  - that every snippet belongs to a known film, and that removing the second
    film's snippets returns the store to its earlier size with the first
    film still exact;
  - what two lossless coders that use prediction need for the same frames.

    python experiments/lossless_store.py FILM FILM2 WORKDIR OUT.jsonl
        [--seconds 180] [--start2 120]

WORKDIR receives the store (several GB) and is emptied afterwards.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from tradeoff_tiles import GEOMETRY, pack_key, read_frames


def to_png(rgb):
    return [cv2.imencode(".png", np.ascontiguousarray(rgb[:, :, c]),
                         [cv2.IMWRITE_PNG_COMPRESSION, 6])[1].tobytes()
            for c in range(3)]


class Store:
    """Append-only file of snippets; a snippet's number is its position."""

    def __init__(self, path):
        self.blob = open(path, "w+b")
        self.offsets = [0]
        self.film = []   # which film stored each snippet
        self.exact = {}

    def add(self, data, film):
        digest = hashlib.blake2b(data, digest_size=16).digest()
        sid = self.exact.get(digest)
        if sid is not None:
            return sid, False
        sid = len(self.film)
        self.blob.seek(self.offsets[-1])
        self.blob.write(data)
        self.offsets.append(self.offsets[-1] + len(data))
        self.film.append(film)
        self.exact[digest] = sid
        return sid, True

    def get(self, sid):
        self.blob.seek(self.offsets[sid])
        data = self.blob.read(self.offsets[sid + 1] - self.offsets[sid])
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)

    @property
    def bytes(self):
        return self.offsets[-1]

    def forget(self, film):
        """Remove the snippets a film added (they are the last ones)."""
        first = self.film.index(film)
        assert all(f == film for f in self.film[first:])
        self.exact = {d: s for d, s in self.exact.items() if s < first}
        del self.film[first:], self.offsets[first + 1:]
        self.blob.truncate(self.offsets[-1])
        self.blob.flush()


def insert(frames, store, film, workers):
    ids, new, started = [], 0, time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for pngs in pool.map(to_png, frames, chunksize=8):
            row = []
            for data in pngs:
                sid, added = store.add(data, film)
                new += added
                row.append(sid)
            ids.append(row)
    store.blob.flush()
    return ids, new, time.time() - started


def wrong_frames(frames, ids, store):
    """Frames that do not come back bit for bit from key and store."""
    wrong = 0
    for rgb, row in zip(frames, ids):
        back = np.dstack([store.get(s) for s in row])
        wrong += not np.array_equal(back, rgb)
    return wrong


def reference(frames, codec_args, path):
    g = GEOMETRY
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "%dx%d" % (g.width, g.height), "-r", str(g.fps), "-i", "-",
           *codec_args, path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for rgb in frames:
        proc.stdin.write(rgb.tobytes())
    proc.stdin.close()
    proc.wait()
    size = os.path.getsize(path)
    os.remove(path)
    return size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("film")
    ap.add_argument("film2")
    ap.add_argument("workdir")
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=180.0)
    ap.add_argument("--start2", type=float, default=120.0)
    ap.add_argument("-j", "--workers", type=int, default=6)
    args = ap.parse_args()
    os.makedirs(args.workdir, exist_ok=True)
    store = Store(os.path.join(args.workdir, "store.bin"))

    def first():
        return read_frames(args.film, 0, args.seconds)

    def second():
        return read_frames(args.film2, args.start2, args.seconds)

    row = {}
    ids1, new1, t1 = insert(first(), store, 0, args.workers)
    key1 = pack_key(ids1)
    row.update(frames=len(ids1), raw_bytes=len(ids1) * GEOMETRY.width
               * GEOMETRY.height * 3, store_bytes=store.bytes,
               key_bytes=len(key1), new=new1, references=3 * len(ids1),
               insert_fps=len(ids1) / t1,
               wrong_frames=wrong_frames(first(), ids1, store))
    print("film 1: store %.1f MB, key %.1f KB, %d of %d snippets new, "
          "%.0f frames/s, %d frames differ" % (
              store.bytes / 1e6, len(key1) / 1e3, new1, 3 * len(ids1),
              row["insert_fps"], row["wrong_frames"]), flush=True)

    before = store.bytes
    ids2, new2, t2 = insert(second(), store, 1, args.workers)
    from_first = sum(store.film[s] == 0 for r in ids2 for s in r)
    row.update(frames2=len(ids2), store_bytes_both=store.bytes,
               key2_bytes=len(pack_key(ids2)), new2=new2,
               second_from_first=from_first,
               wrong_frames2=wrong_frames(second(), ids2, store),
               wrong_frames_after_adding=wrong_frames(first(), ids1, store))
    print("film 2 added: store %.1f MB (+%.1f), %d references to film 1's "
          "snippets; film 2 differs in %d frames, film 1 in %d" % (
              store.bytes / 1e6, (store.bytes - before) / 1e6, from_first,
              row["wrong_frames2"], row["wrong_frames_after_adding"]),
          flush=True)

    store.forget(1)
    row.update(store_bytes_after_forgetting=store.bytes,
               wrong_frames_after_forgetting=wrong_frames(first(), ids1, store))
    print("film 2 forgotten: store %.1f MB, film 1 differs in %d frames" % (
        store.bytes / 1e6, row["wrong_frames_after_forgetting"]), flush=True)

    row["x264_lossless_bytes"] = reference(
        first(), ["-c:v", "libx264rgb", "-preset", "medium", "-qp", "0"],
        os.path.join(args.workdir, "ref.mkv"))
    row["ffv1_bytes"] = reference(
        first(), ["-c:v", "ffv1", "-level", "3", "-g", "48"],
        os.path.join(args.workdir, "ref.mkv"))
    print("lossless x264 %.1f MB, FFV1 %.1f MB, raw %.1f MB" % (
        row["x264_lossless_bytes"] / 1e6, row["ffv1_bytes"] / 1e6,
        row["raw_bytes"] / 1e6), flush=True)

    with open(args.out, "a") as f:
        f.write(json.dumps(row) + "\n")
    store.blob.close()
    shutil.rmtree(args.workdir)


if __name__ == "__main__":
    main()
