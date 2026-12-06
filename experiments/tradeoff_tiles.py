"""Store size against key size at equal quality: stores that grow.

The frame-component coder keeps one JPEG snippet per colour component of a
frame.  Here a component is cut into a grid of tiles (1x1 is the original
coder, 8x8 gives tiles of 85x69 pixels) and every tile is a snippet with its
own 24-bit number.  As in the original, a tile is taken from the store when
an exact or near duplicate is there (any position, any earlier frame) and
added otherwise.  The JPEG quality is tuned until the mean PSNR hits a
target, so that the grids can be compared at equal quality.

A second film can be encoded after the first to see how many of its tiles
come from the first film's.

    python experiments/tradeoff_tiles.py FILM OUT.jsonl [--then FILM2]
        [--target 36] [--grids 1 2 4 8] [--seconds 180] [--start2 120]

Nothing is written but the results: the store is kept in memory.
"""

import argparse
import hashlib
import json
import lzma
import subprocess
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import cv2
import numpy as np

from resdcs import codec

GEOMETRY = SimpleNamespace(width=680, height=550, fps=24)
SLACK = 1.5  # a stored tile may be this many dB worse than a fresh one
TOLERANCE = 3  # thumbnail cells may differ by this many grey levels
CHECK = 2  # stored tiles compared in full per new tile
DARK = 16  # tiles with a lower mean count as black


def read_frames(src, start, seconds):
    g = GEOMETRY
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-ss", str(start), "-i", src,
           "-an", "-vf", codec._video_filter(g),
           "-frames:v", str(int(seconds * g.fps)),
           "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL)
    size = g.width * g.height * 3
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape(g.height, g.width, 3)
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def tiles_of(grid):
    """Slices of the grid's tiles, row by row."""
    ys = np.linspace(0, GEOMETRY.height, grid + 1).round().astype(int)
    xs = np.linspace(0, GEOMETRY.width, grid + 1).round().astype(int)
    return [(slice(ys[i], ys[i + 1]), slice(xs[j], xs[j + 1]))
            for i in range(grid) for j in range(grid)]


def thumb(tile):
    side = 16 if min(tile.shape) >= 128 else 8
    return cv2.resize(tile, (side, side), interpolation=cv2.INTER_AREA).ravel()


def sq_error(a, b):
    return float(cv2.norm(a, b, cv2.NORM_L2SQR))


def prepare(args):
    """For every tile of every component: JPEG, thumbnail, squared error."""
    rgb, grid, quality = args
    out = []
    for c in range(3):
        plane = rgb[:, :, c]
        for ys, xs in tiles_of(grid):
            tile = np.ascontiguousarray(plane[ys, xs])
            data = codec.jpeg_encode(tile, quality)
            out.append((data, thumb(tile),
                        sq_error(codec.jpeg_decode(data), tile)))
    return out


class Memory:
    """The store, in memory: tiles of any shape, found by exact content or
    by thumbnail (among the RECENT most recently stored tiles of the same
    shape, which is where near duplicates are)."""

    RECENT = 20000

    def __init__(self):
        self.data, self.film, self.dark = [], [], []
        self.exact = {}
        self.shapes = {}  # shape -> [thumbs, means, ids, count]
        self.bytes = 0

    def add(self, data, sig, shape, film):
        sid = len(self.data)
        self.data.append(data)
        self.film.append(film)
        mean = float(sig.mean())
        self.dark.append(mean < DARK)
        self.exact[hashlib.blake2b(data, digest_size=12).digest()] = sid
        slot = self.shapes.get(shape)
        if slot is None:
            slot = self.shapes[shape] = [
                np.empty((1024, len(sig)), np.int16), np.empty(1024, np.float32),
                np.empty(1024, np.int64), 0]
        n = slot[3]
        if n == len(slot[1]):  # full: double the room
            slot[0] = np.concatenate([slot[0], np.empty_like(slot[0])])
            slot[1] = np.concatenate([slot[1], np.empty_like(slot[1])])
            slot[2] = np.concatenate([slot[2], np.empty_like(slot[2])])
        slot[0][n], slot[1][n], slot[2][n] = sig, mean, sid
        slot[3] = n + 1
        self.bytes += len(data)
        return sid

    def find_exact(self, data):
        return self.exact.get(hashlib.blake2b(data, digest_size=12).digest())

    def candidates(self, sig, shape):
        slot = self.shapes.get(shape)
        if slot is None:
            return []
        thumbs, means, ids, n = slot
        lo = max(0, n - self.RECENT)
        rows = lo + np.flatnonzero(
            np.abs(means[lo:n] - float(sig.mean())) <= TOLERANCE)
        if not len(rows):
            return []
        diff = np.abs(thumbs[rows] - sig.astype(np.int16))
        ok = np.flatnonzero(diff.max(axis=1) <= TOLERANCE)
        if not len(ok):
            return []
        order = ok[np.argsort(diff[ok].sum(axis=1), kind="stable")[:CHECK]]
        return ids[rows[order]].tolist()


def pack_key(ids):
    """As the frame-component key: differences per stream, byte planes, LZMA."""
    ids = np.asarray(ids, dtype=np.int64)
    delta = np.diff(ids, axis=0, prepend=0) & 0xFFFFFF
    b = np.ascontiguousarray(delta.astype("<u4")).view(np.uint8)
    planes = b.reshape(delta.shape[0], delta.shape[1], 4)[:, :, :3]
    return lzma.compress(np.ascontiguousarray(planes.transpose(2, 1, 0)).tobytes(),
                         preset=6)


def prepared(frames, grid, quality, workers):
    pending = deque()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for rgb in frames:
            pending.append((rgb, pool.submit(prepare, (rgb, grid, quality))))
            if len(pending) >= 3 * workers:
                rgb, fut = pending.popleft()
                yield rgb, fut.result()
        while pending:
            rgb, fut = pending.popleft()
            yield rgb, fut.result()


def encode(frames, grid, quality, memory, film, workers, reuse=True):
    """Encode a film into `memory`; returns the measurements."""
    where = tiles_of(grid)
    pixels = GEOMETRY.width * GEOMETRY.height * 3
    ids, scores = [], []
    new = exact = near = other_film = other_film_lit = other_place = 0
    place = {}  # snippet -> tile position it was stored for
    before = memory.bytes
    for rgb, prep in prepared(frames, grid, quality, workers):
        row, error = [], 0.0
        for n, (data, sig, fresh) in enumerate(prep):
            c, pos = divmod(n, len(where))
            sid = memory.find_exact(data) if reuse else None
            err = fresh
            if sid is not None:
                exact += 1
            elif reuse:
                ys, xs = where[pos]
                tile = np.ascontiguousarray(rgb[ys, xs, c])
                # a stored tile may be SLACK dB worse than a fresh one
                limit = max(fresh, 1e-9) * 10 ** (SLACK / 10)
                best = None
                for cand in memory.candidates(sig, tile.shape):
                    e = sq_error(codec.jpeg_decode(memory.data[cand]), tile)
                    if e <= limit and (best is None or e < best[0]):
                        best = (e, cand)
                if best is not None:
                    err, sid = best
                    near += 1
            if sid is None:
                shape = (where[pos][0].stop - where[pos][0].start,
                         where[pos][1].stop - where[pos][1].start)
                sid = memory.add(data, sig, shape, film)
                place[sid] = pos
                new += 1
            else:
                if memory.film[sid] != film:
                    other_film += 1
                    other_film_lit += not memory.dark[sid]
                elif place.get(sid, pos) != pos:
                    other_place += 1
            row.append(sid)
            error += err
        ids.append(row)
        mse = error / pixels
        scores.append(99.0 if mse == 0 else
                      min(99.0, 10 * np.log10(255.0 ** 2 / mse)))
    refs = len(ids) * len(where) * 3
    return dict(frames=len(ids), references=refs, new=new, exact=exact,
                near=near, from_other_film=other_film,
                from_other_film_not_black=other_film_lit,
                from_other_place=other_place,
                store_bytes_added=memory.bytes - before,
                key_bytes=len(pack_key(ids)) if ids else 0,
                psnr=float(np.mean(scores)), worst=float(np.min(scores)))


def tune_quality(src, start, seconds, grid, target, workers):
    """JPEG quality that gives the target PSNR on one frame per second,
    without reuse (reuse lowers it a little; the full run reports that)."""
    sample = list(read_frames(src, start, seconds))[::GEOMETRY.fps]
    lo, hi = 1, 100
    while lo < hi:
        q = (lo + hi) // 2
        got = encode(sample, grid, q, Memory(), 0, workers, reuse=False)["psnr"]
        lo, hi = (q + 1, hi) if got < target else (lo, q)
    return lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("film")
    ap.add_argument("out")
    ap.add_argument("--then", help="a second film, encoded after the first")
    ap.add_argument("--target", type=float, default=36.0)
    ap.add_argument("--grids", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--seconds", type=float, default=180.0)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--start2", type=float, default=120.0)
    ap.add_argument("-j", "--workers", type=int, default=10)
    args = ap.parse_args()

    for grid in args.grids:
        started = time.time()
        quality = tune_quality(args.film, args.start, args.seconds, grid,
                               args.target + 0.15, args.workers)
        memory = Memory()
        row = encode(read_frames(args.film, args.start, args.seconds), grid,
                     quality, memory, 0, args.workers)
        row.update(grid=grid, quality=quality, film="first",
                   tiles_per_frame=3 * grid * grid,
                   seconds=time.time() - started)
        rows = [row]
        if args.then:
            started = time.time()
            row = encode(read_frames(args.then, args.start2, args.seconds),
                         grid, quality, memory, 1, args.workers)
            row.update(grid=grid, quality=quality, film="second",
                       tiles_per_frame=3 * grid * grid,
                       seconds=time.time() - started)
            rows.append(row)
        with open(args.out, "a") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
                print("grid %dx%d %-6s q=%d: %.2f dB | store +%.1f MB | key "
                      "%.1f KB | new %d, exact %d, near %d of %d | from other "
                      "film %d (not black %d) | other place %d | %.0f s"
                      % (grid, grid, row["film"], quality, row["psnr"],
                         row["store_bytes_added"] / 1e6,
                         row["key_bytes"] / 1e3, row["new"], row["exact"],
                         row["near"], row["references"],
                         row["from_other_film"],
                         row["from_other_film_not_black"],
                         row["from_other_place"], row["seconds"]), flush=True)


if __name__ == "__main__":
    main()
