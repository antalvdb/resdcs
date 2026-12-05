"""Experimental: small blocks as snippets instead of whole frame components.

Whole colour components are never shared between films.  Here a snippet is
one small block (8x8 or 16x16 pixels) of one colour component, and the
shared store is a fixed library of such blocks, learned from some films and
then usable for any film.  Every block of every frame is replaced by the
24-bit number of the library block that resembles it most.

The 24-bit number has two parts: 8 bits for the block's average brightness
and 16 bits for one of up to 65,536 "shapes" (the block with its average
taken out).  The store therefore offers 256 x 65,536 = 16.7 million
different blocks while keeping only the shapes on disk.

The shapes are found by two-level k-means: first a few hundred coarse
groups, then shapes within each group, more of them where blocks vary most.
Looking a block up takes the same two steps, which is what makes encoding
fast enough.

Block keys hold video only; there is no audio in this experiment.

On disk a block store is a directory:

  meta.json     geometry, block size, store id, the films it was learned from
  shapes.npy    the shapes, int16, one row per shape
  coarse.npy    centres of the coarse groups
  offsets.npy   where each group's shapes start in shapes.npy
"""

import json
import lzma
import os
import struct
import subprocess
import time
import uuid
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np

from . import codec

MAGIC = b"SDCB"
VERSION = 1
_HEADER = struct.Struct("<4sBBHII16s")
_CHUNK = struct.Struct("<II")
CHUNK_FRAMES = 48
MAX_SHAPES = 1 << 16
FLAT = 1.0  # blocks whose shape has a smaller RMS than this count as flat


# ------------------------------------------------------------------ blocks


def frame_to_blocks(rgb, b):
    """Cut an RGB frame into (blocks, b*b) float32 rows: all blocks of the R
    component, then G, then B.  Edges are padded by repeating the border."""
    h, w, _ = rgb.shape
    ph, pw = -h % b, -w % b
    if ph or pw:
        rgb = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="edge")
    H, W = rgb.shape[:2]
    x = rgb.transpose(2, 0, 1).reshape(3, H // b, b, W // b, b)
    return x.transpose(0, 1, 3, 2, 4).reshape(-1, b * b).astype(np.float32)


def blocks_to_frame(blocks, b, width, height):
    H, W = height + (-height % b), width + (-width % b)
    x = blocks.reshape(3, H // b, W // b, b, b).transpose(0, 1, 3, 2, 4)
    return x.reshape(3, H, W)[:, :height, :width].transpose(1, 2, 0)


def blocks_per_frame(b, width, height):
    return 3 * ((height + (-height % b)) // b) * ((width + (-width % b)) // b)


# ----------------------------------------------------------------- k-means


def _nearest(X, C, cn=None):
    """Index of the nearest row of C for every row of X."""
    if cn is None:
        cn = (C * C).sum(axis=1)
    out = np.empty(len(X), dtype=np.int32)
    step = max(1, 20_000_000 // max(len(C), 1))
    for i in range(0, len(X), step):
        out[i:i + step] = (cn - 2.0 * (X[i:i + step] @ C.T)).argmin(axis=1)
    return out


def kmeans(X, k, iters, seed):
    rng = np.random.RandomState(seed)
    n, d = X.shape
    if n <= k:
        return X[rng.randint(n, size=k)].copy() if n < k else X.copy()
    C = X[rng.choice(n, k, replace=False)].copy()
    for _ in range(iters):
        a = _nearest(X, C)
        counts = np.bincount(a, minlength=k)
        sums = np.empty((k, d), dtype=np.float64)
        for j in range(d):
            sums[:, j] = np.bincount(a, weights=X[:, j], minlength=k)
        filled = counts > 0
        C[filled] = (sums[filled] / counts[filled, None]).astype(np.float32)
        empty = np.flatnonzero(~filled)
        if len(empty):
            C[empty] = X[rng.randint(n, size=len(empty))]
    return C


def _kmeans_job(args):
    return kmeans(*args)


# ------------------------------------------------------------------- store


class BlockStore:
    def __init__(self, path):
        self.path = path
        with open(os.path.join(path, "meta.json")) as f:
            self.meta = json.load(f)
        self.width = self.meta["width"]
        self.height = self.meta["height"]
        self.fps = self.meta["fps"]
        self.audio_rate = self.meta.get("audio_rate", 24000)
        self.block = self.meta["block"]
        self.store_id = uuid.UUID(self.meta["store_id"]).bytes
        self.shapes = np.load(os.path.join(path, "shapes.npy"))
        self._S = self.shapes.astype(np.float32)
        self._sn = (self._S * self._S).sum(axis=1)
        self._C = np.load(os.path.join(path, "coarse.npy"))
        self._cn = (self._C * self._C).sum(axis=1)
        self._offsets = np.load(os.path.join(path, "offsets.npy"))
        self.blocks_per_frame = blocks_per_frame(
            self.block, self.width, self.height)

    def __len__(self):
        """Number of shapes kept on disk."""
        return len(self.shapes)

    @property
    def addressable(self):
        """Number of different blocks a 24-bit number can select."""
        return 256 * len(self.shapes)

    @property
    def size_bytes(self):
        return sum(
            os.path.getsize(os.path.join(self.path, n))
            for n in ("shapes.npy", "coarse.npy", "offsets.npy"))

    def nearest_shapes(self, X):
        """Shape number for every row of X (blocks with the mean removed)."""
        coarse = _nearest(X, self._C, self._cn)
        order = np.argsort(coarse, kind="stable")
        bounds = np.searchsorted(coarse[order], np.arange(len(self._C) + 1))
        out = np.empty(len(X), dtype=np.int32)
        off = self._offsets
        for c in np.flatnonzero(np.diff(bounds)):
            rows = order[bounds[c]:bounds[c + 1]]
            lo, hi = off[c], off[c + 1]
            d = self._sn[lo:hi] - 2.0 * (X[rows] @ self._S[lo:hi].T)
            out[rows] = lo + d.argmin(axis=1)
        return out

    def encode_frame(self, rgb, prev=None, hysteresis=0.0):
        """24-bit block numbers for one frame, and the squared error.

        With `prev` (the previous frame's numbers) a block keeps its previous
        number when that is at most `hysteresis` (a fraction) worse than the
        best one; this steadies the picture and makes keys compress better.
        """
        X = frame_to_blocks(rgb, self.block)
        mean = X.mean(axis=1)
        q = np.clip(np.rint(mean), 0, 255)
        R = X - q[:, None]
        idx = self.nearest_shapes(R)
        codes = (q.astype(np.uint32) << 16) | idx.astype(np.uint32)
        err = ((R - self._S[idx]) ** 2).sum(axis=1)
        if prev is not None and hysteresis > 0:
            pm = (prev >> 16).astype(np.float32)
            ps = self._S[prev & 0xFFFF]
            perr = ((X - pm[:, None] - ps) ** 2).sum(axis=1)
            keep = perr <= err * (1.0 + hysteresis) + 0.5 * X.shape[1] * hysteresis
            codes = np.where(keep, prev, codes)
            err = np.where(keep, perr, err)
        return codes, float(err.sum())

    def decode_frame(self, codes):
        blocks = self._S[codes & 0xFFFF] + (codes >> 16).astype(np.float32)[:, None]
        blocks = np.clip(np.rint(blocks), 0, 255).astype(np.uint8)
        return np.ascontiguousarray(
            blocks_to_frame(blocks, self.block, self.width, self.height))


def sample_blocks(src, geometry, block, per_frame, seed, sample_fps=1.0):
    """Random non-flat blocks (mean removed) from frames of `src`, one frame
    every 1/`sample_fps` seconds."""
    rng = np.random.RandomState(seed)
    shim = SimpleNamespace(width=geometry["width"], height=geometry["height"],
                           fps=sample_fps)
    out = []
    for rgb in codec.read_frames(src, shim):
        X = frame_to_blocks(rgb, block)
        X = X[rng.choice(len(X), min(per_frame, len(X)), replace=False)]
        X -= X.mean(axis=1, keepdims=True)
        out.append(X[(X * X).mean(axis=1) >= FLAT * FLAT])
    return np.concatenate(out) if out else np.zeros((0, block * block), np.float32)


def train(sources, path, block=8, shapes=MAX_SHAPES, groups=256,
          samples=6_000_000, iters=10, width=680, height=550, fps=24,
          seed=0, workers=None, log=None):
    """Learn a block store from the films in `sources` and write it to `path`.

    The films contribute equally many frames' worth of sample blocks,
    whatever their length.
    """
    if shapes > MAX_SHAPES:
        raise ValueError("at most %d shapes fit in a 24-bit number" % MAX_SHAPES)
    say = log or (lambda msg: None)
    workers = workers or os.cpu_count() or 1
    geometry = dict(width=width, height=height)
    durations = [_duration(s) for s in sources]
    per_film = samples / len(sources)
    parts = []
    for n, (src, dur) in enumerate(zip(sources, durations)):
        # flat blocks are dropped, so ask for more than needed
        per_frame = int(np.ceil(1.6 * per_film / max(dur, 1.0)))
        nblk = blocks_per_frame(block, width, height)
        rate = 1.0
        while per_frame > nblk:  # short film: sample more frames
            rate *= 2
            per_frame = int(np.ceil(per_frame / 2))
        X = sample_blocks(src, geometry, block, per_frame, seed + n, rate)
        rng = np.random.RandomState(seed + 100 + n)
        if len(X) > per_film:
            X = X[rng.choice(len(X), int(per_film), replace=False)]
        parts.append(X)
        say("sampled %d blocks from %s" % (len(X), os.path.basename(src)))
    X = np.concatenate(parts)
    del parts
    rng = np.random.RandomState(seed)

    groups = min(groups, shapes)
    sub = X[rng.choice(len(X), min(len(X), 400_000), replace=False)]
    C = kmeans(sub, groups, 15, seed)
    a = _nearest(X, C)
    say("made %d coarse groups" % groups)

    # give each group shapes in proportion to how much its blocks vary
    sse = np.zeros(groups)
    count = np.bincount(a, minlength=groups)
    np.add.at(sse, a, ((X - C[a]) ** 2).sum(axis=1))
    share = np.sqrt(sse * np.maximum(count, 1))
    k = np.maximum(1, np.floor(shapes * share / share.sum())).astype(int)
    k = np.minimum(k, np.maximum(1, count // 4))
    k = np.minimum(k, 4096)
    order = np.argsort(a, kind="stable")
    bounds = np.searchsorted(a[order], np.arange(groups + 1))
    jobs = [(X[order[bounds[c]:bounds[c + 1]]], int(k[c]), iters, seed + c)
            if count[c] else None for c in range(groups)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        done = list(pool.map(_kmeans_job, [j for j in jobs if j is not None],
                             chunksize=4))
    done = iter(done)
    cells = [next(done) if j is not None else C[c:c + 1]
             for c, j in enumerate(jobs)]
    S = np.concatenate(cells)
    offsets = np.concatenate([[0], np.cumsum([len(c) for c in cells])])
    # the flat block must be available exactly
    flat = int(_nearest(np.zeros((1, X.shape[1]), np.float32), C)[0])
    S[offsets[flat]] = 0
    S = np.clip(np.rint(S), -255, 255).astype(np.int16)
    say("made %d shapes" % len(S))

    os.makedirs(path, exist_ok=True)
    meta = dict(format=1, kind="blocks", width=width, height=height, fps=fps,
                audio_rate=24000, block=block, shapes=int(len(S)),
                store_id=str(uuid.uuid4()),
                learned_from=[os.path.basename(s) for s in sources])
    np.save(os.path.join(path, "shapes.npy"), S)
    np.save(os.path.join(path, "coarse.npy"), C.astype(np.float32))
    np.save(os.path.join(path, "offsets.npy"), offsets.astype(np.int64))
    with open(os.path.join(path, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return BlockStore(path)


def _duration(src):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", src], stdout=subprocess.PIPE)
    try:
        return float(out.stdout.decode().strip())
    except ValueError:
        return 600.0


def evaluate(store, src, sample_fps=1.0):
    """Mean and worst PSNR of `src` rebuilt from `store`, on one frame every
    1/`sample_fps` seconds."""
    shim = SimpleNamespace(width=store.width, height=store.height, fps=sample_fps)
    scores = []
    for rgb in codec.read_frames(src, shim):
        codes, _ = store.encode_frame(rgb)
        scores.append(min(codec.psnr(store.decode_frame(codes), rgb), 99.0))
    return float(np.mean(scores)), float(np.min(scores)), len(scores)


# --------------------------------------------------------------------- key


def _pack(codes):
    """Compress a (frames, blocks) array of 24-bit numbers: each frame is
    XORed with the one before it, then split into three byte planes."""
    x = codes.copy()
    x[1:] ^= codes[:-1]
    b = np.ascontiguousarray(x, dtype="<u4").view(np.uint8)
    b = b.reshape(x.shape[0], x.shape[1], 4)[:, :, :3]
    planes = np.ascontiguousarray(b.transpose(2, 0, 1))
    return lzma.compress(planes.tobytes(), preset=6)


def _unpack(blob, frames, nblk):
    planes = np.frombuffer(lzma.decompress(blob), dtype=np.uint8)
    planes = planes.reshape(3, frames, nblk).transpose(1, 2, 0)
    full = np.zeros((frames, nblk, 4), dtype=np.uint8)
    full[:, :, :3] = planes
    x = full.view("<u4").reshape(frames, nblk)
    return np.bitwise_xor.accumulate(x, axis=0)


_worker_store = None


def _init_worker(path):
    global _worker_store
    _worker_store = BlockStore(path)


def _encode_chunk(frames, hysteresis):
    store = _worker_store
    codes = np.empty((len(frames), store.blocks_per_frame), dtype=np.uint32)
    scores = []
    prev = None
    for i, rgb in enumerate(frames):
        codes[i], _ = store.encode_frame(rgb, prev, hysteresis)
        prev = codes[i]
        scores.append(min(codec.psnr(store.decode_frame(prev), rgb), 99.0))
    changed = int((codes[1:] != codes[:-1]).sum())
    return _pack(codes), len(frames), scores, changed


class BlockEncodeStats:
    def __init__(self):
        self.frames = 0
        self.raw_bytes = 0
        self.stored_bytes = 0
        self.scores = []
        self.changed = 0
        self.compared = 0
        self.seconds = 0.0


def encode(src, store, key_path, hysteresis=0.1, max_frames=None,
           workers=None, progress=None):
    """Encode the picture of `src` against a block store into `key_path`."""
    workers = workers or os.cpu_count() or 1
    stats = BlockEncodeStats()
    started = time.time()
    nblk = store.blocks_per_frame

    def chunks():
        buf = []
        for rgb in codec.read_frames(src, store, max_frames):
            buf.append(rgb)
            if len(buf) == CHUNK_FRAMES:
                yield np.stack(buf)
                buf = []
        if buf:
            yield np.stack(buf)

    with open(key_path, "wb") as f, ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker,
            initargs=(store.path,)) as pool:
        f.write(_HEADER.pack(MAGIC, VERSION, store.block, 0, 0, nblk,
                             store.store_id))

        def collect(future):
            blob, n, scores, changed = future.result()
            f.write(_CHUNK.pack(n, len(blob)))
            f.write(blob)
            stats.frames += n
            stats.scores.extend(scores)
            stats.changed += changed
            stats.compared += (n - 1) * nblk
            if progress:
                progress(stats)

        pending = deque()
        for chunk in chunks():
            pending.append(pool.submit(_encode_chunk, chunk, hysteresis))
            if len(pending) >= 2 * workers:
                collect(pending.popleft())
        while pending:
            collect(pending.popleft())
        stats.stored_bytes = f.tell()
        f.seek(0)
        f.write(_HEADER.pack(MAGIC, VERSION, store.block, 0, stats.frames,
                             nblk, store.store_id))
    stats.raw_bytes = stats.frames * nblk * 3
    stats.seconds = time.time() - started
    return stats


def read_key(key_path, store=None):
    """Yield (frames, blocks) arrays of block numbers, chunk by chunk."""
    with open(key_path, "rb") as f:
        magic, version, block, _, frames, nblk, store_id = _HEADER.unpack(
            f.read(_HEADER.size))
        if magic != MAGIC or version != VERSION:
            raise ValueError("not an SDCS block key")
        if store is not None and store_id != store.store_id:
            raise ValueError("this key was not made for this store")
        while True:
            head = f.read(_CHUNK.size)
            if len(head) < _CHUNK.size:
                break
            n, size = _CHUNK.unpack(head)
            yield _unpack(f.read(size), n, nblk)


def key_frames(key_path):
    with open(key_path, "rb") as f:
        return _HEADER.unpack(f.read(_HEADER.size))[4]


def render_frames(key_path, store):
    for codes in read_key(key_path, store):
        for row in codes:
            yield store.decode_frame(row)


def play(key_path, store, title="resdcs blocks", player=None):
    """Play a block key in a window (picture only)."""
    silence = bytes(2 * (store.audio_rate // store.fps))
    audio = (silence for _ in range(key_frames(key_path)))
    return codec._stream(render_frames(key_path, store), audio, store.width,
                         store.height, store, title, player)


def decode(key_path, store, out_path, crf=18):
    """Rebuild a block key into a video file (picture only)."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "%dx%d" % (store.width, store.height),
           "-r", str(store.fps), "-i", "-",
           "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", out_path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = 0
    try:
        for rgb in render_frames(key_path, store):
            proc.stdin.write(rgb.tobytes())
            n += 1
    finally:
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg could not write %s" % out_path)
    return n
