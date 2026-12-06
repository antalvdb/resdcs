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

Sound works the same way.  A sound snippet is a block of a few samples
(4 by default, 1/6000 s); its 24-bit number is 8 bits of loudness and 16
bits for one of up to 65,536 wave shapes, kept in a second library in the
same store.

On disk a block store is a directory:

  meta.json     geometry, block size, store id, the films it was learned from
  shapes.npy    the shapes, int16, one row per shape
  coarse.npy    centres of the coarse groups
  offsets.npy   where each group's shapes start in shapes.npy
  audio_shapes.npy, audio_coarse.npy, audio_offsets.npy
                the same three for sound (absent in a picture-only store)
"""

import json
import lzma
import os
import struct
import subprocess
import tempfile
import time
import uuid
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from types import SimpleNamespace

import cv2
import numpy as np

from . import codec

MAGIC = b"SDCB"
VERSION = 2  # version 1 keys (picture only) can still be read
PREDICTED = 3  # keys that predict each frame from the one before (motion.py)
_HEADER = struct.Struct("<4sBBHII16s")
_CHUNK_V1 = struct.Struct("<II")
_CHUNK = struct.Struct("<III")
CHUNK_FRAMES = 48
MAX_SHAPES = 1 << 16
FLAT = 1.0  # blocks whose shape has a smaller RMS than this count as flat
AUDIO_SCALE = 16384.0  # wave shapes have length 1; stored as int16 times this
GAIN_LOG = np.log(131072.0) / 254  # loudness levels 1..255 span 1..131072
QUIET = 16.0  # sound blocks with a smaller norm are not learned from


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


class _Library:
    """Shapes in coarse groups, with the two-step lookup."""

    def __init__(self, shapes, coarse, offsets):
        self.S = shapes
        self.sn = (shapes * shapes).sum(axis=1)
        self.C = coarse
        self.cn = (coarse * coarse).sum(axis=1)
        self.offsets = offsets

    def nearest(self, X):
        """Shape number for every row of X."""
        coarse = _nearest(X, self.C, self.cn)
        order = np.argsort(coarse, kind="stable")
        bounds = np.searchsorted(coarse[order], np.arange(len(self.C) + 1))
        out = np.empty(len(X), dtype=np.int32)
        off = self.offsets
        for c in np.flatnonzero(np.diff(bounds)):
            rows = order[bounds[c]:bounds[c + 1]]
            lo, hi = off[c], off[c + 1]
            d = self.sn[lo:hi] - 2.0 * (X[rows] @ self.S[lo:hi].T)
            out[rows] = lo + d.argmin(axis=1)
        return out


_AUDIO_FILES = ("audio_shapes.npy", "audio_coarse.npy", "audio_offsets.npy")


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
        self._video = _Library(
            self._S, np.load(os.path.join(path, "coarse.npy")),
            np.load(os.path.join(path, "offsets.npy")))
        self._small = {1: self._S}
        self.blocks_per_frame = blocks_per_frame(
            self.block, self.width, self.height)
        self.samples_per_frame = self.audio_rate // self.fps
        self.audio_block = 0
        self.audio_shapes = 0
        if os.path.exists(os.path.join(path, _AUDIO_FILES[0])):
            A = np.load(os.path.join(path, _AUDIO_FILES[0]))
            self._A = A.astype(np.float32) / AUDIO_SCALE
            self._audio = _Library(
                self._A, np.load(os.path.join(path, _AUDIO_FILES[1])),
                np.load(os.path.join(path, _AUDIO_FILES[2])))
            self.audio_block = A.shape[1]
            self.audio_shapes = len(A)

    @property
    def has_audio(self):
        return self.audio_block > 0

    @property
    def audio_blocks_per_frame(self):
        return self.samples_per_frame // self.audio_block if self.has_audio else 0

    def __len__(self):
        """Number of shapes kept on disk."""
        return len(self.shapes)

    @property
    def addressable(self):
        """Number of different blocks a 24-bit number can select."""
        return 256 * len(self.shapes)

    @property
    def size_bytes(self):
        names = ("shapes.npy", "coarse.npy", "offsets.npy")
        if self.has_audio:
            names += _AUDIO_FILES
        return sum(os.path.getsize(os.path.join(self.path, n)) for n in names)

    def nearest_shapes(self, X):
        """Shape number for every row of X (blocks with the mean removed)."""
        return self._video.nearest(X)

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

    def decode_frame(self, codes, scale=1):
        """The RGB frame for one frame's block numbers.  With `scale` 2, 4 or
        8 the frame is built directly at 1/`scale` size, from shapes that
        were shrunk beforehand."""
        S = self._small.get(scale)
        if S is None:
            b = self.block
            if b % scale:
                raise ValueError("scale must divide the block size %d" % b)
            S = self._S.reshape(-1, b // scale, scale, b // scale, scale)
            S = S.mean(axis=(2, 4)).reshape(len(self._S), -1)
            self._small[scale] = S
        blocks = S[codes & 0xFFFF] + (codes >> 16).astype(np.float32)[:, None]
        blocks = np.clip(np.rint(blocks), 0, 255).astype(np.uint8)
        return np.ascontiguousarray(blocks_to_frame(
            blocks, self.block // scale, -(-self.width // scale),
            -(-self.height // scale)))

    def encode_audio(self, pcm):
        """24-bit numbers for int16 samples (a whole number of sound blocks):
        loudness level in the top 8 bits, wave shape in the lower 16."""
        X = pcm.astype(np.float32).reshape(-1, self.audio_block)
        norm = np.sqrt((X * X).sum(axis=1))
        idx = self._audio.nearest(X / np.maximum(norm, 1e-9)[:, None])
        gain = (X * self._A[idx]).sum(axis=1) / self._audio.sn[idx]
        level = np.rint(1.0 + np.log(np.maximum(gain, 1e-9)) / GAIN_LOG)
        level = np.where(gain >= 0.7, np.clip(level, 1, 255), 0).astype(np.uint32)
        idx = np.where(level > 0, idx, 0).astype(np.uint32)
        return (level << 16) | idx

    def decode_audio(self, codes):
        """int16 samples for sound block numbers."""
        level = (codes >> 16).astype(np.float32)
        gain = np.where(level > 0, np.exp((level - 1.0) * GAIN_LOG), 0.0)
        y = self._A[codes & 0xFFFF] * gain[:, None].astype(np.float32)
        return np.clip(np.rint(y), -32768, 32767).astype("<i2").reshape(-1)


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
          seed=0, workers=None, log=None, audio_block=4,
          audio_shapes=MAX_SHAPES, audio_samples=2_000_000):
    """Learn a block store from the films in `sources` and write it to `path`.

    The films contribute equally many frames' worth of sample blocks,
    whatever their length.  With `audio_block` 0 the store is picture only.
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
    C, S, offsets = _learn(X, shapes, groups, iters, seed, workers)
    say("made %d coarse groups" % len(C))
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
    if audio_block:
        try:
            return train_audio(sources, path, block=audio_block,
                               shapes=audio_shapes, groups=groups,
                               samples=audio_samples, iters=iters, seed=seed,
                               workers=workers, log=log)
        except NoSound:
            say("no sound in these films: the store is picture only")
    return BlockStore(path)


class NoSound(ValueError):
    pass


def _learn(X, shapes, groups, iters, seed, workers):
    """Two-level k-means: coarse centres, shapes and each group's offset."""
    rng = np.random.RandomState(seed)
    groups = min(groups, shapes)
    sub = X[rng.choice(len(X), min(len(X), 400_000), replace=False)]
    C = kmeans(sub, groups, 15, seed)
    a = _nearest(X, C)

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
    return C, S, offsets


def train_audio(sources, path, block=4, shapes=MAX_SHAPES, groups=256,
                samples=2_000_000, iters=10, seed=0, workers=None, log=None):
    """Learn the sound library of the block store at `path` from the films
    in `sources`.  The picture library and the store id stay as they are, so
    keys made earlier remain valid."""
    if shapes > MAX_SHAPES:
        raise ValueError("at most %d shapes fit in a 24-bit number" % MAX_SHAPES)
    say = log or (lambda msg: None)
    workers = workers or os.cpu_count() or 1
    with open(os.path.join(path, "meta.json")) as f:
        meta = json.load(f)
    rate = meta.get("audio_rate", 24000)
    if (rate // meta["fps"]) % block:
        raise ValueError("a frame's %d samples do not divide into blocks of %d"
                         % (rate // meta["fps"], block))
    shim = SimpleNamespace(audio_rate=rate, fps=meta["fps"])
    per_film = samples // len(sources)
    parts, used = [], []
    for n, src in enumerate(sources):
        pcm = codec.read_audio(src, shim)
        X = pcm[:len(pcm) // block * block].astype(np.float32).reshape(-1, block)
        norm = np.sqrt((X * X).sum(axis=1))
        X = X[norm >= QUIET] / norm[norm >= QUIET, None]
        rng = np.random.RandomState(seed + 200 + n)
        if len(X) > per_film:
            X = X[rng.choice(len(X), per_film, replace=False)]
        say("sampled %d sound blocks from %s" % (len(X), os.path.basename(src)))
        if len(X):
            parts.append(X)
            used.append(os.path.basename(src))
    if not parts:
        raise NoSound("none of the films has sound to learn from")
    X = np.concatenate(parts)
    del parts
    C, S, offsets = _learn(X, shapes, groups, iters, seed, workers)
    S /= np.maximum(np.sqrt((S * S).sum(axis=1)), 1e-9)[:, None]
    say("made %d sound shapes" % len(S))
    np.save(os.path.join(path, _AUDIO_FILES[0]),
            np.rint(S * AUDIO_SCALE).astype(np.int16))
    np.save(os.path.join(path, _AUDIO_FILES[1]), C.astype(np.float32))
    np.save(os.path.join(path, _AUDIO_FILES[2]), offsets.astype(np.int64))
    meta.update(audio_block=block, audio_shapes=int(len(S)),
                audio_learned_from=used)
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


def _planes(x):
    """The three byte planes of a (frames, n) array of 24-bit numbers."""
    b = np.ascontiguousarray(x, dtype="<u4").view(np.uint8)
    b = b.reshape(x.shape[0], x.shape[1], 4)[:, :, :3]
    return np.ascontiguousarray(b.transpose(2, 0, 1)).tobytes()


def _unplanes(raw, frames, n):
    planes = np.frombuffer(raw, dtype=np.uint8)
    planes = planes.reshape(3, frames, n).transpose(1, 2, 0)
    full = np.zeros((frames, n, 4), dtype=np.uint8)
    full[:, :, :3] = planes
    return full.view("<u4").reshape(frames, n)


def _pack(codes):
    """Compress a (frames, blocks) array of 24-bit numbers: each frame is
    XORed with the one before it, then split into three byte planes."""
    x = codes.copy()
    x[1:] ^= codes[:-1]
    return lzma.compress(_planes(x), preset=6)


def _unpack(blob, frames, nblk):
    x = _unplanes(lzma.decompress(blob), frames, nblk)
    return np.bitwise_xor.accumulate(x, axis=0)


def _pack_audio(codes):
    """Sound does not repeat from frame to frame, so no XOR here."""
    return lzma.compress(_planes(codes), preset=6)


def _unpack_audio(blob, frames, n):
    return _unplanes(lzma.decompress(blob), frames, n)


_worker_store = None


def _init_worker(path):
    global _worker_store
    _worker_store = BlockStore(path)


def _encode_chunk(frames, pcm, hysteresis):
    store = _worker_store
    codes = np.empty((len(frames), store.blocks_per_frame), dtype=np.uint32)
    scores = []
    prev = None
    for i, rgb in enumerate(frames):
        codes[i], _ = store.encode_frame(rgb, prev, hysteresis)
        prev = codes[i]
        scores.append(min(codec.psnr(store.decode_frame(prev), rgb), 99.0))
    changed = int((codes[1:] != codes[:-1]).sum())
    sound, signal, noise = b"", 0.0, 0.0
    if pcm is not None:
        acodes = store.encode_audio(pcm)
        x = pcm.astype(np.float64)
        signal = float((x * x).sum())
        noise = float(((x - store.decode_audio(acodes)) ** 2).sum())
        sound = _pack_audio(acodes.reshape(len(frames), -1))
    return (_pack(codes), sound, len(frames), scores, changed, signal, noise,
            None)


def _encode_sound(store, pcm, frames):
    if pcm is None:
        return b"", 0.0, 0.0
    acodes = store.encode_audio(pcm)
    x = pcm.astype(np.float64)
    noise = float(((x - store.decode_audio(acodes)) ** 2).sum())
    return _pack_audio(acodes.reshape(frames, -1)), float((x * x).sum()), noise


def _encode_chunk_predicted(frames, pcm, threshold):
    from . import motion
    global _worker_coder
    store = _worker_store
    if _worker_coder is None:
        _worker_coder = motion.Coder(store)
    blob, scores, info = _worker_coder.encode_chunk(frames, threshold)
    sound, signal, noise = _encode_sound(store, pcm, len(frames))
    return blob, sound, len(frames), scores, 0, signal, noise, info


_worker_coder = None


class BlockEncodeStats:
    def __init__(self):
        self.frames = 0
        self.raw_bytes = 0
        self.stored_bytes = 0
        self.audio_bytes = 0  # part of stored_bytes
        self.audio_signal = 0.0
        self.audio_noise = 0.0
        self.scores = []
        self.changed = 0
        self.compared = 0
        self.seconds = 0.0
        # predicted keys only: bytes per stream and blocks per mode
        self.parts = dict(vectors=0, modes=0, numbers=0, corrected=0,
                          replaced=0, blocks=0)

    @property
    def audio_snr(self):
        """Signal-to-noise ratio of the rebuilt sound in dB (None: no sound)."""
        if not self.audio_signal:
            return None
        return 10 * np.log10(self.audio_signal / max(self.audio_noise, 1e-9))


def encode(src, store, key_path, hysteresis=0.1, max_frames=None,
           workers=None, progress=None, predict=False, threshold=32.0,
           chunk_frames=None):
    """Encode `src` against a block store into `key_path`: the picture, and
    the sound when the store has a sound library.

    With `predict` each frame is predicted from the one before (see
    motion.py); `threshold` is then the mean squared error per pixel that a
    block's number must take away to be sent.

    The key is written in chunks of `chunk_frames` frames (default 48).
    Playback can start at any frame, but a predicted key has to be rebuilt
    from the start of the chunk, so longer chunks make it smaller and
    starting slower.
    """
    chunk_frames = chunk_frames or CHUNK_FRAMES
    workers = workers or os.cpu_count() or 1
    stats = BlockEncodeStats()
    started = time.time()
    nblk = store.blocks_per_frame
    version, job, setting = VERSION, _encode_chunk, hysteresis
    if predict:
        from . import motion
        nblk = motion.Coder(store).nblk
        version, job, setting = PREDICTED, _encode_chunk_predicted, threshold
    spf = store.samples_per_frame
    audio = codec.read_audio(src, store, max_frames) if store.has_audio else None

    def chunks():
        buf = []
        for rgb in codec.read_frames(src, store, max_frames):
            buf.append(rgb)
            if len(buf) == chunk_frames:
                yield np.stack(buf)
                buf = []
        if buf:
            yield np.stack(buf)

    def sound(first, n):
        if audio is None:
            return None
        raw = b"".join(codec.audio_chunk(audio, f, spf)
                       for f in range(first, first + n))
        return np.frombuffer(raw, dtype="<i2")

    with open(key_path, "wb") as f, ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker,
            initargs=(store.path,)) as pool:
        f.write(_HEADER.pack(MAGIC, version, store.block, store.audio_block,
                             0, nblk, store.store_id))

        def collect(future):
            (blob, snd, n, scores, changed, signal, noise,
             info) = future.result()
            for name, value in (info or {}).items():
                stats.parts[name] += value
            f.write(_CHUNK.pack(n, len(blob), len(snd)))
            f.write(blob)
            f.write(snd)
            stats.frames += n
            stats.scores.extend(scores)
            stats.changed += changed
            stats.compared += (n - 1) * nblk
            stats.audio_bytes += len(snd)
            stats.audio_signal += signal
            stats.audio_noise += noise
            if progress:
                progress(stats)

        pending = deque()
        first = 0
        for chunk in chunks():
            pending.append(pool.submit(
                job, chunk, sound(first, len(chunk)), setting))
            first += len(chunk)
            if len(pending) >= 2 * workers:
                collect(pending.popleft())
        while pending:
            collect(pending.popleft())
        stats.stored_bytes = f.tell()
        f.seek(0)
        f.write(_HEADER.pack(MAGIC, version, store.block, store.audio_block,
                             stats.frames, nblk, store.store_id))
    stats.raw_bytes = stats.frames * (nblk + store.audio_blocks_per_frame) * 3
    stats.seconds = time.time() - started
    return stats


class KeyReader:
    """A block key on disk.  Finds its chunks once, then reads the picture
    or the sound from any frame onwards."""

    def __init__(self, key_path, store=None):
        self.path = key_path
        self.store = store
        with open(key_path, "rb") as f:
            head = f.read(_HEADER.size)
            if len(head) < _HEADER.size or head[:4] != MAGIC:
                raise ValueError("not an SDCS block key")
            (_, version, self.block, self.audio_block, self.frames, self.nblk,
             store_id) = _HEADER.unpack(head)
            if version not in (1, VERSION, PREDICTED):
                raise ValueError("not an SDCS block key")
            self.predicted = version == PREDICTED
            if store is not None and store_id != store.store_id:
                raise ValueError("this key was not made for this store")
            if (store is not None and self.audio_block
                    and self.audio_block != store.audio_block):
                raise ValueError("this key's sound was not made for this store")
            chunk = _CHUNK_V1 if version == 1 else _CHUNK
            self.chunks = []  # (first frame, frames, position, picture, sound)
            first = 0
            while True:
                head = f.read(chunk.size)
                if len(head) < chunk.size:
                    break
                sizes = chunk.unpack(head)
                n, vsize = sizes[:2]
                asize = sizes[2] if version > 1 else 0
                self.chunks.append((first, n, f.tell(), vsize, asize))
                first += n
                f.seek(vsize + asize, os.SEEK_CUR)
            self.frames = first  # trust the chunks over the header

    def __len__(self):
        return self.frames

    @property
    def has_audio(self):
        return self.audio_block > 0

    def _from(self, start, wrap):
        """Chunks from the one holding frame `start`, with the number of
        frames to skip in the first; round and round if `wrap`."""
        if not self.chunks:
            return
        start = max(0, start)
        i = 0
        while i < len(self.chunks) and sum(self.chunks[i][:2]) <= start:
            i += 1
        skip = start - self.chunks[i][0] if i < len(self.chunks) else 0
        while True:
            for chunk in self.chunks[i:]:
                yield chunk, skip
                skip = 0
            if not wrap:
                return
            i = 0

    def pictures(self, start=0, wrap=False, scale=1):
        """Yield RGB frames from frame `start` on, at 1/`scale` size."""
        store = self.store
        if not self.predicted:
            for row in self.video(start, wrap):
                yield store.decode_frame(row, scale)
            return
        from . import motion
        coder = motion.Coder(store)
        with open(self.path, "rb") as f:
            for (_, n, pos, vsize, _), skip in self._from(start, wrap):
                f.seek(pos)
                for i, rgb in enumerate(coder.decode_chunk(f.read(vsize), n)):
                    if i >= skip:
                        yield _shrink(np.ascontiguousarray(rgb), scale)

    def video(self, start=0, wrap=False):
        """Yield each frame's block numbers from frame `start` on (not for
        predicted keys, whose frames depend on each other: use pictures())."""
        if self.predicted:
            raise ValueError("a predicted key has no numbers per frame")
        with open(self.path, "rb") as f:
            for (_, n, pos, vsize, _), skip in self._from(start, wrap):
                f.seek(pos)
                for row in _unpack(f.read(vsize), n, self.nblk)[skip:]:
                    yield row

    def audio(self, start=0, wrap=False):
        """Yield each frame's sound as int16 bytes from frame `start` on
        (silence when the key has no sound)."""
        store = self.store
        spf = store.samples_per_frame
        silence = bytes(2 * spf)
        with open(self.path, "rb") as f:
            for (_, n, pos, vsize, asize), skip in self._from(start, wrap):
                if not asize:
                    for _ in range(n - skip):
                        yield silence
                    continue
                f.seek(pos + vsize)
                codes = _unpack_audio(f.read(asize), n, spf // self.audio_block)
                for row in codes[skip:]:
                    yield store.decode_audio(row).tobytes()


def _shrink(rgb, scale):
    """The frame at 1/`scale` size, by averaging."""
    if scale == 1:
        return rgb
    h, w, _ = rgb.shape
    ph, pw = -h % scale, -w % scale
    if ph or pw:
        rgb = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="edge")
    H, W = rgb.shape[:2]
    return cv2.resize(rgb, (W // scale, H // scale),
                      interpolation=cv2.INTER_AREA)


def read_key(key_path, store=None):
    """Yield (frames, blocks) arrays of picture block numbers, chunk by chunk."""
    reader = KeyReader(key_path, store)
    with open(key_path, "rb") as f:
        for _, n, pos, vsize, _ in reader.chunks:
            f.seek(pos)
            yield _unpack(f.read(vsize), n, reader.nblk)


def key_frames(key_path):
    return len(KeyReader(key_path))


def render_frames(key_path, store, start=0):
    return KeyReader(key_path, store).pictures(start)


def render_audio(key_path, store, start=0):
    """Yield each frame's sound as int16 bytes."""
    return KeyReader(key_path, store).audio(start)


def play(key_path, store, start=0.0, title="resdcs blocks", player=None):
    """Play a block key in a window.  Returns the number of frames sent."""
    reader = KeyReader(key_path, store)
    first = max(0, min(len(reader), int(round(start * store.fps))))
    return codec._stream(reader.pictures(first), reader.audio(first), store.width,
                         store.height, store, title, player)


def play_grid(key_paths, store, movies=16, start=0.0, scale=2,
              title="resdcs blocks", player=None):
    """Play `movies` films at once in a grid, as codec.play_grid does for
    frame-component keys: keys are taken in turn, a key used more than once
    starts at evenly spread points, tiles wrap around, the sound is that of
    the first tile and playback lasts as long as the first tile's film.
    Tiles are built directly at 1/`scale` size."""
    readers = [KeyReader(p, store) for p in key_paths]
    if any(len(r) == 0 for r in readers):
        raise ValueError("a key without frames cannot be played")
    tw, th = -(-store.width // scale), -(-store.height // scale)
    cols, rows = codec.grid_layout(movies)
    first = max(0, min(len(readers[0]) - 1, int(round(start * store.fps))))

    tiles = []
    for m in range(movies):
        reader = readers[m % len(readers)]
        turn = m // len(readers)  # how often this key was used before
        uses = -(-(movies - m % len(readers)) // len(readers))
        offset = first if m == 0 else (
            first + turn * len(reader) // uses) % len(reader)
        tiles.append(reader.pictures(offset, wrap=True, scale=scale))
    total = len(readers[0]) - first

    def build(args):
        canvas, m = args
        y, x = (m // cols) * th, (m % cols) * tw
        canvas[y:y + th, x:x + tw] = next(tiles[m])

    store.decode_frame(np.zeros(store.blocks_per_frame, np.uint32), scale)
    # rebuilding a predicted tile is many small steps, which threads only
    # slow down beyond two
    limit = 2 if any(r.predicted for r in readers) else os.cpu_count() or 1
    pool = ThreadPoolExecutor(max_workers=min(movies, limit))

    def frames():
        for _ in range(total):
            canvas = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
            list(pool.map(build, [(canvas, m) for m in range(movies)]))
            yield canvas

    try:
        return codec._stream(frames(), readers[0].audio(first), cols * tw,
                             rows * th, store, title, player)
    finally:
        pool.shutdown()
        for tile in tiles:
            tile.close()


def decode(key_path, store, out_path, crf=18):
    """Rebuild a block key into a video file."""
    reader = KeyReader(key_path, store)
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y",
               "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "%dx%d" % (store.width, store.height),
               "-r", str(store.fps), "-i", "-"]
        if reader.has_audio:
            audio_path = os.path.join(tmp, "audio.s16le")
            with open(audio_path, "wb") as f:
                for chunk in reader.audio():
                    f.write(chunk)
            cmd += ["-f", "s16le", "-ar", str(store.audio_rate), "-ac", "1",
                    "-i", audio_path, "-c:a", "aac", "-shortest"]
        cmd += ["-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
                out_path]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        n = 0
        try:
            for rgb in reader.pictures():
                proc.stdin.write(rgb.tobytes())
                n += 1
        finally:
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("ffmpeg could not write %s" % out_path)
    return n
