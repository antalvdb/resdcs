"""Experimental: block keys that predict each frame from the one before.

Plain block keys describe every frame on its own.  Here the decoder keeps
the frame it showed last and each new frame starts as a copy of it, moved
around in squares of 16x16 pixels (one motion vector per square, shared by
the three colour components).  Each 8x8 block of that copy is then

  mode 0  left as it is: nothing is sent for it,
  mode 1  corrected: a 24-bit number names a library block that is added
          to it (8 bits for the change in brightness, 16 for the shape), or
  mode 2  replaced: a 24-bit number names a library block, as in plain keys.

The same store serves both kinds of key.  A number is only sent when it
takes away more squared error than `threshold` allows, so the threshold
sets the trade between key size and quality.  The first frame of every
chunk is sent in full (all blocks mode 2), which is where playback can
start.

A chunk of the key holds three streams, each LZMA-compressed: the motion
vectors, the modes, and the numbers of the blocks that have one.
"""

import lzma
import struct

import numpy as np

from . import blocks as B
from . import codec

RANGE = 8  # motion vectors reach this many pixels each way
PAD = 16
VECTOR_COST = 32  # summed absolute error a vector must save per pixel moved
INTRA_FROM = 50.0  # try replacing a block when its copy is worse than this MSE
_SIZES = struct.Struct("<IIII")  # vectors, modes, numbers (bytes); numbers (count)


class Coder:
    def __init__(self, store):
        b = store.block
        mb = 2 * b
        if RANGE > PAD or mb % 2:
            raise ValueError("unsupported block size %d" % b)
        self.store = store
        self.b, self.mb = b, mb
        self.width, self.height = store.width, store.height
        self.W = self.width + (-self.width % mb)
        self.H = self.height + (-self.height % mb)
        self.mbw, self.mbh = self.W // mb, self.H // mb
        self.nblk = 3 * (self.H // b) * (self.W // b)
        self.S = store._S
        self._ys = np.arange(self.H)[:, None] + PAD
        self._xs = np.arange(self.W)[None, :] + PAD

    # ------------------------------------------------------------ pieces

    def pad(self, rgb):
        ph, pw = self.H - rgb.shape[0], self.W - rgb.shape[1]
        if ph or pw:
            rgb = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="edge")
        return rgb

    @staticmethod
    def _border(frame):
        pad = ((PAD, PAD), (PAD, PAD)) + ((0, 0),) * (frame.ndim - 2)
        return np.pad(frame, pad, mode="edge")

    def compensate(self, ref_bordered, mv):
        """The reference frame with every 16x16 square moved by its vector."""
        dy = np.repeat(np.repeat(mv[..., 0], self.mb, 0), self.mb, 1)
        dx = np.repeat(np.repeat(mv[..., 1], self.mb, 0), self.mb, 1)
        return ref_bordered[self._ys + dy, self._xs + dx]

    def estimate(self, cur, ref):
        """A motion vector (dy, dx) for every square: a search at half size
        over the whole range, then one pixel around the best."""
        H, W, mb, mbh, mbw = self.H, self.W, self.mb, self.mbh, self.mbw
        h2, w2, half, r2 = H // 2, W // 2, mb // 2, RANGE // 2
        c2 = cur.reshape(h2, 2, w2, 2).sum(axis=(1, 3))
        s2 = np.pad(ref.reshape(h2, 2, w2, 2).sum(axis=(1, 3)), r2, mode="edge")
        best = np.full((mbh, mbw), np.inf, dtype=np.float32)
        vec = np.zeros((mbh, mbw, 2), dtype=np.int32)
        steps = sorted(((dy, dx) for dy in range(-r2, r2 + 1)
                        for dx in range(-r2, r2 + 1)),
                       key=lambda d: abs(d[0]) + abs(d[1]))
        for dy, dx in steps:
            sad = np.abs(c2 - s2[r2 + dy:r2 + dy + h2, r2 + dx:r2 + dx + w2])
            cost = sad.reshape(mbh, half, mbw, half).sum(axis=(1, 3)) \
                + 2 * VECTOR_COST * (abs(dy) + abs(dx))
            better = cost < best
            best[better] = cost[better]
            vec[better] = (2 * dy, 2 * dx)
        if not vec.any():
            return vec.astype(np.int8)
        bordered = self._border(ref)
        best[:] = np.inf
        out = vec.copy()
        for oy, ox in sorted(((oy, ox) for oy in (-1, 0, 1) for ox in (-1, 0, 1)),
                             key=lambda d: abs(d[0]) + abs(d[1])):
            cand = np.clip(vec + (oy, ox), -RANGE, RANGE)
            sad = np.abs(cur - self.compensate(bordered, cand))
            cost = sad.reshape(mbh, mb, mbw, mb).sum(axis=(1, 3)) \
                + VECTOR_COST * np.abs(cand).sum(axis=2)
            better = cost < best
            best[better] = cost[better]
            out[better] = cand[better]
        return out.astype(np.int8)

    def _intra(self, X):
        q = np.clip(np.rint(X.mean(axis=1)), 0, 255)
        idx = self.store.nearest_shapes(X - q[:, None])
        rec = np.clip(np.rint(self.S[idx] + q[:, None]), 0, 255)
        return (q.astype(np.uint32) << 16) | idx.astype(np.uint32), rec

    def _frame(self, rec):
        return np.ascontiguousarray(
            B.blocks_to_frame(rec.astype(np.uint8), self.b, self.W, self.H))

    @staticmethod
    def _luma(frame):
        return frame.astype(np.int32).sum(axis=2)

    # ------------------------------------------------------------ encode

    def encode_chunk(self, frames, threshold):
        """Returns the chunk's bytes, the PSNR of every frame, and a dict
        with the sizes of the three streams and the blocks per mode."""
        b, S, store = self.b, self.S, self.store
        lam = float(threshold) * b * b
        n = len(frames)
        vectors = np.zeros((n, self.mbh, self.mbw, 2), dtype=np.int8)
        modes = np.zeros((n, self.nblk), dtype=np.uint8)
        numbers, scores = [], []
        ref = None
        for i, rgb in enumerate(frames):
            cur = self.pad(rgb)
            X = B.frame_to_blocks(cur, b)
            if ref is None:
                codes, rec = self._intra(X)
                modes[i] = 2
                numbers.append(codes)
            else:
                mv = self.estimate(self._luma(cur), self._luma(ref))
                vectors[i] = mv
                rec = B.frame_to_blocks(
                    self.compensate(self._border(ref), mv), b)
                err = ((X - rec) ** 2).sum(axis=1)
                rows = np.flatnonzero(err > lam)
                if len(rows):
                    x, p = X[rows], rec[rows]
                    d = x - p
                    m = np.clip(np.rint(d.mean(axis=1)), -128, 127)
                    idx = store.nearest_shapes(d - m[:, None])
                    r1 = np.clip(np.rint(p + m[:, None] + S[idx]), 0, 255)
                    e1 = ((x - r1) ** 2).sum(axis=1)
                    c1 = ((m + 128).astype(np.uint32) << 16) | idx.astype(np.uint32)
                    mode = np.ones(len(rows), dtype=np.uint8)
                    hard = np.flatnonzero(err[rows] > INTRA_FROM * b * b)
                    if len(hard):
                        c2, r2 = self._intra(x[hard])
                        e2 = ((x[hard] - r2) ** 2).sum(axis=1)
                        won = e2 < e1[hard]
                        h = hard[won]
                        r1[h], e1[h], c1[h], mode[h] = r2[won], e2[won], c2[won], 2
                    keep = err[rows] - e1 > lam
                    rows = rows[keep]
                    modes[i, rows] = mode[keep]
                    rec[rows] = r1[keep]
                    numbers.append(c1[keep])
            ref = self._frame(rec)
            scores.append(min(codec.psnr(
                ref[:self.height, :self.width], rgb), 99.0))
        numbers = np.concatenate(numbers) if numbers else np.zeros(0, np.uint32)
        a = lzma.compress(vectors.tobytes(), preset=6)
        m = lzma.compress(modes.tobytes(), preset=6)
        c = lzma.compress(B._planes(numbers[None, :]), preset=6)
        info = dict(vectors=len(a), modes=len(m), numbers=len(c),
                    corrected=int((modes == 1).sum()),
                    replaced=int((modes == 2).sum()), blocks=modes.size)
        blob = _SIZES.pack(len(a), len(m), len(c), len(numbers)) + a + m + c
        return blob, scores, info

    # ------------------------------------------------------------ decode

    def decode_chunk(self, blob, n):
        """Yield the chunk's `n` RGB frames (each a view of a fresh array).

        Only what changes is touched: squares with a motion vector are
        copied from their place in the frame before, and blocks with a
        number are rebuilt; everything else stays as it was.
        """
        S, b, mb = self.S, self.b, self.mb
        la, lm, lc, count = _SIZES.unpack_from(blob)
        at = _SIZES.size
        vectors = np.frombuffer(lzma.decompress(blob[at:at + la]), dtype=np.int8)
        vectors = vectors.reshape(n, self.mbh, self.mbw, 2)
        modes = np.frombuffer(
            lzma.decompress(blob[at + la:at + la + lm]),
            dtype=np.uint8).reshape(n, self.nblk)
        numbers = B._unplanes(
            lzma.decompress(blob[at + la + lm:at + la + lm + lc]), 1, count)[0]
        bh, bw = self.H // b, self.W // b
        used = 0
        H, W = self.H, self.W
        # frames are kept with a border all round, so that moved squares
        # can be read from beyond the edge
        ref = np.zeros((H + 2 * PAD, W + 2 * PAD, 3), dtype=np.uint8)
        for i in range(n):
            full = ref.copy()
            cur = full[PAD:PAD + H, PAD:PAD + W]
            moved = np.argwhere(vectors[i].any(axis=2))
            if len(moved):
                where = (moved * mb + PAD + vectors[i][moved[:, 0], moved[:, 1]])
                for (my, mx), (y, x) in zip(moved.tolist(), where.tolist()):
                    cur[my * mb:my * mb + mb, mx * mb:mx * mb + mb] = \
                        ref[y:y + mb, x:x + mb]
            coded = np.flatnonzero(modes[i])
            if len(coded):
                codes = numbers[used:used + len(coded)]
                used += len(coded)
                top = (codes >> 16).astype(np.float32)[:, None]
                new = S[codes & 0xFFFF] + top
                # blocks as an array [component, row, column] of 8x8 views
                grid = cur.reshape(bh, b, bw, b, 3).transpose(4, 0, 2, 1, 3)
                c, rest = np.divmod(coded, bh * bw)
                by, bx = np.divmod(rest, bw)
                one = np.flatnonzero(modes[i][coded] == 1)
                if len(one):
                    old = grid[c[one], by[one], bx[one]].reshape(len(one), -1)
                    new[one] += old - 128.0
                new = np.clip(np.rint(new), 0, 255).astype(np.uint8)
                grid[c, by, bx] = new.reshape(-1, b, b)
            full[:PAD, PAD:PAD + W] = cur[0]
            full[PAD + H:, PAD:PAD + W] = cur[-1]
            full[:, :PAD] = full[:, PAD:PAD + 1]
            full[:, PAD + W:] = full[:, PAD + W - 1:PAD + W]
            ref = full
            yield cur[:self.height, :self.width]
