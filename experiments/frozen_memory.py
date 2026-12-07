"""Generalisation from a frozen memory, as a function of the unit's size.

A memory is filled with fragments (tiles of one colour component) of one
film and then frozen.  A second film, which the memory has never seen, is
rebuilt from it: every tile is replaced by the stored tile most like it.
This is done for tiles from the whole frame down to 8x8 pixels, for
memories of different sizes, and in two ways: the stored tile as it is, or
with its brightness shifted to that of the tile it replaces (which is what
the 8 bits of mean brightness do in the block coder).

    python experiments/frozen_memory.py MEMORY_FILM NEW_FILM OUT.jsonl
        [--figure OUT.png] [--start 0] [--start2 120] [--seconds 180]
        [--ssim OUT2.jsonl] [--ssim-frames 12] [--skip-tiles]

Frames are cropped to 672x544 so that all tile sizes divide them.

With --ssim, whole frames of the new film are rebuilt as well (all tiles,
from the full memory) and their structural similarity to the source is
measured, on the part of the frame that is not a black bar.  --skip-tiles
leaves out the measurements per tile, which are then not appended to
OUT.jsonl.
"""

import argparse
import json

import cv2
import numpy as np

from quality import ssim
from tradeoff_tiles import read_frames

W, H = 672, 544
SIZES = [(544, 672), (272, 336), (136, 168), (68, 84), (34, 42), (17, 21),
         (8, 8)]
SHORTLIST = 16  # stored tiles compared in full, chosen by thumbnail


def crop(rgb):
    y, x = (rgb.shape[0] - H) // 2, (rgb.shape[1] - W) // 2
    return rgb[y:y + H, x:x + W]


def cut(frame, size):
    """All tiles of all three components: (n, th, tw) uint8."""
    th, tw = size
    x = frame.reshape(H // th, th, W // tw, tw, 3).transpose(4, 0, 2, 1, 3)
    return x.reshape(-1, th, tw)


def paste(tiles, size):
    th, tw = size
    x = tiles.reshape(3, H // th, W // tw, th, tw).transpose(1, 3, 2, 4, 0)
    return x.reshape(H, W, 3)


def thumbs(tiles):
    """Small versions of the tiles (at most 8x8), as float32 rows."""
    side = (min(8, tiles.shape[1]), min(8, tiles.shape[2]))
    out = np.empty((len(tiles), side[0] * side[1]), dtype=np.float32)
    for i, t in enumerate(tiles):
        out[i] = cv2.resize(t, (side[1], side[0]),
                            interpolation=cv2.INTER_AREA).ravel()
    return out


def nearest(memory, mem_thumbs, queries, adjust):
    """For every query tile the best stored tile and the rebuilt tile.

    With `adjust` tiles are compared and used with their mean brightness
    taken out, and the query's own mean is put back."""
    q_thumbs = thumbs(queries)
    m = mem_thumbs
    if adjust:
        q_thumbs = q_thumbs - q_thumbs.mean(axis=1, keepdims=True)
        m = m - m.mean(axis=1, keepdims=True)
    mn = (m * m).sum(axis=1)
    out = np.empty(queries.shape, dtype=np.uint8)
    k = min(SHORTLIST, len(m))
    for a in range(0, len(queries), 512):
        d = mn[None, :] - 2.0 * (q_thumbs[a:a + 512] @ m.T)
        short = np.argpartition(d, k - 1, axis=1)[:, :k]
        for i, cands in enumerate(short):
            q = queries[a + i].astype(np.float32)
            c = memory[cands].astype(np.float32)
            if adjust:
                c += (q.mean() - c.mean(axis=(1, 2)))[:, None, None]
            err = ((c - q) ** 2).sum(axis=(1, 2))
            out[a + i] = np.clip(np.rint(c[err.argmin()]), 0, 255)
    return out


def psnr(a, b):
    mse = float(((a.astype(np.float32) - b.astype(np.float32)) ** 2).mean())
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("memory_film")
    ap.add_argument("new_film")
    ap.add_argument("out")
    ap.add_argument("--figure")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--start2", type=float, default=120.0)
    ap.add_argument("--seconds", type=float, default=180.0)
    ap.add_argument("--every", type=int, default=6,
                    help="keep every n-th frame of the memory film")
    ap.add_argument("--largest", type=int, default=400_000,
                    help="most tiles kept in a memory")
    ap.add_argument("--queries", type=int, default=6_000,
                    help="most tiles of the new film rebuilt per setting")
    ap.add_argument("--show", type=int, default=75,
                    help="second of the new film shown in the figure")
    ap.add_argument("--ssim", help="write whole-frame SSIM to this file")
    ap.add_argument("--ssim-frames", type=int, default=12,
                    help="frames of the new film rebuilt whole")
    ap.add_argument("--skip-tiles", action="store_true")
    args = ap.parse_args()
    rng = np.random.RandomState(0)

    mem_frames = [crop(f) for f in read_frames(
        args.memory_film, args.start, args.seconds)][::args.every]
    new_frames = [crop(f) for f in read_frames(
        args.new_film, args.start2, args.seconds)][::24]
    shown = new_frames[min(args.show, len(new_frames) - 1)]
    print("memory: %d frames; new film: %d frames"
          % (len(mem_frames), len(new_frames)), flush=True)

    # whole frames for SSIM: evenly spread, dark frames left out
    bright = [f for f in new_frames if f.mean() >= 16]
    whole = [bright[i] for i in np.linspace(
        0, len(bright) - 1, min(args.ssim_frames, len(bright))).astype(int)]
    bars = np.flatnonzero(np.mean([f.mean(axis=(1, 2)) for f in whole],
                                  axis=0) > 6)
    picture = slice(bars.min(), bars.max() + 1)  # rows that are not black bar

    panels = {False: [], True: []}
    for size in SIZES:
        memory = np.concatenate([cut(f, size) for f in mem_frames])
        if len(memory) > args.largest:
            memory = memory[rng.choice(len(memory), args.largest, replace=False)]
        mem_thumbs = thumbs(memory)
        queries = np.concatenate([cut(f, size) for f in new_frames])
        lit = queries.reshape(len(queries), -1).mean(axis=1) >= 16
        queries = queries[lit]  # black tiles are matched by anything
        if len(queries) > args.queries:
            queries = queries[rng.choice(len(queries), args.queries, replace=False)]
        counts = sorted({len(memory)} | {n for n in (1_000, 10_000, 100_000)
                                         if n < len(memory)})
        for adjust in (False, True):
            for n in counts:
                pick = slice(None) if n == len(memory) else \
                    rng.choice(len(memory), n, replace=False)
                if args.skip_tiles:
                    continue
                rebuilt = nearest(memory[pick], mem_thumbs[pick], queries, adjust)
                each = [psnr(a, b) for a, b in zip(rebuilt, queries)]
                row = dict(tile_height=size[0], tile_width=size[1],
                           memory_tiles=n, brightness_adjusted=adjust,
                           queries=len(queries), psnr_overall=psnr(rebuilt, queries),
                           psnr_median=float(np.median(each)),
                           share_30db=float(np.mean(np.array(each) >= 30)),
                           share_25db=float(np.mean(np.array(each) >= 25)))
                with open(args.out, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print("tile %3dx%-3d memory %7d %s: overall %.1f dB, median "
                      "%.1f dB, >=30 dB %.0f%%"
                      % (size[1], size[0], n,
                         "adjusted" if adjust else "as is   ",
                         row["psnr_overall"], row["psnr_median"],
                         100 * row["share_30db"]), flush=True)
            if args.ssim:
                pairs = [(paste(nearest(memory, mem_thumbs, cut(f, size),
                                        adjust), size)[picture], f[picture])
                         for f in whole]
                row = dict(tile_height=size[0], tile_width=size[1],
                           memory_tiles=len(memory),
                           brightness_adjusted=adjust, frames=len(pairs),
                           ssim=float(np.mean([ssim(a, b) for a, b in pairs])),
                           psnr=float(np.mean([psnr(a, b) for a, b in pairs])))
                with open(args.ssim, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print("tile %3dx%-3d memory %7d %s: whole frames SSIM %.3f, "
                      "%.1f dB" % (size[1], size[0], len(memory),
                                   "adjusted" if adjust else "as is   ",
                                   row["ssim"], row["psnr"]), flush=True)
            if args.figure:
                tiles = cut(shown, size)
                panels[adjust].append(
                    paste(nearest(memory, mem_thumbs, tiles, adjust), size))

    if args.figure:
        lit = np.flatnonzero(shown.mean(axis=(1, 2)) > 6)  # skip black bars
        band = slice(lit.min() // 2, lit.max() // 2 + 1)

        def strip(images):
            small = [cv2.resize(i, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
                     for i in images]
            return np.hstack(small)[band]
        half = len(SIZES) // 2 + 1
        rows = []
        for adjust in (False, True):
            images = [shown] + panels[adjust]
            rows.append(strip(images[:half]))
            rows.append(strip(images[half:]))
        cv2.imwrite(args.figure, cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
        print("wrote", args.figure)


if __name__ == "__main__":
    main()
