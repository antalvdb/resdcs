"""Store size against key size at equal quality: block coders.

For a series of block libraries (different numbers of shapes, different
block sizes, learned from other films or from the film itself) the film is
encoded with prediction and the threshold is tuned until the mean PSNR hits
a target.  Every run is appended to a JSON-lines file.

    python experiments/tradeoff_blocks.py FILM WORKDIR OUT.jsonl \
        --learn A.mp4 B.mp4 C.mp4 [--target 36]

WORKDIR receives the libraries and keys (several hundred MB).
"""

import argparse
import json
import lzma
import math
import os
import shutil
import uuid

import numpy as np

from resdcs import blocks, codec


def empty_library(path, block=8, width=680, height=550, fps=24):
    """A library with one flat shape: a block is then its mean brightness."""
    os.makedirs(path, exist_ok=True)
    d = block * block
    np.save(os.path.join(path, "shapes.npy"), np.zeros((1, d), np.int16))
    np.save(os.path.join(path, "coarse.npy"), np.zeros((1, d), np.float32))
    np.save(os.path.join(path, "offsets.npy"), np.array([0, 1], np.int64))
    meta = dict(format=1, kind="blocks", width=width, height=height, fps=fps,
                audio_rate=24000, block=block, shapes=1,
                store_id=str(uuid.uuid4()), learned_from=[])
    with open(os.path.join(path, "meta.json"), "w") as f:
        json.dump(meta, f)
    return blocks.BlockStore(path)


def packed_size(store):
    """Bytes the library takes when it has to be sent along (LZMA)."""
    total = 0
    for name in ("shapes.npy", "coarse.npy", "offsets.npy"):
        with open(os.path.join(store.path, name), "rb") as f:
            total += len(lzma.compress(f.read(), preset=6))
    return total


def key_ssim(film, store, key, max_frames=None):
    """Mean SSIM of the frames rebuilt from a key against the film."""
    from quality import mean_ssim
    return mean_ssim(zip(blocks.render_frames(key, store),
                         codec.read_frames(film, store, max_frames)))


def key_vmaf(film, store, key, max_frames=None):
    """Mean VMAF of the frames rebuilt from a key against the film."""
    from quality import vmaf
    return vmaf(zip(blocks.render_frames(key, store),
                    codec.read_frames(film, store, max_frames)), store)


def run(film, store, key, out, label, sent_along, ssim=False, vmaf=False,
        **settings):
    stats = blocks.encode(film, store, key, **settings)
    picture = stats.stored_bytes - stats.audio_bytes
    row = dict(
        label=label, block=store.block, shapes=len(store),
        store_bytes=0 if sent_along else store.size_bytes,
        library_in_key=packed_size(store) if sent_along else 0,
        picture_key_bytes=picture, frames=stats.frames,
        psnr=float(np.mean(stats.scores)), worst=float(min(stats.scores)),
        seconds=stats.seconds,
        predict=bool(settings.get("predict")),
        threshold=settings.get("threshold"), parts=stats.parts)
    if ssim:
        row["ssim"], counted = key_ssim(film, store, key,
                                        settings.get("max_frames"))
        assert counted == stats.frames, (counted, stats.frames)
    if vmaf:
        row["vmaf"], counted = key_vmaf(film, store, key,
                                        settings.get("max_frames"))
        assert counted == stats.frames, (counted, stats.frames)
    with open(out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print("%-28s %s: %.2f dB, key %.2f MB (+%.2f MB library), store %.2f MB"
          % (label, "t=%.3g" % row["threshold"] if row["predict"] else "plain",
             row["psnr"], picture / 1e6, row["library_in_key"] / 1e6,
             row["store_bytes"] / 1e6)
          + (", SSIM %.4f" % row["ssim"] if ssim else "")
          + (", VMAF %.2f" % row["vmaf"] if vmaf else ""), flush=True)
    return row["psnr"]


def tune(evaluate, target, tolerance=0.1, start=32.0, lowest=0.25,
         highest=4096.0, tries=6):
    """Find the threshold at which evaluate(threshold) == target; quality
    falls as the threshold rises.  Works on the logarithm of the threshold."""
    seen = {}

    def at(t):
        t = float(min(max(t, lowest), highest))
        if t not in seen:
            seen[t] = evaluate(t)
        return seen[t]

    t = start
    for _ in range(tries):
        p = at(t)
        if abs(p - target) <= tolerance:
            return
        above = [x for x in seen if seen[x] >= target]  # too good: raise t
        below = [x for x in seen if seen[x] < target]
        if above and below:
            a, b = max(above), min(below)
            la, lb = math.log(a), math.log(b)
            f = (seen[a] - target) / max(seen[a] - seen[b], 1e-6)
            t = math.exp(la + min(max(f, 0.1), 0.9) * (lb - la))
        elif above:
            if max(above) >= highest:
                return
            t = max(above) * 4
        else:
            if min(below) <= lowest:
                return  # the target cannot be reached with this library
            t = min(below) / 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("film")
    ap.add_argument("workdir")
    ap.add_argument("out")
    ap.add_argument("--learn", nargs="+", required=True,
                    help="other films to learn the shared libraries from")
    ap.add_argument("--target", type=float, default=36.0)
    ap.add_argument("--only", nargs="*", help="labels to run (default: all)")
    ap.add_argument("--thresholds", type=float, nargs="*",
                    help="run just these thresholds, with the libraries "
                         "in WORKDIR (learned first if missing), instead of "
                         "tuning to the target")
    args = ap.parse_args()
    os.makedirs(args.workdir, exist_ok=True)

    # label, block, shapes, learned from the film itself?
    plan = [
        ("shared 8x8, 65536", 8, 65536, False),
        ("shared 8x8, 4096", 8, 4096, False),
        ("shared 8x8, 256", 8, 256, False),
        ("shared 8x8, 16", 8, 16, False),
        ("no library 8x8", 8, 1, False),
        ("own 8x8, 65536", 8, 65536, True),
        ("own 8x8, 16384", 8, 16384, True),
        ("own 8x8, 4096", 8, 4096, True),
        ("own 8x8, 1024", 8, 1024, True),
        ("own 8x8, 256", 8, 256, True),
        ("shared 16x16, 65536", 16, 65536, False),
        ("shared 4x4, 65536", 4, 65536, False),
    ]
    for label, block, shapes, own in plan:
        if args.only and label not in args.only:
            continue
        path = os.path.join(args.workdir, label.replace(" ", "_").replace(",", ""))
        key = path + ".bkey"
        if args.thresholds:
            if os.path.isdir(path):
                store = blocks.BlockStore(path)
            else:
                store = blocks.train([args.film] if own else args.learn, path,
                                     block=block, shapes=shapes, audio_block=0,
                                     samples=6_000_000)
            for t in args.thresholds:
                run(args.film, store, key, args.out, label, own,
                    predict=True, threshold=t)
            os.remove(key)
            continue
        shutil.rmtree(path, ignore_errors=True)
        if shapes == 1:
            store = empty_library(path, block)
        else:
            store = blocks.train([args.film] if own else args.learn, path,
                                 block=block, shapes=shapes, audio_block=0,
                                 samples=6_000_000 if block <= 8 else 3_000_000)
        run(args.film, store, key, args.out, label, own)
        tune(lambda t: run(args.film, store, key, args.out, label, own,
                           predict=True, threshold=t), args.target)
        os.remove(key)


if __name__ == "__main__":
    main()
