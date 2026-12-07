"""Encoding and playback rates of the three coders, measured the same way.

Encoding: the first 100 seconds of a film, all cores, into a new component
store (10 KB snippets), and into block keys without and with prediction.
Playback: the real play functions, with the player replaced by a sink, so
the rate is that of rebuilding picture and sound and handing them on; one
film at full size (its last two minutes) and sixteen staggered copies in a
grid at half size (30 seconds).

    python experiments/speed.py FILM COMPONENT_STORE COMPONENT_KEY \
        BLOCK_STORE BLOCK_KEY PREDICTED_KEY WORKDIR OUT.jsonl
"""

import argparse
import json
import os
import shutil
import time

from resdcs import blocks, codec
from resdcs.key import Key
from resdcs.store import Store

SINK = ["sh", "-c", "cat > /dev/null"]


def rate(play, frames_total, fps, seconds):
    start = max(0.0, frames_total / fps - seconds)
    started = time.perf_counter()
    sent = play(start)
    return sent / (time.perf_counter() - started)


def main():
    ap = argparse.ArgumentParser()
    for name in ("film", "component_store", "component_key", "block_store",
                 "block_key", "predicted_key", "workdir", "out"):
        ap.add_argument(name)
    ap.add_argument("--frames", type=int, default=2400)
    args = ap.parse_args()
    shutil.rmtree(args.workdir, ignore_errors=True)
    os.makedirs(args.workdir)
    row = {}

    started = time.perf_counter()
    new = Store.create(os.path.join(args.workdir, "store"))
    codec.encode(args.film, new, target_bytes=10000, max_frames=args.frames)
    row["components_encode"] = args.frames / (time.perf_counter() - started)
    bstore = blocks.BlockStore(args.block_store)
    for name, predict in (("blocks_encode", False), ("predicted_encode", True)):
        started = time.perf_counter()
        blocks.encode(args.film, bstore, os.path.join(args.workdir, "k.bkey"),
                      max_frames=args.frames, predict=predict)
        row[name] = args.frames / (time.perf_counter() - started)
    print({k: round(v, 1) for k, v in row.items()}, flush=True)

    store = Store(args.component_store)
    key = Key.load(args.component_key)
    fps = store.fps
    row["components_one"] = rate(
        lambda s: codec.play(key, store, start=s, player=SINK), len(key), fps, 120)
    row["components_sixteen"] = rate(
        lambda s: codec.play_grid([key], store, 16, start=s, player=SINK),
        len(key), fps, 30)
    for name, path in (("blocks", args.block_key),
                       ("predicted", args.predicted_key)):
        n = blocks.key_frames(path)
        row[name + "_one"] = rate(
            lambda s: blocks.play(path, bstore, start=s, player=SINK), n, fps, 120)
        row[name + "_sixteen"] = rate(
            lambda s: blocks.play_grid([path], bstore, 16, start=s, player=SINK),
            n, fps, 30)
    print({k: round(v, 1) for k, v in row.items()}, flush=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(row) + "\n")
    shutil.rmtree(args.workdir)


if __name__ == "__main__":
    main()
