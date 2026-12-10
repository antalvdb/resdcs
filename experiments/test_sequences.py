"""Standard test sequences, coded with a library that has never seen them.

Every sequence is encoded with prediction, once with a library learned
from films ("films": the sequences are new to it) and once with a small
library learned from the sequence itself and sent along ("own").  PSNR,
SSIM and VMAF are measured.

    python experiments/test_sequences.py LIBRARY WORKDIR OUT.jsonl SEQ [SEQ ...]
        [--thresholds 8 16 32 64 128] [--own-shapes 4096]

LIBRARY is a block library, for instance the joint library that
full_films.py leaves in its WORKDIR.  WORKDIR receives the sequences' own
libraries and, while a run lasts, its key.
"""

import argparse
import os

from resdcs import blocks
from tradeoff_blocks import run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("library")
    ap.add_argument("workdir")
    ap.add_argument("out")
    ap.add_argument("sequences", nargs="+")
    ap.add_argument("--thresholds", type=float, nargs="+",
                    default=[8, 16, 32, 64, 128])
    ap.add_argument("--own-shapes", type=int, default=4096)
    args = ap.parse_args()
    os.makedirs(args.workdir, exist_ok=True)
    films = blocks.BlockStore(args.library)
    key = os.path.join(args.workdir, "run.bkey")
    for seq in args.sequences:
        name = os.path.splitext(os.path.basename(seq))[0]
        path = os.path.join(args.workdir, "own_%s_%d" % (name, args.own_shapes))
        own = blocks.BlockStore(path) if os.path.isdir(path) else blocks.train(
            [seq], path, block=8, shapes=args.own_shapes, audio_block=0,
            samples=2_000_000)
        for kind, store in (("films", films), ("own", own)):
            for t in args.thresholds:
                run(seq, store, key, args.out, "%s | %s" % (name, kind),
                    kind == "own", ssim=True, vmaf=True, predict=True,
                    threshold=t)
    os.remove(key)


if __name__ == "__main__":
    main()
