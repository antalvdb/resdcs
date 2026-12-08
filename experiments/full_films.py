"""A shared library against a film's own, on whole films.

Every film is encoded with prediction three times: with a library learned
from the other films ("shared": the film is new to it), with a library
learned from the film itself and sent along with the key ("own"), and with
one library learned from all films together and sent once ("joint").

    python experiments/full_films.py WORKDIR OUT.jsonl FILM FILM [FILM ...]
        [--thresholds 16 64] [--shapes 65536] [--ssim] [--vmaf]
        [--keep-keys]

WORKDIR receives the libraries and, while a run lasts, its key.
"""

import argparse
import os

from resdcs import blocks
from tradeoff_blocks import run


def library(path, sources, shapes):
    if os.path.isdir(path):
        return blocks.BlockStore(path)
    return blocks.train(sources, path, block=8, shapes=shapes, audio_block=0,
                        samples=6_000_000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir")
    ap.add_argument("out")
    ap.add_argument("films", nargs="+")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[16, 64])
    ap.add_argument("--shapes", type=int, default=65536)
    ap.add_argument("--kinds", nargs="+", default=["shared", "own", "joint"])
    ap.add_argument("--ssim", action="store_true",
                    help="also measure SSIM (decodes every key once)")
    ap.add_argument("--vmaf", action="store_true",
                    help="also measure VMAF (decodes every key once)")
    ap.add_argument("--keep-keys", action="store_true",
                    help="leave every run's key in WORKDIR/keys")
    args = ap.parse_args()
    os.makedirs(args.workdir, exist_ok=True)
    names = [os.path.splitext(os.path.basename(f))[0] for f in args.films]

    for kind in args.kinds:
        for film, name in zip(args.films, names):
            if kind == "shared":
                sources = [f for f in args.films if f != film]
                path = os.path.join(args.workdir, "shared_without_" + name)
            elif kind == "own":
                sources, path = [film], os.path.join(args.workdir, "own_" + name)
            else:
                sources, path = args.films, os.path.join(args.workdir, "joint")
            store = library(path, sources, args.shapes)
            for t in args.thresholds:
                key = os.path.join(args.workdir, "run.bkey")
                if args.keep_keys:
                    os.makedirs(os.path.join(args.workdir, "keys"), exist_ok=True)
                    key = os.path.join(args.workdir, "keys", "%s_%s_t%g.bkey"
                                       % (name, kind, t))
                # the library's packed size is recorded for "own" and
                # "joint"; a joint library is sent once for all films
                run(film, store, key, args.out, "%s | %s" % (name, kind),
                    kind != "shared", ssim=args.ssim, vmaf=args.vmaf,
                    predict=True,
                    threshold=t)
                if not args.keep_keys:
                    os.remove(key)


if __name__ == "__main__":
    main()
