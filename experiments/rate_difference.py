"""Rate differences between coders over their common range of quality.

Bjontegaard's measure: the logarithm of the size is interpolated as a
function of PSNR (piecewise cubic, monotone) for both coders, the two
curves are averaged over the PSNR range they share, and the difference is
reported as a percentage of the reference's size.  +100% means twice the
size of the reference at equal quality, averaged over the range.

For the whole films the same is done with SSIM in place of PSNR, on the
scale -10 log10(1 - SSIM), and with VMAF, where the runs recorded them.

    python experiments/rate_difference.py experiments/results
"""

import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np
from scipy.interpolate import PchipInterpolator

from quality import to_db
from tradeoff_summary import frontier, load

MB = 1e6


def rate_difference(reference, other):
    """(percent, low dB, high dB) for two lists of (psnr, size); None when
    the curves share no range or have fewer than two points."""
    curves = []
    for points in (reference, other):
        points = sorted(frontier(points))
        if len(points) < 2:
            return None
        psnr = np.array([p for p, _ in points])
        curves.append((psnr, PchipInterpolator(
            psnr, np.log([s for _, s in points]))))
    lo = max(c[0][0] for c in curves)
    hi = min(c[0][-1] for c in curves)
    if hi - lo < 0.25:  # too little in common (dB or VMAF points)
        return None
    mean = [c[1].integrate(lo, hi) / (hi - lo) for c in curves]
    return 100 * (math.exp(mean[1] - mean[0]) - 1), lo, hi


def show(name, result, unit="dB"):
    if result is None:
        print("    %-34s no common range" % name)
    else:
        print("    %-34s %+8.0f%%   (x%.2f)   over %.1f-%.1f %s" % (
            name, result[0], 1 + result[0] / 100, result[1], result[2], unit))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    args = ap.parse_args()

    def rows(name):
        return load(os.path.join(args.results, name))

    x264 = [(r["psnr"], r["bytes"] / MB) for r in rows("reference_x264.jsonl")]
    excerpt = defaultdict(list)
    for r in rows("tradeoff_blocks.jsonl"):
        if r["predict"]:
            excerpt[r["label"]].append(
                (r["psnr"], (r["picture_key_bytes"] + r["library_in_key"]) / MB))
    print("Three-minute excerpt, against x264:")
    for label, points in excerpt.items():
        show(label, rate_difference(x264, points))
    print("Three-minute excerpt, own against shared library (65536 shapes):")
    show("own 8x8, 65536", rate_difference(excerpt["shared 8x8, 65536"],
                                           excerpt["own 8x8, 65536"]))

    compare(args.results, rows, "full_films.jsonl", "reference_%s_full.jsonl",
            "shared", ("joint", "own"), "whole film")
    compare(args.results, rows, "test_sequences.jsonl",
            "reference_%s_sequences.jsonl", "films", ("own",), "test sequence")


def compare(results, rows, runs, reference_name, base, others, what):
    """Rate differences for the runs in one file: every library against
    the reference coders, and the other libraries against `base`."""
    if not os.path.exists(os.path.join(results, runs)):
        return
    for measure, unit in (("psnr", "dB"), ("ssim", "dB of SSIM"),
                          ("vmaf", "VMAF")):
        def quality(r):
            return to_db(r["ssim"]) if measure == "ssim" else r[measure]
        references = {}
        for codec in ("x264", "x265", "av1"):
            name = reference_name % codec
            if not os.path.exists(os.path.join(results, name)):
                continue
            references[codec] = defaultdict(list)
            for r in rows(name):
                if measure in r:
                    references[codec][os.path.splitext(r["film"])[0]].append(
                        (quality(r), r["bytes"] / MB))
        films = defaultdict(lambda: defaultdict(list))
        for r in rows(runs):
            if measure in r:
                film, kind = r["label"].split(" | ")
                films[film][kind].append((quality(r), (
                    r["picture_key_bytes"] + r["library_in_key"]) / MB))
        for film, kinds in films.items():
            print("%s (%s), at equal %s:" % (film, what, measure.upper()))
            for codec, reference in references.items():
                for kind in (base,) + tuple(others):
                    if kind in kinds and film in reference:
                        show("%s against %s" % (kind, codec), rate_difference(
                            reference[film], kinds[kind]), unit)
                if codec != "x264" and film in reference:
                    show("%s against x264" % codec, rate_difference(
                        references["x264"][film], reference[film]), unit)
            for kind in others:
                if kind in kinds and base in kinds:
                    show("%s against %s" % (kind, base),
                         rate_difference(kinds[base], kinds[kind]), unit)

if __name__ == "__main__":
    main()
