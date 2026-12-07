"""Turn the trade-off results into the paper's tables and plot data.

    python experiments/tradeoff_summary.py experiments/results paper/figures
        [--targets 36 33]

Reads tradeoff_blocks.jsonl, tradeoff_tiles.jsonl and reference_x264.jsonl
from the first directory; prints, for each target quality, the shared store
and the key every coder needs (interpolated between the two nearest runs,
with the logarithm of the size taken as linear in dB); and writes pgfplots
coordinates to rd_libraries.tex and tug_of_war.tex in the second directory.
"""

import argparse
import json
import math
import os
from collections import defaultdict

MB = 1e6
MACROS = {  # label of a block run -> name of its curve in rd_libraries.tex
    "shared 8x8, 65536": "rdSharedL", "shared 8x8, 4096": "rdSharedM",
    "shared 8x8, 256": "rdSharedS", "shared 8x8, 16": "rdSharedT",
    "no library 8x8": "rdNone", "own 8x8, 65536": "rdOwnL",
    "own 8x8, 4096": "rdOwnM", "shared 16x16, 65536": "rdSixteen",
    "shared 4x4, 65536": "rdFour",
}


def load(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def at_quality(points, target):
    """Size at `target` dB from (psnr, size) points, or None if no pair of
    points brackets it."""
    points = sorted(points)
    for (p0, s0), (p1, s1) in zip(points, points[1:]):
        if p0 <= target <= p1 and p1 > p0:
            f = (target - p0) / (p1 - p0)
            return math.exp(math.log(s0) + f * (math.log(s1) - math.log(s0)))
    return None


def frontier(points):
    """Keep the points that are not beaten in both size and quality."""
    keep = []
    for p, s in sorted(points, key=lambda x: (x[1], -x[0])):
        if not keep or p > keep[-1][0]:
            keep.append((p, s))
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("figures")
    ap.add_argument("--targets", type=float, nargs="+", default=[36.0, 33.0])
    args = ap.parse_args()

    blocks = defaultdict(list)  # label -> rows
    for row in load(os.path.join(args.results, "tradeoff_blocks.jsonl")):
        blocks[row["label"]].append(row)
    tiles = [r for r in load(os.path.join(args.results, "tradeoff_tiles.jsonl"))
             if r["film"] == "first"]
    x264 = load(os.path.join(args.results, "reference_x264.jsonl"))
    x264_points = [(r["psnr"], r["bytes"] / MB) for r in x264]

    curves = {}  # label -> (store MB, [(psnr, key MB incl. library sent along)])
    for label, rows in blocks.items():
        pts = [(r["psnr"], (r["picture_key_bytes"] + r["library_in_key"]) / MB)
               for r in rows if r["predict"]]
        curves[label] = (rows[0]["store_bytes"] / MB, frontier(pts),
                         max(r["psnr"] for r in rows))

    for target in args.targets:
        print("\nAt %.1f dB:  %-26s %10s %10s %10s" % (
            target, "coder", "store MB", "key MB", "total MB"))
        table = []
        for label, (store, pts, best) in curves.items():
            key = at_quality(pts, target)
            if key is None:
                print("             %-26s %10.2f %10s   (best %.1f dB)"
                      % (label, store, "-", best))
            else:
                table.append((label, store, key))
        for r in tiles:
            if abs(r["psnr"] - target) <= 0.35:
                table.append(("tiles %dx%d grid (%.1f dB)"
                              % (r["grid"], r["grid"], r["psnr"]),
                              r["store_bytes_added"] / MB, r["key_bytes"] / MB))
        key = at_quality(x264_points, target)
        if key is not None:
            table.append(("x264", 0.0, key))
        for label, store, key in sorted(table, key=lambda t: -t[1]):
            print("             %-26s %10.2f %10.4f %10.2f"
                  % (label, store, key, store + key))
        if target == args.targets[0]:
            tug = table

    os.makedirs(args.figures, exist_ok=True)
    with open(os.path.join(args.figures, "rd_libraries.tex"), "w") as f:
        f.write("% written by experiments/tradeoff_summary.py\n")
        for label, (store, pts, _) in curves.items():
            name = MACROS.get(label)
            if name is None:
                continue
            f.write("\\newcommand{\\%s}{%s}\n" % (
                name, " ".join("(%.3f,%.2f)" % (s, p) for p, s in pts)))
        f.write("\\newcommand{\\rdXtwosixfour}{%s}\n" % " ".join(
            "(%.3f,%.2f)" % (s, p) for p, s in sorted(x264_points)))
    with open(os.path.join(args.figures, "tug_of_war.tex"), "w") as f:
        f.write("%% written by experiments/tradeoff_summary.py: "
                "label, shared store MB, key MB at %.1f dB\n" % args.targets[0])
        for label, store, key in sorted(tug, key=lambda t: -t[1]):
            f.write("%% %-28s %10.3f %12.5f\n" % (label, store, key))
    print("\nwrote", os.path.join(args.figures, "rd_libraries.tex"), "and",
          os.path.join(args.figures, "tug_of_war.tex"))
    description_length(blocks, args)
    full_films(load(os.path.join(args.results, "full_films.jsonl")))


def description_length(blocks, args):
    """Two-part code for libraries learned from the film itself: the
    library (model) and the key given the library (data), by library size."""
    own = sorted((rows[0]["shapes"], rows) for label, rows in blocks.items()
                 if label.startswith("own 8x8"))
    lines = ["% written by experiments/tradeoff_summary.py: shapes, "
             "library MB, key MB, total MB"]
    for target in args.targets:
        print("\nTwo-part code at %.1f dB (own libraries, 8x8):" % target)
        print("    %8s %12s %10s %10s" % ("shapes", "library MB", "key MB",
                                          "total MB"))
        lines.append("%% target %.1f dB" % target)
        for shapes, rows in own:
            model = rows[0]["library_in_key"] / MB
            key = at_quality(frontier([(r["psnr"], r["picture_key_bytes"] / MB)
                                       for r in rows if r["predict"]]), target)
            if key is None:
                print("    %8d %12.3f %10s" % (shapes, model, "-"))
                continue
            print("    %8d %12.3f %10.2f %10.2f" % (shapes, model, key,
                                                    model + key))
            lines.append("%% %d %.4f %.3f %.3f" % (shapes, model, key, model + key))
    # curves for a plot of quality over (library, key): one per library
    names = {268: "A", 888: "B", 3968: "C", 16260: "D", 65406: "E",
             20: "T", 264: "S", 3971: "M", 65412: "L"}
    for kind in ("own", "shared"):
        for label, rows in blocks.items():
            if not label.startswith(kind + " 8x8"):
                continue
            size = (rows[0]["library_in_key"] or rows[0]["store_bytes"]) / MB
            pts = frontier([(r["psnr"], r["picture_key_bytes"] / MB)
                            for r in rows if r["predict"]])
            name = names.get(rows[0]["shapes"], "X%d" % rows[0]["shapes"])
            lines.append("\\newcommand{\\dl%s%s}{%s}" % (
                kind.capitalize(), name,
                " ".join("(%.4f,%.3f,%.2f)" % (size, k, p) for p, k in pts)))
    with open(os.path.join(args.figures, "description_length.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def full_films(rows):
    """Whole films: shared, own and joint library at the same quality (the
    middle of the range all three reach)."""
    if not rows:
        return
    films = defaultdict(lambda: defaultdict(list))
    for r in rows:
        film, kind = r["label"].split(" | ")
        films[film][kind].append(r)
    print("\nWhole films, key MB at equal quality (library MB apart):")
    print("    %-22s %6s %8s %14s %14s %8s" % (
        "film", "dB", "shared", "own (+lib)", "joint (+lib)", "frames"))
    for film, kinds in films.items():
        if len(kinds) < 2:
            continue
        lo = max(min(r["psnr"] for r in rs) for rs in kinds.values())
        hi = min(max(r["psnr"] for r in rs) for rs in kinds.values())
        target = (lo + hi) / 2
        cell = {}
        for kind, rs in kinds.items():
            cell[kind] = (at_quality([(r["psnr"], r["picture_key_bytes"] / MB)
                                      for r in rs], target),
                          rs[0]["library_in_key"] / MB)
        def show(kind, lib):
            if kind not in cell or cell[kind][0] is None:
                return "-"
            return ("%.1f (+%.2f)" % cell[kind]) if lib else "%.1f" % cell[kind][0]
        print("    %-22s %6.2f %8s %14s %14s %8d" % (
            film, target, show("shared", False), show("own", True),
            show("joint", True), next(iter(kinds.values()))[0]["frames"]))


if __name__ == "__main__":
    main()
