"""Reference points from standard coders on the same RGB frames the coders
see, measured the same way: H.264 (x264, medium preset; the default),
H.265 (x265, medium preset) or AV1 (SVT-AV1, preset 6).

    python experiments/reference_x264.py FILM OUT.jsonl [--frames N]
        [--codec x264|x265|av1] [--crf 18 23 28 33 38]
"""

import argparse
import json
import os
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np

from resdcs import codec
from quality import mean_ssim, vmaf

G = SimpleNamespace(width=680, height=550, fps=24)

CODECS = {
    "x264": ["-c:v", "libx264", "-preset", "medium"],
    "x265": ["-c:v", "libx265", "-preset", "medium",
             "-x265-params", "log-level=error"],
    "av1": ["-c:v", "libsvtav1", "-preset", "6",
            "-svtav1-params", "lp=0"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("film")
    ap.add_argument("out")
    ap.add_argument("--frames", type=int)
    ap.add_argument("--codec", choices=sorted(CODECS), default="x264")
    ap.add_argument("--crf", type=int, nargs="+", default=[18, 23, 28, 33, 38])
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        for crf in args.crf:
            out = os.path.join(tmp, "reference.mp4")
            # colour conversion is spelled out so that decoding inverts it
            enc = subprocess.Popen(
                ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo",
                 "-pix_fmt", "rgb24", "-s", "%dx%d" % (G.width, G.height),
                 "-r", str(G.fps), "-i", "-",
                 "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                 ] + CODECS[args.codec] + ["-crf", str(crf),
                 "-colorspace", "bt709", "-color_primaries", "bt709",
                 "-color_trc", "bt709", "-color_range", "tv", out],
                stdin=subprocess.PIPE)
            for rgb in codec.read_frames(args.film, G, args.frames):
                enc.stdin.write(rgb.tobytes())
            enc.stdin.close()
            if enc.wait() != 0:
                raise RuntimeError(args.codec + " failed")
            scores = [min(codec.psnr(a, b), 99.0) for a, b in zip(
                codec.read_frames(out, G),
                codec.read_frames(args.film, G, args.frames))]
            ssim, _ = mean_ssim(zip(
                codec.read_frames(out, G),
                codec.read_frames(args.film, G, args.frames)))
            score, _ = vmaf(zip(
                codec.read_frames(out, G),
                codec.read_frames(args.film, G, args.frames)), G)
            row = dict(film=os.path.basename(args.film), codec=args.codec,
                       crf=crf,
                       frames=len(scores), bytes=os.path.getsize(out),
                       psnr=float(np.mean(scores)), worst=float(min(scores)),
                       ssim=ssim, vmaf=score)
            with open(args.out, "a") as f:
                f.write(json.dumps(row) + "\n")
            print("crf %d: %.2f dB, SSIM %.4f, VMAF %.2f, %.2f MB"
                  % (crf, row["psnr"], ssim, score, row["bytes"] / 1e6),
                  flush=True)


if __name__ == "__main__":
    main()
