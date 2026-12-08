"""Structural similarity (SSIM) of two RGB frames.

The measure of Wang, Bovik, Sheikh and Simoncelli (2004) with its standard
settings: computed on brightness (luma), with an 11x11 Gaussian window of
standard deviation 1.5 and constants K1 = 0.01, K2 = 0.03, averaged over
all window positions that fit inside the frame.
"""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2


def luma(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)


def ssim_gray(a, b):
    def blur(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)
    ma, mb = blur(a), blur(b)
    va = blur(a * a) - ma * ma
    vb = blur(b * b) - mb * mb
    cov = blur(a * b) - ma * mb
    s = ((2 * ma * mb + C1) * (2 * cov + C2)) / (
        (ma * ma + mb * mb + C1) * (va + vb + C2))
    return float(s[5:-5, 5:-5].mean())


def ssim(a, b):
    """SSIM of two RGB frames (uint8, same size)."""
    return ssim_gray(luma(a), luma(b))


def mean_ssim(pairs, workers=4):
    """Mean SSIM over an iterable of (frame, frame) pairs, and their count."""
    total, n = 0.0, 0
    with ThreadPoolExecutor(workers) as pool:
        batch = []
        for a, b in pairs:
            batch.append(pool.submit(ssim, a.copy(), b.copy()))
            if len(batch) >= 64:
                total += sum(f.result() for f in batch)
                n += len(batch)
                batch = []
        total += sum(f.result() for f in batch)
        n += len(batch)
    return total / max(n, 1), n


def to_db(s):
    """SSIM on a decibel scale, -10 log10(1 - SSIM)."""
    return -10.0 * np.log10(max(1.0 - s, 1e-10))



def vmaf(pairs, geometry, threads=4):
    """Mean VMAF (default model, vmaf_v0.6.1) over an iterable of
    (rebuilt frame, source frame) pairs of RGB frames.  Both are handed to
    ffmpeg as raw RGB, so they are converted to YUV in the same way.
    Returns (score, frames compared)."""
    import json
    import os
    import subprocess
    import tempfile
    import threading

    w, h = geometry.width, geometry.height
    raw = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (w, h),
           "-r", str(geometry.fps)]
    with tempfile.TemporaryDirectory() as tmp:
        log = os.path.join(tmp, "vmaf.json")
        fifos = [os.path.join(tmp, n) for n in ("main", "ref")]
        for f in fifos:
            os.mkfifo(f)
        graph = ("[0:v]format=yuv420p[main];[1:v]format=yuv420p[ref];"
                 "[main][ref]libvmaf=log_fmt=json:log_path=%s:n_threads=%d"
                 % (log, threads))
        proc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-nostdin"] + raw + ["-i", fifos[0]]
            + raw + ["-i", fifos[1], "-lavfi", graph, "-f", "null", "-"])
        import queue
        queues = [queue.Queue(maxsize=32) for _ in fifos]

        def feed(path, q):
            with open(path, "wb") as f:
                while True:
                    buf = q.get()
                    if buf is None:
                        return
                    f.write(buf)
        feeders = [threading.Thread(target=feed, args=a, daemon=True)
                   for a in zip(fifos, queues)]
        for t in feeders:
            t.start()
        for a, b in pairs:
            queues[0].put(a.tobytes())
            queues[1].put(b.tobytes())
        for q in queues:
            q.put(None)
        for t in feeders:
            t.join()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg (libvmaf) failed")
        with open(log) as f:
            result = json.load(f)
    return (float(result["pooled_metrics"]["vmaf"]["mean"]),
            len(result["frames"]))
