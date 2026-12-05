"""Encoder and decoder.

Encoding a movie:
  every frame is scaled to the store's geometry and split into its R, G and
  B components; each component is JPEG-compressed on its own (no inter-frame
  coding) to roughly `target_bytes`.  The 1/fps second of audio that goes
  with the frame is the fourth snippet.  Each snippet is looked up in the
  shared store; if it (or a near-duplicate) is already there its number is
  reused, otherwise it is added.  The four numbers go into the key.

Decoding a key:
  look up four snippets per frame, decode the three JPEGs, stack them into
  an RGB frame, and append the audio.
"""

import os
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from .key import Key
from .store import AUDIO, SIG_SIDE, VIDEO

SILENCE_PEAK = 64  # 16-bit samples below this peak count as silence


# ------------------------------------------------------------------ snippets


def jpeg_encode(plane, quality):
    ok, buf = cv2.imencode(
        ".jpg", plane,
        [cv2.IMWRITE_JPEG_QUALITY, int(quality), cv2.IMWRITE_JPEG_OPTIMIZE, 1],
    )
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def jpeg_decode(data):
    plane = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if plane is None:
        raise ValueError("snippet is not a decodable JPEG")
    return plane


def encode_plane(plane, target_bytes=5000, quality=None):
    """JPEG-compress one colour component.

    With a fixed `quality` that is used as is; otherwise the highest quality
    whose output fits in `target_bytes` is searched for.
    """
    if quality is not None:
        return jpeg_encode(plane, quality)
    lo, hi = 1, 95
    best = jpeg_encode(plane, lo)
    if len(best) > target_bytes:
        return best
    while lo < hi:
        mid = (lo + hi + 1) // 2
        data = jpeg_encode(plane, mid)
        if len(data) <= target_bytes:
            lo, best = mid, data
        else:
            hi = mid - 1
    return best


def signature(plane):
    return cv2.resize(plane, (SIG_SIDE, SIG_SIDE), interpolation=cv2.INTER_AREA)


def psnr(a, b):
    mse = cv2.norm(a, b, cv2.NORM_L2SQR) / a.size
    if mse == 0:
        return float("inf")
    return 10.0 * np.log10(255.0 * 255.0 / mse)


# -------------------------------------------------------------------- source


def _video_filter(store):
    w, h, fps = store.width, store.height, store.fps
    return (
        "fps={fps},scale={w}:{h}:force_original_aspect_ratio=decrease,"
        "pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1"
    ).format(w=w, h=h, fps=fps)


def read_audio(src, store, max_frames=None):
    """All audio of `src` as mono int16 at the store's rate (empty if none)."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", src, "-vn", "-ac", "1",
           "-ar", str(store.audio_rate)]
    if max_frames is not None:
        cmd += ["-t", "%.6f" % (max_frames / store.fps)]
    cmd += ["-f", "s16le", "-"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if proc.returncode != 0:
        return np.zeros(0, dtype=np.int16)
    raw = proc.stdout
    return np.frombuffer(raw[: len(raw) // 2 * 2], dtype="<i2")


def read_frames(src, store, max_frames=None):
    """Yield RGB frames of `src` at the store's geometry and frame rate."""
    w, h = store.width, store.height
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", src, "-an",
           "-vf", _video_filter(store)]
    if max_frames is not None:
        cmd += ["-frames:v", str(max_frames)]
    cmd += ["-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = w * h * 3
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
    except GeneratorExit:  # consumer stopped early
        proc.kill()
        raise
    finally:
        proc.stdout.close()
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg could not read %s" % src)


def audio_chunk(audio, frame_no, spf):
    chunk = audio[frame_no * spf : (frame_no + 1) * spf]
    if len(chunk) < spf:
        chunk = np.concatenate([chunk, np.zeros(spf - len(chunk), dtype=np.int16)])
    if int(np.abs(chunk.astype(np.int32)).max()) < SILENCE_PEAK:
        chunk = np.zeros(spf, dtype=np.int16)
    return chunk.astype("<i2").tobytes()


# -------------------------------------------------------------------- encode


class EncodeStats:
    def __init__(self):
        self.frames = 0
        self.new = [0, 0]  # video, audio
        self.exact = [0, 0]
        self.near = 0
        self.bytes_added = 0
        self.seconds = 0.0

    @property
    def snippets(self):
        return self.frames * 4

    @property
    def reused(self):
        return sum(self.exact) + self.near


def _prepare_frame(rgb, target_bytes, quality):
    """The expensive, store-independent part of encoding one frame: for each
    colour component the JPEG snippet, its thumbnail, and how well the
    snippet reproduces the component."""
    out = []
    for c in range(3):
        plane = np.ascontiguousarray(rgb[:, :, c])
        data = encode_plane(plane, target_bytes, quality)
        out.append((data, signature(plane), psnr(jpeg_decode(data), plane)))
    return out


def _prepared(frames, target_bytes, quality, workers):
    """Yield (rgb, prepared components) in frame order, preparing up to
    `workers` frames in parallel processes."""
    if workers <= 1:
        for rgb in frames:
            yield rgb, _prepare_frame(rgb, target_bytes, quality)
        return
    pending = deque()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for rgb in frames:
            pending.append(
                (rgb, pool.submit(_prepare_frame, rgb, target_bytes, quality))
            )
            if len(pending) >= 3 * workers:
                rgb, future = pending.popleft()
                yield rgb, future.result()
        while pending:
            rgb, future = pending.popleft()
            yield rgb, future.result()


def encode(src, store, target_bytes=5000, quality=None, near_reuse=True,
           reuse_slack=1.5, min_psnr=None, sig_tol=None, candidates=None,
           max_frames=None, progress=None, workers=None):
    """Encode `src` against `store`; returns (Key, EncodeStats).

    Exact duplicates are always reused.  With `near_reuse`, a stored snippet
    is also used instead of a new one when, decoded, it reproduces the
    component no more than `reuse_slack` dB worse than a fresh snippet
    would.  Stored snippets are shortlisted by thumbnail: every thumbnail
    cell within `sig_tol` grey levels (default 3), best `candidates`
    (default 2) checked.

    `min_psnr` widens this to not-so-near duplicates: any stored snippet
    that reproduces the component at `min_psnr` dB or better is good
    enough, however much better a fresh one would be.  The shortlist is
    then wider too: thumbnails within `sig_tol` grey levels on average
    (default 16), best 8 checked.  Of the candidates that pass, the one
    that reproduces the component best is used.

    JPEG compression runs in `workers` processes (default: all cores); the
    store is only touched from this process, in frame order, so the result
    does not depend on the number of workers.
    """
    wide = min_psnr is not None
    if sig_tol is None:
        sig_tol = 16 if wide else 3
    if candidates is None:
        candidates = 8 if wide else 2
    checkers = ThreadPoolExecutor(max_workers=candidates)

    def best_candidate(cands, plane, floor):
        scores = checkers.map(
            lambda sid: psnr(jpeg_decode(store.get(sid)), plane), cands
        )
        score, sid = max(zip(scores, cands), key=lambda x: x[0])
        return sid if score >= floor else None

    if workers is None:
        workers = os.cpu_count() or 1
    stats = EncodeStats()
    started = time.time()
    audio = read_audio(src, store, max_frames)
    spf = store.samples_per_frame
    ids = []

    frames = read_frames(src, store, max_frames)
    for rgb, prepared in _prepared(frames, target_bytes, quality, workers):
        frame_no = stats.frames
        row = []
        for c, (data, sig, fresh_psnr) in enumerate(prepared):
            sid = store.find_exact(VIDEO, data)
            if sid is not None:
                stats.exact[VIDEO] += 1
                row.append(sid)
                continue
            if near_reuse:
                cands = store.candidates(sig, sig_tol, candidates, average=wide)
                if cands:
                    plane = np.ascontiguousarray(rgb[:, :, c])
                    floor = fresh_psnr - reuse_slack
                    if wide:
                        floor = min(floor, min_psnr)
                    sid = best_candidate(cands, plane, floor)
            if sid is not None:
                stats.near += 1
            else:
                sid = store.add(VIDEO, data, sig)
                stats.new[VIDEO] += 1
                stats.bytes_added += len(data)
            row.append(sid)

        data = audio_chunk(audio, frame_no, spf)
        sid = store.find_exact(AUDIO, data)
        if sid is not None:
            stats.exact[AUDIO] += 1
        else:
            sid = store.add(AUDIO, data)
            stats.new[AUDIO] += 1
            stats.bytes_added += len(data)
        row.append(sid)

        ids.append(row)
        stats.frames += 1
        if progress and stats.frames % 24 == 0:
            progress(stats)

    checkers.shutdown()
    stats.seconds = time.time() - started
    return Key(ids, store.store_id), stats


# -------------------------------------------------------------------- decode


def check_key(key, store):
    if key.store_id != store.store_id:
        raise ValueError("this key was not made for this store")
    if len(key) and int(key.ids.max()) >= len(store):
        raise ValueError("key refers to snippets that are not in the store")


def render_frames(key, store, cache=64):
    """Yield (rgb frame, audio bytes) for every frame of `key`."""
    check_key(key, store)

    @lru_cache(maxsize=cache)
    def plane(sid):
        return jpeg_decode(store.get(sid))

    for r, g, b, a in key.ids.tolist():
        yield np.dstack([plane(r), plane(g), plane(b)]), bytes(store.get(a))


def decode(key, store, out_path, crf=18):
    """Play `key` back from `store` into a video file."""
    check_key(key, store)
    with tempfile.TemporaryDirectory() as tmp:
        audio_path = os.path.join(tmp, "audio.s16le")
        with open(audio_path, "wb") as f:
            for a in key.ids[:, 3].tolist():
                f.write(store.get(a))
        cmd = [
            "ffmpeg", "-v", "error", "-nostdin", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", "%dx%d" % (store.width, store.height),
            "-r", str(store.fps), "-i", "-",
            "-f", "s16le", "-ar", str(store.audio_rate), "-ac", "1",
            "-i", audio_path,
            "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", out_path,
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            for rgb, _ in render_frames(key, store):
                proc.stdin.write(np.ascontiguousarray(rgb).tobytes())
        finally:
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("ffmpeg could not write %s" % out_path)
    return len(key)


# ---------------------------------------------------------------------- play

_REDUCED = {
    1: cv2.IMREAD_GRAYSCALE,
    2: cv2.IMREAD_REDUCED_GRAYSCALE_2,
    4: cv2.IMREAD_REDUCED_GRAYSCALE_4,
    8: cv2.IMREAD_REDUCED_GRAYSCALE_8,
}


def _stream(frames, audio, width, height, store, title, player):
    """Send RGB `frames` and `audio` chunks, uncompressed, through ffmpeg
    (which only interleaves them) into a player.  The player paces the
    stream; closing its window stops it.  Returns the frames sent."""
    if player is None:
        player = ["ffplay", "-v", "error", "-autoexit",
                  "-window_title", title, "-i", "-"]
    with tempfile.TemporaryDirectory() as tmp:
        fifo = os.path.join(tmp, "audio")
        os.mkfifo(fifo)
        mux = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-nostdin",
             "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", "%dx%d" % (width, height),
             "-r", str(store.fps), "-i", "pipe:0",
             "-f", "s16le", "-ar", str(store.audio_rate), "-ac", "1",
             "-i", fifo,
             "-c:v", "rawvideo", "-c:a", "pcm_s16le", "-f", "nut", "pipe:1"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        show = subprocess.Popen(player, stdin=mux.stdout)
        mux.stdout.close()

        def feed_audio():
            try:
                with open(fifo, "wb") as f:
                    for chunk in audio:
                        f.write(chunk)
            except OSError:
                pass  # player closed

        audio_thread = threading.Thread(target=feed_audio, daemon=True)
        audio_thread.start()

        sent = 0
        try:
            for frame in frames:
                mux.stdin.write(frame.tobytes())
                sent += 1
        except (BrokenPipeError, KeyboardInterrupt):
            pass  # player closed or interrupted
        finally:
            try:
                mux.stdin.close()
            except OSError:
                pass
            try:
                show.wait()
            except KeyboardInterrupt:
                show.terminate()
                show.wait()
            if mux.poll() is None:
                mux.terminate()
            mux.wait()
            # unblock the audio thread if ffmpeg never opened the fifo
            try:
                os.close(os.open(fifo, os.O_RDONLY | os.O_NONBLOCK))
            except OSError:
                pass
            audio_thread.join(timeout=2)
    return sent


def play(key, store, start=0.0, title="resdcs", player=None):
    """Play `key` straight from `store` in a window, without writing a file.

    Frames and audio are rebuilt on the fly.  `player` replaces the ffplay
    command (it must read the stream from stdin).  Returns the number of
    frames sent.
    """
    check_key(key, store)
    first = max(0, min(len(key), int(round(start * store.fps))))
    ids = key.ids[first:]

    @lru_cache(maxsize=64)
    def plane(sid):
        return jpeg_decode(store.get(sid))

    frames = (np.dstack([plane(r), plane(g), plane(b)])
              for r, g, b, _ in ids.tolist())
    audio = (store.get(a) for a in ids[:, 3].tolist())
    return _stream(frames, audio, store.width, store.height, store, title,
                   player)


def grid_layout(movies):
    cols = int(np.ceil(np.sqrt(movies)))
    return cols, int(np.ceil(movies / cols))


def play_grid(keys, store, movies=16, start=0.0, scale=2, title="resdcs",
              player=None):
    """Play `movies` films at once in a grid, straight from `store`.

    The films are taken from `keys` in turn; when there are fewer keys than
    tiles, a key is reused starting at evenly spread points, and every tile
    wraps around at its end.  Each tile is rebuilt from its own four
    snippets per frame with no caching; tiles are shown at 1/`scale` size
    (1, 2, 4 or 8).  The sound is that of the first tile.  Playback lasts as
    long as the first tile's film.  Returns the number of grid frames sent.
    """
    for key in keys:
        check_key(key, store)
    flag = _REDUCED[scale]
    tw, th = -(-store.width // scale), -(-store.height // scale)
    cols, rows = grid_layout(movies)
    first = max(0, min(len(keys[0]) - 1, int(round(start * store.fps))))

    tiles = []  # (ids, offset)
    for m in range(movies):
        key = keys[m % len(keys)]
        turn = m // len(keys)  # how often this key was used before
        uses = -(-(movies - m % len(keys)) // len(keys))
        offset = first if m == 0 else (
            first + turn * len(key) // uses) % len(key)
        tiles.append((key.ids, offset))
    total = len(keys[0]) - first

    def build(args):
        canvas, m, t = args
        ids, offset = tiles[m]
        r, g, b, _ = ids[(offset + t) % len(ids)].tolist()
        y, x = (m // cols) * th, (m % cols) * tw
        for c, sid in enumerate((r, g, b)):
            data = np.frombuffer(store.get(sid), dtype=np.uint8)
            canvas[y:y + th, x:x + tw, c] = cv2.imdecode(data, flag)

    pool = ThreadPoolExecutor(max_workers=min(movies, os.cpu_count() or 1))

    def frames():
        for t in range(total):
            canvas = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
            list(pool.map(build, [(canvas, m, t) for m in range(movies)]))
            yield canvas

    ids0 = tiles[0][0]
    audio = (store.get(ids0[(first + t) % len(ids0), 3]) for t in range(total))
    try:
        return _stream(frames(), audio, cols * tw, rows * th, store, title,
                       player)
    finally:
        pool.shutdown()


# --------------------------------------------------------------------- bench


def bench(keys, store, movies=16, seconds=5.0):
    """Render `movies` movies at once for `seconds` of movie time.

    Every frame of every movie is rebuilt from scratch: four lookups, three
    JPEG decodes, one RGB frame.  No caching, single thread.  Returns a dict
    with the measured rates.
    """
    for key in keys:
        check_key(key, store)
    rng = np.random.RandomState(0)
    playing = []
    for m in range(movies):
        key = keys[m % len(keys)]
        playing.append((key.ids, int(rng.randint(len(key)))))
    ticks = int(round(seconds * store.fps))
    frames = 0
    started = time.perf_counter()
    for t in range(ticks):
        for ids, start in playing:
            r, g, b, a = ids[(start + t) % len(ids)].tolist()
            np.dstack([jpeg_decode(store.get(r)), jpeg_decode(store.get(g)),
                       jpeg_decode(store.get(b))])
            bytes(store.get(a))
            frames += 1
    elapsed = time.perf_counter() - started
    needed = movies * store.fps * 4
    achieved = frames * 4 / elapsed
    return dict(
        movies=movies,
        frames=frames,
        elapsed=elapsed,
        needed_snippets_per_s=needed,
        achieved_snippets_per_s=achieved,
        realtime_factor=achieved / needed,
    )


def log(msg):
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()
