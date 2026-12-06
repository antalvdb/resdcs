import argparse
import os
import sys

from . import blocks, codec
from .key import BYTES_PER_FRAME, Key
from .store import DEFAULTS, MAX_SNIPPETS, Store

CHIPCARD_BYTES = 512_000


def _size(n):
    for unit, div in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if n >= div:
            return "%.2f %s" % (n / div, unit)
    return "%d bytes" % n


def cmd_init(args):
    store = Store.create(
        args.store, width=args.width, height=args.height, fps=args.fps,
        audio_rate=args.audio_rate, capacity_bytes=args.capacity,
    )
    store.close()
    print("created store %s" % args.store)


def cmd_encode(args):
    key_path = args.output or os.path.splitext(os.path.basename(args.movie))[0] + ".key"
    with Store.open_or_create(args.store) as store:
        before = len(store)

        def progress(s):
            sys.stderr.write(
                "\r%6d frames, %d new snippets, %d reused, store %s "
                % (s.frames, sum(s.new), s.reused, _size(store.size_bytes))
            )

        key, stats = codec.encode(
            args.movie, store,
            target_bytes=args.target_bytes, quality=args.quality,
            near_reuse=not args.no_near_reuse, reuse_slack=args.reuse_slack,
            min_psnr=args.min_psnr, sig_tol=args.sig_tol,
            candidates=args.candidates, max_frames=args.max_frames,
            progress=None if args.quiet else progress,
            workers=args.workers,
        )
        if not args.quiet:
            sys.stderr.write("\n")
        if not stats.frames:
            sys.exit("no frames could be read from %s" % args.movie)
        stored = key.save(key_path, compress=not args.raw_key)

        print("movie      %s" % args.movie)
        print("frames     %d (%.1f s at %d fps), encoded in %.1f s"
              % (stats.frames, stats.frames / store.fps, store.fps, stats.seconds))
        print("snippets   %d referenced: %d new video, %d new audio, "
              "%d exact reuse, %d near-duplicate reuse"
              % (stats.snippets, stats.new[0], stats.new[1],
                 sum(stats.exact), stats.near))
        print("store      %d -> %d snippets, +%s, now %s of %s"
              % (before, len(store), _size(stats.bytes_added),
                 _size(store.size_bytes), _size(store.capacity_bytes)))
        print("key        %s: %s (raw 24-bit sequence: %s, ratio %.1f:1)"
              % (key_path, _size(stored), _size(key.raw_size),
                 key.raw_size / max(stored, 1)))
        print("chipcard   key %s on a %s card"
              % ("fits" if stored <= CHIPCARD_BYTES else "does NOT fit",
                 _size(CHIPCARD_BYTES)))


def cmd_decode(args):
    key = Key.load(args.key)
    out = args.output or os.path.splitext(args.key)[0] + ".decoded.mp4"
    with Store(args.store) as store:
        n = codec.decode(key, store, out, crf=args.crf)
    print("wrote %s (%d frames)" % (out, n))


def cmd_play(args):
    keys = [Key.load(p) for p in args.keys]
    movies = args.movies or len(keys)
    title = os.path.basename(args.keys[0])
    with Store(args.store) as store:
        if movies == 1:
            codec.play(keys[0], store, start=args.start, title=title)
        else:
            codec.play_grid(keys, store, movies=movies, start=args.start,
                            scale=args.scale,
                            title="%d films at once" % movies)


def cmd_blocks_train(args):
    store = blocks.train(
        args.films, args.output, block=args.block, shapes=args.shapes,
        samples=args.samples, workers=args.workers,
        audio_block=args.audio_block,
        log=None if args.quiet else lambda m: sys.stderr.write(m + "\n"))
    print("block store %s: %d shapes of %dx%d pixels, %s on disk, "
          "%d blocks addressable"
          % (args.output, len(store), store.block, store.block,
             _size(store.size_bytes), store.addressable))
    _print_sound(store)


def _print_sound(store):
    if store.has_audio:
        print("sound      %d wave shapes of %d samples, %d sound blocks "
              "addressable"
              % (store.audio_shapes, store.audio_block,
                 255 * store.audio_shapes))
    else:
        print("sound      none: this store is picture only")


def cmd_blocks_audio(args):
    blocks.train_audio(
        args.films, args.store, block=args.audio_block, workers=args.workers,
        log=None if args.quiet else lambda m: sys.stderr.write(m + "\n"))
    store = blocks.BlockStore(args.store)
    print("block store %s: now %s on disk" % (args.store, _size(store.size_bytes)))
    _print_sound(store)


def cmd_blocks_encode(args):
    store = blocks.BlockStore(args.store)
    key_path = args.output or (
        os.path.splitext(os.path.basename(args.movie))[0] + ".bkey")

    def progress(s):
        sys.stderr.write("\r%6d frames " % s.frames)

    stats = blocks.encode(
        args.movie, store, key_path, hysteresis=args.hysteresis,
        max_frames=args.max_frames, workers=args.workers,
        progress=None if args.quiet else progress,
        predict=args.predict, threshold=args.threshold)
    if not args.quiet:
        sys.stderr.write("\n")
    if not stats.frames:
        sys.exit("no frames could be read from %s" % args.movie)
    scores = stats.scores
    print("movie      %s" % args.movie)
    print("frames     %d (%.1f s at %d fps), encoded in %.1f s"
          % (stats.frames, stats.frames / store.fps, store.fps, stats.seconds))
    print("store      %s: %d shapes, %s; nothing was added"
          % (args.store, len(store), _size(store.size_bytes)))
    print("quality    mean PSNR %.1f dB, worst frame %.1f dB"
          % (sum(scores) / len(scores), min(scores)))
    if args.predict:
        parts = stats.parts
        print("predicted  %.1f%% of blocks corrected, %.1f%% replaced, the "
              "rest copied; key holds %s of motion vectors, %s of modes, "
              "%s of numbers"
              % (100.0 * parts["corrected"] / parts["blocks"],
                 100.0 * parts["replaced"] / parts["blocks"],
                 _size(parts["vectors"]), _size(parts["modes"]),
                 _size(parts["numbers"])))
    if stats.audio_snr is not None:
        print("sound      signal-to-noise %.1f dB, %s of the key"
              % (stats.audio_snr, _size(stats.audio_bytes)))
    elif not store.has_audio:
        print("sound      none: this store is picture only")
    print("key        %s: %s (raw 24-bit sequence: %s, ratio %.1f:1), "
          "%s per frame"
          % (key_path, _size(stats.stored_bytes), _size(stats.raw_bytes),
             stats.raw_bytes / max(stats.stored_bytes, 1),
             _size(stats.stored_bytes / stats.frames)))
    print("chipcard   key %s on a %s card"
          % ("fits" if stats.stored_bytes <= CHIPCARD_BYTES else "does NOT fit",
             _size(CHIPCARD_BYTES)))


def cmd_blocks_play(args):
    store = blocks.BlockStore(args.store)
    movies = args.movies or len(args.keys)
    if movies == 1:
        blocks.play(args.keys[0], store, start=args.start,
                    title=os.path.basename(args.keys[0]))
    else:
        blocks.play_grid(args.keys, store, movies=movies, start=args.start,
                         scale=args.scale, title="%d films at once" % movies)


def cmd_blocks_decode(args):
    store = blocks.BlockStore(args.store)
    out = args.output or os.path.splitext(args.key)[0] + ".decoded.mp4"
    n = blocks.decode(args.key, store, out, crf=args.crf)
    print("wrote %s (%d frames)" % (out, n))


def cmd_info(args):
    with Store(args.store) as store:
        video, audio = store.counts()
        n = len(store)
        print("store      %s" % args.store)
        print("geometry   %dx%d, %d fps, audio %d Hz mono"
              % (store.width, store.height, store.fps, store.audio_rate))
        print("snippets   %d (%d video, %d audio) of %d addressable (%.3f%%)"
              % (n, video, audio, MAX_SNIPPETS, 100.0 * n / MAX_SNIPPETS))
        print("size       %s of %s (%.2f%%)"
              % (_size(store.size_bytes), _size(store.capacity_bytes),
                 100.0 * store.size_bytes / store.capacity_bytes))
        if video:
            vbytes = sum(store.length(i) for i in range(n) if store.kind(i) == 0)
            print("video      mean %s per snippet" % _size(vbytes / video))
        for path in args.keys:
            key = Key.load(path)
            stored = os.path.getsize(path)
            match = "ok" if key.store_id == store.store_id else "OTHER STORE"
            uniq = len(set(key.ids.ravel().tolist()))
            print("key        %s: %d frames (%.1f s), %s on disk, raw %s, "
                  "%d distinct snippets, store %s"
                  % (path, len(key), len(key) / store.fps, _size(stored),
                     _size(len(key) * BYTES_PER_FRAME), uniq, match))


def cmd_bench(args):
    keys = [Key.load(p) for p in args.keys]
    with Store(args.store) as store:
        r = codec.bench(keys, store, movies=args.movies, seconds=args.seconds)
    print("%d movies at once: %d frames rebuilt in %.2f s"
          % (r["movies"], r["frames"], r["elapsed"]))
    print("needed     %d snippets/s" % r["needed_snippets_per_s"])
    print("achieved   %d snippets/s (%.2fx real time, one thread, no cache)"
          % (r["achieved_snippets_per_s"], r["realtime_factor"]))


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="resdcs",
        description="Re-imagined Sloot Digital Coding System: "
                    "video coding with a shared resource.",
    )
    sub = p.add_subparsers(dest="command")
    sub.required = True

    s = sub.add_parser("init", help="create an empty shared store")
    s.add_argument("store")
    s.add_argument("--width", type=int, default=DEFAULTS["width"])
    s.add_argument("--height", type=int, default=DEFAULTS["height"])
    s.add_argument("--fps", type=int, default=DEFAULTS["fps"])
    s.add_argument("--audio-rate", type=int, default=DEFAULTS["audio_rate"])
    s.add_argument("--capacity", type=int, default=DEFAULTS["capacity_bytes"],
                   help="maximum size of the snippet data in bytes")
    s.set_defaults(func=cmd_init)

    s = sub.add_parser("encode", help="encode a movie into a key")
    s.add_argument("movie")
    s.add_argument("-s", "--store", required=True,
                   help="shared store directory (created if missing)")
    s.add_argument("-o", "--output", help="key file (default: <movie>.key)")
    s.add_argument("--target-bytes", type=int, default=5000,
                   help="size aimed for per colour-component snippet")
    s.add_argument("--quality", type=int,
                   help="fixed JPEG quality instead of --target-bytes")
    s.add_argument("--reuse-slack", type=float, default=1.5,
                   help="dB a reused snippet may be worse than a fresh one")
    s.add_argument("--min-psnr", type=float, metavar="DB",
                   help="also reuse not-so-near duplicates: any stored "
                        "snippet that reproduces the component at DB or "
                        "better (try 28 to 32); smaller store, lower quality")
    s.add_argument("--sig-tol", type=int,
                   help="thumbnail tolerance in grey levels when shortlisting "
                        "stored snippets (default 3, or 16 with --min-psnr)")
    s.add_argument("--candidates", type=int,
                   help="stored snippets checked per component "
                        "(default 2, or 8 with --min-psnr)")
    s.add_argument("--no-near-reuse", action="store_true",
                   help="only reuse exact duplicates")
    s.add_argument("--max-frames", type=int)
    s.add_argument("-j", "--workers", type=int,
                   help="encoder processes (default: all cores)")
    s.add_argument("--raw-key", action="store_true",
                   help="store the key as plain 24-bit numbers")
    s.add_argument("-q", "--quiet", action="store_true")
    s.set_defaults(func=cmd_encode)

    s = sub.add_parser("decode", help="play a key back into a video file")
    s.add_argument("key")
    s.add_argument("-s", "--store", required=True)
    s.add_argument("-o", "--output")
    s.add_argument("--crf", type=int, default=18,
                   help="x264 quality of the output file")
    s.set_defaults(func=cmd_decode)

    s = sub.add_parser("play",
                       help="play a key in a window, straight from the store")
    s.add_argument("keys", nargs="+", metavar="key")
    s.add_argument("-s", "--store", required=True)
    s.add_argument("--start", type=float, default=0.0,
                   help="start this many seconds into the movie")
    s.add_argument("--movies", type=int,
                   help="play this many films at once in a grid (default: "
                        "one per key); with fewer keys, a key is reused "
                        "from evenly spread starting points")
    s.add_argument("--scale", type=int, choices=(1, 2, 4, 8), default=2,
                   help="show grid tiles at 1/SCALE size (default 2)")
    s.set_defaults(func=cmd_play)

    s = sub.add_parser("info", help="describe a store and keys")
    s.add_argument("store")
    s.add_argument("keys", nargs="*")
    s.set_defaults(func=cmd_info)

    s = sub.add_parser("bench",
                       help="rebuild several movies at once and time it")
    s.add_argument("keys", nargs="+")
    s.add_argument("-s", "--store", required=True)
    s.add_argument("--movies", type=int, default=16)
    s.add_argument("--seconds", type=float, default=5.0)
    s.set_defaults(func=cmd_bench)

    s = sub.add_parser(
        "blocks-train",
        help="experimental: learn a store of small blocks from films")
    s.add_argument("films", nargs="+")
    s.add_argument("-o", "--output", required=True, help="block store directory")
    s.add_argument("--block", type=int, default=8, choices=(4, 8, 16),
                   help="block side in pixels")
    s.add_argument("--shapes", type=int, default=blocks.MAX_SHAPES,
                   help="number of block shapes to keep (at most 65536)")
    s.add_argument("--samples", type=int, default=6_000_000,
                   help="sample blocks to learn from")
    s.add_argument("--audio-block", type=int, default=4,
                   help="samples per sound block (0: picture only)")
    s.add_argument("-j", "--workers", type=int)
    s.add_argument("-q", "--quiet", action="store_true")
    s.set_defaults(func=cmd_blocks_train)

    s = sub.add_parser(
        "blocks-audio",
        help="experimental: learn (again) the sound library of a block "
             "store; keys made earlier stay valid")
    s.add_argument("films", nargs="+")
    s.add_argument("-s", "--store", required=True)
    s.add_argument("--audio-block", type=int, default=4,
                   help="samples per sound block")
    s.add_argument("-j", "--workers", type=int)
    s.add_argument("-q", "--quiet", action="store_true")
    s.set_defaults(func=cmd_blocks_audio)

    s = sub.add_parser(
        "blocks-encode",
        help="experimental: encode a movie against a block store")
    s.add_argument("movie")
    s.add_argument("-s", "--store", required=True)
    s.add_argument("-o", "--output", help="key file (default: <movie>.bkey)")
    s.add_argument("--hysteresis", type=float, default=0.1,
                   help="keep a block's previous number when it is at most "
                        "this fraction worse than the best (0 = never)")
    s.add_argument("--predict", action="store_true",
                   help="predict each frame from the one before, with "
                        "motion, and send numbers only for blocks that "
                        "need them")
    s.add_argument("--threshold", type=float, default=32.0,
                   help="with --predict: mean squared error per pixel a "
                        "block's number must take away to be sent "
                        "(higher: smaller key, lower quality)")
    s.add_argument("--max-frames", type=int)
    s.add_argument("-j", "--workers", type=int)
    s.add_argument("-q", "--quiet", action="store_true")
    s.set_defaults(func=cmd_blocks_encode)

    s = sub.add_parser("blocks-play",
                       help="experimental: play block keys in a window")
    s.add_argument("keys", nargs="+", metavar="key")
    s.add_argument("-s", "--store", required=True)
    s.add_argument("--start", type=float, default=0.0,
                   help="start this many seconds into the movie")
    s.add_argument("--movies", type=int,
                   help="play this many films at once in a grid (default: "
                        "one per key)")
    s.add_argument("--scale", type=int, choices=(1, 2, 4, 8), default=2,
                   help="show grid tiles at 1/SCALE size (default 2)")
    s.set_defaults(func=cmd_blocks_play)

    s = sub.add_parser("blocks-decode",
                       help="experimental: rebuild a block key into a video file")
    s.add_argument("key")
    s.add_argument("-s", "--store", required=True)
    s.add_argument("-o", "--output")
    s.add_argument("--crf", type=int, default=18)
    s.set_defaults(func=cmd_blocks_decode)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
