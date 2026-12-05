# Re-imagined Sloot Digital Coding System (resdcs)

An implementation of the video coder sketched in the 2006 blog post
["Not compression"](https://jansloot.telcomsoft.nl/Sources-1/More/CaptainCosmos/Not_Compression.htm):
*compression with a shared resource*. Encoder and decoder both hold a large
store of snippets; a movie is reduced to a **key**, a list of numbers that
point into that store.

This is not a reconstruction of what Jan Sloot built, which is unknown. It is
the design imagined in the blog post, made to run.

## How it works

| Blog post | Here |
|---|---|
| Shared resource, 4 GB flash | A store directory, capped at 4 GB (`--capacity`) |
| Snippet = one colour component (R, G or B) of one frame, or audio | Grayscale JPEG of one 680x550 component; or 1/24 s of 16-bit mono PCM at 24 kHz (2000 bytes) |
| ~5 KB per snippet, static (JPEG-style) compression, no inter-frame coding | Highest JPEG quality that fits `--target-bytes` (default 5000) |
| Each snippet has a unique 24-bit number | Snippet numbers 0 .. 16,777,215 |
| Frame = 4 snippets (R, G, B, audio), 24 fps | Key = 4 x 24 bits per frame = 12 bytes per frame |
| Index sequence losslessly compressed (hoped for 3:1) | Per-stream delta coding + LZMA |
| Near-duplicate snippets (black frames, silence) stored once | Exact duplicates always reused; near-duplicates reused when a stored snippet reproduces the component almost as well as a fresh one; quiet audio becomes one silence snippet |
| 16 movies at once = 1536 snippet retrievals per second, memory mapping | Decoder memory-maps the store; `resdcs bench` measures the rate |

Encoding a movie adds whatever snippets it needs to the store and writes the
key. Decoding needs the key and the same store (keys carry the store's id and
are refused by any other store).

## Where the information lives

The key is tiny because the movie is in the store. A key can only play back
material whose snippets were put into the store beforehand, by encoding that
same material. Snippets from one movie are almost never reusable for another,
so the store grows by roughly 15 KB + 2 KB per new frame: a 90-minute film
needs about 2 GB of store, and a 4 GB store holds about two films, not
sixteen. The blog post ran into the same arithmetic (16 films leave ~480
bytes per snippet).

Newly added snippets get consecutive numbers, so the key of a fresh movie is
close to "start at snippet N and count", and it compresses far better than
3:1. That is a property of the numbering, not a saving: the bytes are in the
store.

## Results on a real film

[Tears of Steel](https://mango.blender.org/) (Blender Foundation, CC-BY;
12 min 14 s, live action, 720p source), default settings, empty store:

| | |
|---|---|
| Frames | 17,620 at 680x550, 24 fps |
| Key | 7.32 KB (211 KB as plain 24-bit numbers, 28.9:1) |
| Store | 245 MB, 61,664 snippets, mean 4.75 KB per video snippet |
| Reuse | 8,030 near-duplicate and 786 exact, out of 70,480 references |
| Quality | 28.7 dB average PSNR against the source, worst frame 21 dB |
| Encode time | 467 s on one core (about 38 frames per second); about 6 times faster on 10 cores |
| 16 movies at once | 3,807 snippets/s on one thread; 1,536 needed |

Measured on an Apple-silicon laptop. Against the blog post's assumptions:

- The key fits a 512 KB card easily; at this rate a 90-minute film needs
  about 54 KB.
- The store grows by about 1.8 GB per 90 minutes, so 4 GB holds about two
  films.
- About 12% of references reused a snippet, nearly all within the same film
  (static shots, black frames).
- 5 KB is close to the smallest JPEG possible for a 680x550 component, so the
  picture is soft and blocky. On a 30-second excerpt, `--target-bytes 10000`
  gave 36.8 dB against 31.8 dB at 5000.
- Rebuilding every frame of 16 movies from the memory-mapped store runs at
  about 2.5 times real time on one thread.

## Install and use

Needs Python >= 3.9, `ffmpeg` (and `ffplay`, for `resdcs play`) on the PATH,
numpy and opencv.

    pip install -e .

    resdcs encode movie.mp4 -s store -o movie.key    # store is created if missing
    resdcs play movie.key -s store                   # play straight from the store
    resdcs decode movie.key -s store -o movie.out.mp4
    resdcs info store movie.key
    resdcs bench movie.key -s store --movies 16

`play` rebuilds frames and audio on the fly and shows them in an ffplay
window (space pauses, q quits); no video file is written. `--start SECONDS`
begins partway in.

Useful encoder options: `--target-bytes`, `--quality` (fixed JPEG quality),
`--no-near-reuse`, `--sig-tol`, `--reuse-slack`, `--max-frames`, `-j/--workers`
(encoder processes, default all cores; the result does not depend on it), `--raw-key`
(plain 24-bit numbers, 12 bytes per frame). `resdcs init` creates a store with
another frame size, frame rate, audio rate or capacity.

## Store layout

    meta.json      geometry, fps, audio rate, capacity, store id
    snippets.bin   snippet payloads, concatenated
    index.bin      per snippet: offset, length, kind
    hashes.bin     encoder only: digests for exact reuse
    sigs.bin       encoder only: 16x16 thumbnails for near-duplicate reuse

A playback device needs only the first three.

## Related work

Other public attempts (as of December 2026; none is a mature codec):

- [ErikSeinen/sdcs-reconstructie](https://github.com/ErikSeinen/sdcs-reconstructie)
  (Python, MIT): reconstructs patent NL1009908C2 with a shared database of
  image *blocks*. Its README reports that 99.7% of blocks in a commercial
  film were unique, so exact deduplication did not pay off.
- [fliphess/sloot-compression-experiments](https://github.com/fliphess/sloot-compression-experiments)
  (Python/C, MIT): shared tables and small neural nets, text only.
- [rink3y/Sloot-Digital](https://github.com/rink3y/Sloot-Digital) and a few
  others: undocumented or unverifiable.

The Windows programs mentioned on jansloot.telcomsoft.nl (DNA Algoritme, RDM,
Endless Compression, DGS) have no downloads or source, and those that claim
recursive lossless compression of arbitrary data cannot work, by the counting
argument.

Working techniques built on the same idea of a resource shared by both ends:

- Preset dictionaries in zlib and [zstd](https://facebook.github.io/zstd/),
  and Compression Dictionary Transport for HTTP (RFC 9842; earlier SDCH and
  VCDIFF, RFC 3284): shared dictionary plus references, lossless.
- Vector-quantisation codecs such as
  [Cinepak](https://en.wikipedia.org/wiki/Cinepak): codebook indices per
  block, with the codebook sent in the stream. resdcs is vector quantisation
  of whole colour components with one global codebook.
- Content-addressed storage (casync, restic, borg, IPFS): data as a list of
  chunk identifiers.
- Token-based neural codecs ([VQ-VAE](https://arxiv.org/abs/1711.00937),
  [MAGVIT-v2](https://arxiv.org/abs/2310.05737)): the shared model and
  codebook are the resource and the stream is token indices. The closest
  modern relative, with thousands of small tokens per frame instead of four
  large ones.
- Library pictures / long-term references in video coding (AVS3).

Analyses of SDCS as shared-resource coding:
[Pieter Spronck, "The Stick of Jan Sloot"](http://www.spronck.net/sloot.html);
[Adam Gordon Bell, CoRecursive](https://corecursive.com/sloot-digital-coding-system/);
[Wikipedia](https://en.wikipedia.org/wiki/Sloot_Digital_Coding_System).

## Tests

    python -m pytest tests

## Licence

MIT.
