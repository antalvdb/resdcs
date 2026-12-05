# Re-imagined Sloot Digital Coding System (resdcs)

An implementation of the video coder sketched in my 2006 blog post
["The Sloot Digital Coding System is not about compression"](https://jansloot.telcomsoft.nl/Sources-1/More/CaptainCosmos/Not_Compression.htm).

The idea is *compression with a shared resource*. Encoder and decoder both hold a large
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
12 min 14 s, live action, 720p source), 17,620 frames at 680x550 and 24 fps,
each run into an empty store, at three values of `--target-bytes`:

| | 5000 (default) | 10000 | 50000 |
|---|---|---|---|
| Key | 7.32 KB | 4.59 KB | 624 bytes |
| Store | 245 MB | 492 MB | 2.47 GB |
| Mean video snippet | 4.75 KB | 9.75 KB | 47.1 KB |
| Near-duplicate reuse (of 70,480 references) | 8,030 | 5,210 | 505 |
| Quality, mean PSNR (worst frame) | 30.7 dB (20.3) | 35.1 dB (21.6) | 46.8 dB (30.9) |
| Look | soft, blocky | far less blocky | looks great |
| Encode time, 10 cores | not measured (467 s on one core) | 90 s | 111 s |
| 16 movies at once, one thread (1,536 snippets/s needed) | 3,713 | 3,332 | 1,986 |
| Store for a 90-minute film, extrapolated | 1.8 GB | 3.6 GB | 18 GB |

PSNR is computed on the rebuilt RGB frames against the source scaled to the
store's frame size. In every run 786 references were exact reuse (black
frames, silence). The key as plain 24-bit numbers is 211 KB. Measured on an
Apple-silicon laptop; the 16-movie figures were taken while a video was
playing on the same machine.

Against the blog post's assumptions:

- The key fits a 512 KB card easily at every setting; at 5 KB per snippet a
  90-minute film needs a key of about 54 KB.
- The film is in the store. At 5 KB per snippet 4 GB holds about two
  90-minute films; at the quality that looks good, it holds twenty minutes.
- At 5 KB about 12% of references reused a snippet, nearly all within the
  same film (static shots, black frames). At higher quality near-duplicates
  stop being good enough and reuse falls away.
- The key gets *smaller* as quality goes up: with less reuse, snippet numbers
  simply count upwards, which compresses to almost nothing.
- 5 KB is close to the smallest JPEG possible for a 680x550 component, which
  is why the default looks soft and blocky.
- Rebuilding every frame of 16 movies from the memory-mapped store keeps up
  with real time on one thread at all three settings.

## Reusing not-so-near duplicates

By default a stored snippet is reused only when it reproduces a colour
component nearly as well as a fresh snippet would (within `--reuse-slack`,
1.5 dB). `--min-psnr DB` widens this: any stored snippet that reproduces the
component at DB or better is good enough, and the search for such snippets
looks further afield (thumbnails within 16 grey levels on average, the best
8 checked, the best of those used).

Three minutes of Tears of Steel (4,321 frames), empty store:

| Settings | Components reused | Store | Mean PSNR | Worst frame |
|---|---|---|---|---|
| 5 KB, default | 14% | 60.9 MB | 30.1 dB | 24.5 dB |
| 5 KB, `--min-psnr 25` | 58% | 34.1 MB | 27.5 dB | 23.6 dB |
| 5 KB, `--min-psnr 22` | 81% | 20.3 MB | 24.5 dB | 22.1 dB |
| 10 KB, default | 9% | 124.4 MB | 34.5 dB | 27.5 dB |
| 10 KB, `--min-psnr 32` | 18% | 112.5 MB | 34.1 dB | 27.6 dB |
| 10 KB, `--min-psnr 30` | 28% | 99.4 MB | 33.3 dB | 27.6 dB |
| 10 KB, `--min-psnr 28` | 42% | 81.9 MB | 31.9 dB | 27.6 dB |
| 20 KB, `--min-psnr 30` | 33% | 181.4 MB | 36.3 dB | 30.0 dB |

Wider reuse shrinks the store and pays for it in picture quality, roughly in
proportion: it is a second quality dial next to `--target-bytes`, not a free
saving. Its one advantage is that it works below JPEG's floor, where
`--target-bytes` cannot go. All reuse here is within one film; for reuse across films see the next
section. The three components of a frame are reused independently, so a reused frame can
mix components from different moments; PSNR counts that error but not how it
looks.

## Reuse across films

Three films encoded one after another into one store at the default 5 KB:
Tears of Steel, then [Sintel](https://durian.blender.org/) (Blender
Foundation, CC-BY, animation, 14 min 48 s), then
[Payload](https://commons.wikimedia.org/wiki/File:Payload.webm) (Stuart
Willis, CC BY-SA 3.0, live action, 17 min 56 s).

| | Frames | New video snippets, film alone | New video snippets, added to the shared store | Video snippets taken from earlier films |
|---|---|---|---|---|
| Tears of Steel | 17,620 | 44,093 | 44,093 | (first) |
| Sintel | 21,312 | 51,827 | 51,827 | 0 |
| Payload | 25,823 | 53,152 | 53,152 | 0 |

With default settings no film reused a single video snippet from another;
the only thing shared was the one silence snippet. The store grows by the
full size of each film (245 + 291 + 310 MB = 846 MB for 45 minutes).

Stretching the criterion with `--min-psnr 25` does produce sharing: 5.6% of
Sintel's video references then point at Tears of Steel snippets. But 93% of
those are near-black frames, and the store ends up 0.1 MB smaller than
when Sintel is encoded alone with the same setting (145.1 against 145.2 MB):
snippets from the other film merely replace reuse that Sintel already found
within itself.

How far would the criterion have to stretch? For one frame per second of
each film, the best available Tears of Steel snippet (best of the 16 with
the most similar thumbnails) reproduces a colour component this well:

| A Tears of Steel snippet is at least this good | Sintel, non-black components | Payload, non-black components |
|---|---|---|
| 30 dB | 0.1% | 1.7% |
| 25 dB | 2.2% | 14.6% |
| 22 dB | 9.0% | 29.3% |
| 20 dB | 20.9% | 41.6% |
| 18 dB | 36.4% | 65.4% |
| 16 dB | 66.7% | 89.8% |
| 14 dB | 90.7% | 99.7% |

The typical best match is 17 dB for Sintel and 19 dB for Payload. At that
level the stand-in shares only the rough distribution of light and dark with
the frame it replaces; it is a different picture. Substantial sharing
between films therefore starts only where the result is no longer the film.

Does a larger store help? For Payload's non-black components, the best match
from random subsets of the Tears of Steel + Sintel store:

| Video snippets in the store | Median best match | At least 25 dB |
|---|---|---|
| 5,995 | 20.1 dB | 18.5% |
| 11,990 | 20.1 dB | 19.1% |
| 23,980 | 20.0 dB | 19.0% |
| 47,960 | 20.0 dB | 19.2% |
| 95,920 | 20.0 dB | 19.1% |

Sixteen times as many snippets give no better match. A whole colour
component of a frame has far too many independent details for another
film's frame to match it by chance, and adding films at any realistic scale
does not change that. Sharing across films needs snippets that are much
smaller than a frame (blocks, patches, learned tokens), which is where
working codecs and the neural approaches listed below put their shared
resource.

These matches are shortlisted by 16x16 thumbnail, not searched exhaustively,
and the sample is three films.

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

Several films at once, as in the Sloot demonstrations:

    resdcs play movie.key -s store --movies 16      # one key, 16 staggered starts
    resdcs play a.key b.key c.key d.key -s store    # one tile per key

Every tile is rebuilt from its own four snippets per frame, with no caching;
tiles are shown at half size (`--scale 1`, 2, 4 or 8) and the sound is that
of the first tile. A 16-tile grid of Tears of Steel can be rebuilt at about
90 grid frames per second from the 50 KB store and over 200 from the 5 KB
store; 24 are needed.

Useful encoder options: `--target-bytes`, `--quality` (fixed JPEG quality),
`--no-near-reuse`, `--reuse-slack`, `--min-psnr`, `--max-frames`, `-j/--workers`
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
