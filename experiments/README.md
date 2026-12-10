# Experiments for the paper

Scripts behind the experiments of `paper/resdcs.tex`. Run them from the
repository root with the package on the path, for example
`PYTHONPATH=.:experiments python3 experiments/frozen_memory.py ...`.
Results are appended to JSON-lines files in `results/`.

| Script | What it measures |
|---|---|
| `tradeoff_blocks.py` | Key size against quality for block libraries of different sizes and block sizes, shared or learned from the film itself, with prediction |
| `tradeoff_tiles.py` | Store and key when frame components are cut into tiles that are stored and reused like whole components; then a second film into the same store |
| `reference_x264.py` | Standard coders on the same frames, measured the same way: H.264 (x264, medium; the default), H.265 (x265, medium) or AV1 (SVT-AV1, preset 6) with `--codec` |
| `frozen_memory.py` | An unseen film rebuilt from a frozen memory of another film's fragments, at seven fragment sizes; also draws `paper/figures/frozen_memory.png` |
| `lossless_store.py` | The component store with lossless (PNG) snippets: exact reproduction, a second film added and removed again, and two lossless coders for comparison |
| `full_films.py` | Whole films coded with a library learned from other films, from the film itself, or from all films together |
| `test_sequences.py` | Standard test sequences coded with a library learned from films and with a small library of their own, with PSNR, SSIM and VMAF |
| `speed.py` | Encoding and playback rates of the three coders, measured the same way |
| `rate_difference.py` | Bjøntegaard rate differences between coders and against x264, x265 and SVT-AV1, on the excerpt and on whole films, at equal PSNR, SSIM and VMAF |
| `quality.py` | SSIM of two frames and VMAF of two frame streams (used by `full_films.py --ssim --vmaf`, `reference_x264.py` and `frozen_memory.py --ssim`) |
| `tradeoff_summary.py` | Interpolates the results at common qualities and writes the plot data in `paper/figures/` |

The runs in `results/` used the first three minutes of Tears of Steel as the
film, three minutes of Sintel from 2:00 as the second film, and Sintel,
Payload and Cosmos Laundromat to learn the shared libraries. The films are
not in the repository; see the film credits in the main README.
