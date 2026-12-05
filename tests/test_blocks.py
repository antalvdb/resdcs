import subprocess

import numpy as np
import pytest

from resdcs import blocks, codec


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("src") / "clip.mp4")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "lavfi", "-i", "testsrc2=size=640x480:rate=24:duration=3",
         "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", path],
        check=True,
    )
    return path


def test_blocks_roundtrip():
    rng = np.random.RandomState(0)
    rgb = rng.randint(0, 256, size=(550, 680, 3)).astype(np.uint8)
    for b in (8, 16):
        X = blocks.frame_to_blocks(rgb, b)
        assert len(X) == blocks.blocks_per_frame(b, 680, 550)
        back = blocks.blocks_to_frame(X.astype(np.uint8), b, 680, 550)
        assert np.array_equal(back, rgb)


def test_key_packing():
    rng = np.random.RandomState(1)
    codes = rng.randint(0, 1 << 24, size=(7, 100)).astype(np.uint32)
    assert np.array_equal(blocks._unpack(blocks._pack(codes), 7, 100), codes)


def test_train_encode_decode(clip, tmp_path):
    store = blocks.train([clip], str(tmp_path / "bstore"), shapes=2048,
                         samples=200_000, workers=2)
    assert 0 < len(store) <= 2048
    assert store.addressable == 256 * len(store)
    key = str(tmp_path / "clip.bkey")
    stats = blocks.encode(clip, store, key, workers=2)
    assert stats.frames == 72
    assert stats.raw_bytes == 72 * store.blocks_per_frame * 3
    assert stats.stored_bytes < stats.raw_bytes

    store = blocks.BlockStore(str(tmp_path / "bstore"))  # as a decoder would
    frames = list(blocks.render_frames(key, store))
    assert len(frames) == 72 == blocks.key_frames(key)
    scores = [codec.psnr(a, b) for a, b in zip(frames, codec.read_frames(clip, store))]
    assert np.allclose(scores, stats.scores)
    assert min(scores) > 22

    other = blocks.train([clip], str(tmp_path / "other"), shapes=256,
                         samples=50_000, workers=2)
    with pytest.raises(ValueError):
        next(blocks.read_key(key, other))
