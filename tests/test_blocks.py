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


@pytest.fixture(scope="module")
def sound_clip(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("src") / "sound.mp4")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "lavfi", "-i", "testsrc2=size=640x480:rate=24:duration=5",
         "-f", "lavfi", "-i",
         "sine=frequency=330:duration=5,volume=4,tremolo=f=3:d=0.8",
         "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "128k", "-shortest", path],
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


def test_picture_only_store(clip, tmp_path):
    store = blocks.train([clip], str(tmp_path / "bstore"), shapes=256,
                         samples=50_000, workers=2)
    assert not store.has_audio
    key = str(tmp_path / "clip.bkey")
    stats = blocks.encode(clip, store, key, max_frames=10, workers=1)
    assert stats.audio_snr is None and stats.audio_bytes == 0
    reader = blocks.KeyReader(key, store)
    assert not reader.has_audio
    assert list(reader.audio()) == [bytes(2000)] * 10


def test_sound_and_seeking(sound_clip, tmp_path):
    path = str(tmp_path / "bstore")
    silent = blocks.train([sound_clip], path, shapes=1024, samples=100_000,
                          workers=2, audio_block=0)
    assert not silent.has_audio
    old_key = str(tmp_path / "old.bkey")
    blocks.encode(sound_clip, silent, old_key, workers=2)

    # adding sound afterwards keeps earlier keys valid
    store = blocks.train_audio([sound_clip], path, shapes=2048, workers=2)
    assert store.has_audio and store.audio_block == 4
    assert store.store_id == silent.store_id
    assert len(list(blocks.render_frames(old_key, store))) == 120

    key = str(tmp_path / "sound.bkey")
    stats = blocks.encode(sound_clip, store, key, workers=2)
    assert stats.frames == 120
    assert stats.audio_snr > 25
    assert stats.raw_bytes == 120 * (store.blocks_per_frame + 250) * 3

    reader = blocks.KeyReader(key, store)
    assert len(reader) == 120 and len(reader.chunks) == 3
    sound = list(reader.audio())
    assert len(sound) == 120 and all(len(c) == 2000 for c in sound)
    pcm = codec.read_audio(sound_clip, store)[:120 * 1000].astype(np.float64)
    got = np.frombuffer(b"".join(sound), dtype="<i2")[:len(pcm)]
    snr = 10 * np.log10((pcm ** 2).sum() / ((pcm - got) ** 2).sum())
    assert abs(snr - stats.audio_snr) < 1.0

    # reading from the middle, and round and round
    rows = list(reader.video())
    assert len(rows) == 120
    for start in (0, 47, 48, 100):
        part = list(reader.video(start))
        assert len(part) == 120 - start
        assert np.array_equal(part[0], rows[start])
        assert list(reader.audio(start)) == sound[start:]
    wrapped = reader.video(100, wrap=True)
    for want in rows[100:] + rows[:30]:
        assert np.array_equal(next(wrapped), want)
    wrapped.close()


def test_small_frames_and_grid(sound_clip, tmp_path):
    store = blocks.train([sound_clip], str(tmp_path / "bstore"), shapes=1024,
                         samples=100_000, workers=2)
    key = str(tmp_path / "sound.bkey")
    blocks.encode(sound_clip, store, key, max_frames=30, workers=1)
    row = next(blocks.KeyReader(key, store).video(12))
    full = store.decode_frame(row)
    for scale, shape in ((2, (275, 340, 3)), (4, (138, 170, 3)),
                         (8, (69, 85, 3))):
        small = store.decode_frame(row, scale)
        assert small.shape == shape
        # the small frame is the full frame averaged down
        h, w = shape[0] * scale, shape[1] * scale
        pad = np.pad(full, ((0, h - 550), (0, w - 680), (0, 0)), mode="edge")
        mean = pad.reshape(shape[0], scale, shape[1], scale, 3).mean(axis=(1, 3))
        inner = (slice(0, 550 // scale), slice(0, 680 // scale))
        assert np.abs(small[inner].astype(float) - mean[inner]).mean() < 1.5

    out = str(tmp_path / "grid.nut")
    player = ["ffmpeg", "-v", "error", "-y", "-i", "-", "-c", "copy", out]
    sent = blocks.play_grid([key], store, movies=4, scale=2, player=player)
    assert sent == 30
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,width,height", "-of", "csv=p=0", out],
        stdout=subprocess.PIPE, check=True).stdout.decode()
    assert "video,680,550" in probe and "audio" in probe

    sent = blocks.play(key, store, start=0.5, player=player)
    assert sent == 18

    mp4 = str(tmp_path / "out.mp4")
    assert blocks.decode(key, store, mp4) == 30
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type",
         "-of", "csv=p=0", mp4], stdout=subprocess.PIPE, check=True)
    assert sorted(probe.stdout.decode().split()) == ["audio", "video"]


def test_predicted_key(sound_clip, tmp_path):
    store = blocks.train([sound_clip], str(tmp_path / "bstore"), shapes=2048,
                         samples=200_000, workers=2)
    plain = str(tmp_path / "plain.bkey")
    key = str(tmp_path / "predicted.bkey")
    base = blocks.encode(sound_clip, store, plain, workers=2)
    stats = blocks.encode(sound_clip, store, key, workers=2, predict=True,
                          threshold=4.0)
    assert stats.frames == 120
    assert stats.stored_bytes < base.stored_bytes
    assert np.mean(stats.scores) > np.mean(base.scores) - 1.0
    parts = stats.parts
    assert parts["blocks"] == 120 * 3 * 70 * 86
    assert 0 < parts["corrected"] + parts["replaced"] < parts["blocks"]

    reader = blocks.KeyReader(key, store)
    assert reader.predicted and len(reader) == 120 and reader.has_audio
    with pytest.raises(ValueError):
        next(reader.video())
    frames = list(reader.pictures())
    assert len(frames) == 120 and frames[0].shape == (550, 680, 3)
    # the decoder rebuilds exactly what the encoder measured
    scores = [codec.psnr(a, b)
              for a, b in zip(frames, codec.read_frames(sound_clip, store))]
    assert np.allclose(scores, stats.scores)
    # starting inside a chunk, wrapping, and small tiles
    part = reader.pictures(70, wrap=True)
    for want in frames[70:] + frames[:5]:
        assert np.array_equal(next(part), want)
    part.close()
    assert next(reader.pictures(70, scale=2)).shape == (275, 340, 3)
    assert list(reader.audio(70)) == list(blocks.KeyReader(plain, store).audio(70))

    out = str(tmp_path / "grid.nut")
    player = ["ffmpeg", "-v", "error", "-y", "-i", "-", "-c", "copy", out]
    assert blocks.play_grid([key, plain], store, movies=4, player=player) == 120


def test_motion_search():
    from resdcs import motion
    shim = type("S", (), dict(block=8, width=680, height=550, _S=None))()
    coder = motion.Coder(shim)
    rng = np.random.RandomState(3)
    big = rng.randint(0, 256, size=(coder.H + 32, coder.W + 32)).astype(np.float32)
    big = np.asarray(__import__("cv2").GaussianBlur(big, (0, 0), 3)).astype(np.int32) * 3
    ref = big[16:16 + coder.H, 16:16 + coder.W]
    for dy, dx in ((0, 0), (3, -5), (-8, 8), (1, 0)):
        cur = big[16 + dy:16 + dy + coder.H, 16 + dx:16 + dx + coder.W]
        mv = coder.estimate(cur, ref)
        inner = mv[1:-1, 1:-1].reshape(-1, 2)
        assert (inner == (dy, dx)).all(axis=1).mean() > 0.9
        moved = coder.compensate(coder._border(ref), mv.astype(np.int32))
        assert np.array_equal(moved[32:-32, 32:-32], cur[32:-32, 32:-32]) or \
            np.abs(moved[32:-32, 32:-32] - cur[32:-32, 32:-32]).mean() < 1
