import os
import subprocess

import numpy as np
import pytest

from resdcs import codec
from resdcs.key import Key
from resdcs.store import Store


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("src") / "clip.mp4")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "lavfi", "-i", "testsrc2=size=640x480:rate=24:duration=2",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
         "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p",
         "-c:a", "aac", path],
        check=True,
    )
    return path


def test_key_roundtrip():
    rng = np.random.RandomState(1)
    ids = rng.randint(0, 1 << 24, size=(500, 4))
    key = Key(ids, b"0123456789abcdef")
    for compress in (False, True):
        back = Key.from_bytes(key.to_bytes(compress))
        assert np.array_equal(back.ids, key.ids)
        assert back.store_id == key.store_id
    assert len(key.to_bytes(False)) == 28 + 500 * 12


def test_encode_decode(clip, tmp_path):
    store_dir = str(tmp_path / "store")
    with Store.open_or_create(store_dir) as store:
        key, stats = codec.encode(clip, store)
        assert stats.frames == 48
        n_after_first = len(store)
        # the same movie again needs nothing new and yields the same key
        key2, stats2 = codec.encode(clip, store)
        assert len(store) == n_after_first
        assert sum(stats2.new) == 0
        assert np.array_equal(key.ids, key2.ids)
    key_path = str(tmp_path / "clip.key")
    key.save(key_path)

    with Store(store_dir) as store:  # read-only, memory mapped
        key = Key.load(key_path)
        source = codec.read_frames(clip, store)
        scores = []
        for (rgb, audio), original in zip(codec.render_frames(key, store), source):
            assert rgb.shape == (store.height, store.width, 3)
            assert len(audio) == store.samples_per_frame * 2
            scores.append(codec.psnr(rgb, original))
        assert len(scores) == 48
        assert min(scores) > 24

        out = str(tmp_path / "out.mp4")
        codec.decode(key, store, out)
        assert os.path.getsize(out) > 0


def test_key_needs_its_store(clip, tmp_path):
    with Store.open_or_create(str(tmp_path / "a")) as a:
        key, _ = codec.encode(clip, a, max_frames=3)
    with Store.open_or_create(str(tmp_path / "b")) as b:
        with pytest.raises(ValueError):
            list(codec.render_frames(key, b))


def test_workers_do_not_change_the_result(clip, tmp_path):
    keys = []
    for workers in (1, 3):
        with Store.open_or_create(str(tmp_path / ("w%d" % workers))) as store:
            key, _ = codec.encode(clip, store, workers=workers)
            keys.append(key.ids)
            sizes = [store.length(i) for i in range(len(store))]
        keys.append(sizes)
    assert np.array_equal(keys[0], keys[2])
    assert keys[1] == keys[3]


def test_play_streams_every_frame(clip, tmp_path):
    with Store.open_or_create(str(tmp_path / "store")) as store:
        key, _ = codec.encode(clip, store)
    counted = str(tmp_path / "count.txt")
    # stand-in for ffplay: read the stream and count what arrives
    player = ["ffprobe", "-v", "error", "-count_packets",
              "-show_entries", "stream=codec_type,nb_read_packets",
              "-of", "csv=p=0", "-o", counted, "-i", "-"]
    with Store(str(tmp_path / "store")) as store:
        assert codec.play(key, store, player=player) == 48
        assert codec.play(key, store, start=1.0, player=player) == 24
    lines = dict(l.split(",") for l in open(counted).read().split())
    assert lines["video"] == "24"
    assert int(lines["audio"]) > 0


def test_grid_plays_many_films_at_once(clip, tmp_path):
    with Store.open_or_create(str(tmp_path / "store")) as store:
        key, _ = codec.encode(clip, store)
    counted = str(tmp_path / "count.txt")
    player = ["ffprobe", "-v", "error", "-count_packets",
              "-show_entries", "stream=codec_type,width,height,nb_read_packets",
              "-of", "csv=p=0", "-o", counted, "-i", "-"]
    with Store(str(tmp_path / "store")) as store:
        assert codec.grid_layout(16) == (4, 4)
        assert codec.grid_layout(5) == (3, 2)
        assert codec.play_grid([key], store, movies=16, player=player) == 48
    video = [l for l in open(counted).read().split() if l.startswith("video")][0]
    assert video.split(",") == ["video", "1360", "1100", "48"]


def test_min_psnr_reuses_more(clip, tmp_path):
    sizes = []
    for name, kw in (("strict", {}), ("wide", {"min_psnr": 20.0})):
        with Store.open_or_create(str(tmp_path / name)) as store:
            key, stats = codec.encode(clip, store, **kw)
            scores = [codec.psnr(rgb, original) for (rgb, _), original
                      in zip(codec.render_frames(key, store),
                             codec.read_frames(clip, store))]
            sizes.append((stats.near, len(store), min(scores)))
    (near_s, n_s, _), (near_w, n_w, worst_w) = sizes
    assert near_w > near_s
    assert n_w < n_s
    assert worst_w >= 19.0
