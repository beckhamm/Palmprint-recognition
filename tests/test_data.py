import numpy as np

from palmprint.data import index_folders, index_tongji, load_gray, synthetic_palm, to_rgb255


def test_index_tongji_layout(synth_root):
    s = index_tongji(synth_root)
    assert len(s) == 6 * 6
    assert {x.session for x in s} == {1, 2}
    # file 00011 belongs to palm 1 (ten images per palm)
    one = [x for x in s if x.path.endswith("00011.bmp")][0]
    assert one.identity == 1 and one.session == 1


def test_index_folders(tmp_path):
    from PIL import Image

    for ident in ("alice", "bob"):
        (tmp_path / ident).mkdir()
        for k in range(4):
            Image.fromarray((synthetic_palm(0, k) * 255).astype(np.uint8)).save(tmp_path / ident / f"{k}.png")
    s = index_folders(tmp_path)
    assert [x.session for x in s if x.identity == 0] == [1, 1, 2, 2]


def test_load_gray_range_and_shape(synth_root):
    x = load_gray(str(next((synth_root / "session1").iterdir())), size=96)
    assert x.shape == (96, 96) and 0 <= x.min() and x.max() <= 1
    rgb = to_rgb255(x[None])
    assert rgb.shape == (1, 96, 96, 3) and rgb.max() <= 255


def test_synthetic_palms_differ_by_identity():
    a0, a1, b0 = synthetic_palm(1, 0), synthetic_palm(1, 1), synthetic_palm(2, 0)
    assert np.abs(a0 - a1).mean() < np.abs(a0 - b0).mean()
