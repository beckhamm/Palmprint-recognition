import numpy as np

from palmprint.data import synthetic_palm
from palmprint.features import MobileNetV3Features, compcode, compcode_distance, gabor_bank, pixel_features


def test_gabor_bank_zero_mean():
    bank = gabor_bank(6)
    assert len(bank) == 6 and all(abs(g.mean()) < 1e-9 for g in bank)


def test_compcode_matches_same_palm_better():
    imgs = np.stack([synthetic_palm(i, k) for i, k in [(3, 0), (3, 1), (4, 0)]])
    codes = compcode(imgs)
    assert codes.shape == (3, 32, 32) and codes.min() >= 0 and codes.max() < 6
    assert compcode_distance(codes[0], codes[0]) == 0
    assert compcode_distance(codes[0], codes[1]) < compcode_distance(codes[0], codes[2])


def test_pixel_features_shape():
    assert pixel_features(np.zeros((2, 128, 128), np.float32), size=16).shape == (2, 256)


def test_mobilenet_feature_dims_without_download():
    x = np.random.default_rng(0).random((2, 96, 96)).astype(np.float32)
    small = MobileNetV3Features("small", weights=None, size=96)(x)
    assert small.shape == (2, 576) and np.isfinite(small).all()


def test_fft_compcode_matches_spatial_convolution():
    from scipy import ndimage

    imgs = np.stack([synthetic_palm(i, i) for i in range(4)])
    bank = gabor_bank()
    ref = np.stack([np.stack([ndimage.convolve(g, f, mode="reflect") for f in bank]).argmin(0)[2::4, 2::4]
                    for g in imgs])
    assert (compcode(imgs, bank=bank) == ref).all()
