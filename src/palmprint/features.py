"""Feature extractors: MobileNetV3 deep features, a pixel PCA baseline, and the classic CompCode."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .data import load_gray, to_rgb255


class MobileNetV3Features:
    """Global-average-pooled MobileNetV3 features (ImageNet weights, no fine-tuning).

    ``weights=None`` builds a randomly initialised network (used in tests to avoid a download).
    """

    def __init__(self, variant: str = "small", weights: str | None = "imagenet", size: int = 224):
        import keras

        cls = {"small": keras.applications.MobileNetV3Small, "large": keras.applications.MobileNetV3Large}[variant]
        self.size = size
        self.name = f"MobileNetV3-{variant.capitalize()}"
        self.net = cls(input_shape=(size, size, 3), include_top=False, weights=weights, pooling="avg",
                       include_preprocessing=True)

    def __call__(self, gray: np.ndarray, batch: int = 64) -> np.ndarray:
        out = [self.net.predict(to_rgb255(gray[i:i + batch]), verbose=0) for i in range(0, len(gray), batch)]
        return np.concatenate(out).astype(np.float32)


def load_images(paths, size: int = 224, clahe: bool = True) -> np.ndarray:
    return np.stack([load_gray(p, size, clahe) for p in paths])


def pixel_features(gray: np.ndarray, size: int = 32) -> np.ndarray:
    """Downsampled raw pixels (the classic 'eigenpalm' input before PCA)."""
    zoom = size / gray.shape[1]
    return np.stack([ndimage.zoom(g, zoom, order=1) for g in gray]).reshape(len(gray), -1)


def gabor_bank(n_orient: int = 6, size: int = 35, sigma: float = 4.6, freq: float = 0.0916) -> list[np.ndarray]:
    """Real parts of zero-mean Gabor filters at ``n_orient`` orientations (CompCode, Kong & Zhang 2004)."""
    half = size // 2
    y, x = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float64)
    bank = []
    for k in range(n_orient):
        theta = np.pi * k / n_orient
        xr = x * np.cos(theta) + y * np.sin(theta)
        yr = -x * np.sin(theta) + y * np.cos(theta)
        g = np.exp(-(xr ** 2 + yr ** 2) / (2 * sigma ** 2)) * np.cos(2 * np.pi * freq * xr)
        bank.append(g - g.mean())
    return bank


def compcode(gray: np.ndarray, code_size: int = 32, bank=None, batch: int = 512) -> np.ndarray:
    """Competitive code: for each location, the orientation whose Gabor response is most negative
    (palm lines are dark). Returns (N, code_size, code_size) integer maps in [0, n_orient).

    Filtering is done in the frequency domain on reflect-padded batches, which gives the same result as a
    spatial convolution with ``mode="reflect"`` but runs about 25x faster on 35 x 35 kernels.
    """
    bank = bank or gabor_bank()
    if gray.shape[1] != 128:
        gray = np.stack([ndimage.zoom(g, 128 / g.shape[0], order=1) for g in gray])
    k = bank[0].shape[0]
    pad = k // 2
    shape = (128 + 2 * pad + k - 1,) * 2
    kf = np.stack([np.fft.rfft2(f[::-1, ::-1], shape) for f in bank])  # flipped: convolution, not correlation
    step = 128 // code_size
    codes = []
    for i in range(0, len(gray), batch):
        x = np.pad(gray[i:i + batch], ((0, 0), (pad, pad), (pad, pad)), mode="symmetric")
        xf = np.fft.rfft2(x, shape)
        resp = np.fft.irfft2(xf[:, None] * kf[None], shape)
        valid = resp[:, :, 2 * pad:2 * pad + 128, 2 * pad:2 * pad + 128]
        winner = valid.argmin(1)
        codes.append(winner[:, step // 2::step, step // 2::step][:, :code_size, :code_size])
    return np.concatenate(codes).astype(np.int8)


def compcode_distance(a: np.ndarray, b: np.ndarray, n_orient: int = 6, max_shift: int = 2) -> float:
    """Angular distance between two codes, minimised over small translations (0 = identical)."""
    best = np.inf
    h, w = a.shape
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            aa = a[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)]
            bb = b[max(0, -dy):h + min(0, -dy), max(0, -dx):w + min(0, -dx)]
            d = np.abs(aa.astype(int) - bb.astype(int))
            d = np.minimum(d, n_orient - d)
            best = min(best, d.mean() / (n_orient // 2))
    return float(best)
