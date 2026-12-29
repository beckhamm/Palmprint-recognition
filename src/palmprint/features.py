"""Feature extractors: MobileNetV3 deep features, a pixel PCA baseline, and the classic CompCode."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .data import load_gray, to_rgb255

MID_LAYER = {"small": "expanded_conv_7_add", "large": "expanded_conv_11_add"}  # stride 16: 14 x 14 maps


class MobileNetV3Features:
    """MobileNetV3 features (ImageNet weights, no fine-tuning), two views from one forward pass.

    * ``gap``: the final 7 x 7 map, global-average-pooled (576-d Small, 960-d Large). Standard, but it throws away
      *where* things are.
    * ``grid``: a mid-level 14 x 14 map (stride 16) average-pooled to a 7 x 7 grid and flattened, with signed square
      root and L2 normalisation. It keeps the layout of the palm lines, which is what identifies a palm.

    ``weights=None`` builds a randomly initialised network (used in tests to avoid a download).
    """

    def __init__(self, variant: str = "small", weights: str | None = "imagenet", size: int = 224):
        import keras

        cls = {"small": keras.applications.MobileNetV3Small, "large": keras.applications.MobileNetV3Large}[variant]
        self.size = size
        self.name = f"MobileNetV3-{variant.capitalize()}"
        base = cls(input_shape=(size, size, 3), include_top=False, weights=weights, pooling=None,
                   include_preprocessing=True)
        mid = base.get_layer(MID_LAYER[variant]).output
        gap = keras.layers.GlobalAveragePooling2D()(base.output)
        grid = keras.layers.AveragePooling2D(pool_size=2)(mid)
        grid = keras.layers.Flatten()(grid)
        self.net = keras.Model(base.input, [gap, grid])

    def extract(self, gray: np.ndarray, batch: int = 64) -> dict[str, np.ndarray]:
        gaps, grids = [], []
        for i in range(0, len(gray), batch):
            g, m = self.net.predict(to_rgb255(gray[i:i + batch]), verbose=0)
            gaps.append(g)
            grids.append(m)
        grid = np.concatenate(grids).astype(np.float32)
        grid = np.sign(grid) * np.sqrt(np.abs(grid))
        grid /= np.linalg.norm(grid, axis=1, keepdims=True) + 1e-8
        return {"gap": np.concatenate(gaps).astype(np.float32), "grid": grid}

    def __call__(self, gray: np.ndarray, batch: int = 64) -> np.ndarray:
        return self.extract(gray, batch)["gap"]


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
