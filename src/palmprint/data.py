"""Dataset indexing, image loading/preprocessing, and a synthetic palmprint generator for tests.

Supported layouts
-----------------
* **Tongji contactless palmprint (ROI release):** ``<root>/session1/00001.<ext>`` ... and ``<root>/session2/...``.
  Images 1-10 are palm 0, 11-20 palm 1, and so on (600 palms x 10 images per session).
* **Generic:** ``<root>/<identity>/<image>``; images are split per identity into gallery / probe by order.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from skimage import exposure

IMAGE_EXT = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}


@dataclass
class Sample:
    path: str
    identity: int
    session: int  # 1 = gallery / training, 2 = probe / test


def index_tongji(root: str | Path) -> list[Sample]:
    root = Path(root)
    out = []
    for session in (1, 2):
        folder = root / f"session{session}"
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT)
        for p in files:
            out.append(Sample(str(p), (int(p.stem[:5]) - 1) // 10, session))
    if not out:
        raise FileNotFoundError(f"no session1/session2 images under {root}")
    return out


def index_folders(root: str | Path, gallery_fraction: float = 0.5) -> list[Sample]:
    out = []
    for ident, d in enumerate(sorted(p for p in Path(root).iterdir() if p.is_dir())):
        files = sorted(p for p in d.iterdir() if p.suffix.lower() in IMAGE_EXT)
        cut = max(1, int(round(len(files) * gallery_fraction)))
        out += [Sample(str(p), ident, 1 if i < cut else 2) for i, p in enumerate(files)]
    return out


def load_gray(path: str, size: int = 224, clahe: bool = True) -> np.ndarray:
    """Grayscale, resized, optionally contrast-equalised (CLAHE) image in [0, 1], shape (size, size)."""
    img = Image.open(path).convert("L").resize((size, size), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0
    if clahe:
        x = exposure.equalize_adapthist(x, clip_limit=0.01).astype(np.float32)
    return x


def to_rgb255(gray: np.ndarray) -> np.ndarray:
    """(N, H, W) in [0, 1] -> (N, H, W, 3) in [0, 255], the input range Keras MobileNetV3 expects."""
    return np.repeat(gray[..., None] * 255.0, 3, axis=-1)


# --------------------------------------------------------------------------- synthetic data (tests / demo only)

def _curve(rng, size):
    p0, p1, p2 = (rng.uniform(0.1, 0.9, 2) * size for _ in range(3))
    t = np.linspace(0, 1, 200)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


def synthetic_palm(identity: int, sample: int, size: int = 128) -> np.ndarray:
    """A palm-like texture: identity-specific principal lines and wrinkles, sample-specific noise and shift.

    It is NOT a model of real palms; it only gives tests something with the right shape and some structure.
    """
    rng_id = np.random.default_rng(10_000 + identity)
    rng_s = np.random.default_rng(10_000_000 + identity * 1000 + sample)
    img = np.full((size, size), 0.6, np.float32) + rng_id.normal(0, 0.02, (size, size)).astype(np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    shift = rng_s.normal(0, 1.5, 2)
    for k in range(3 + 12):
        pts = _curve(rng_id, size) + shift
        width, depth = (2.2, 0.35) if k < 3 else (0.9, 0.12)
        for x, y in pts[::4]:
            img -= depth * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * width ** 2)).astype(np.float32) / 6
    img += rng_s.normal(0, 0.03, img.shape).astype(np.float32)
    img *= rng_s.uniform(0.85, 1.15)
    return np.clip(img, 0, 1)


def write_synthetic_dataset(root: str | Path, identities: int = 8, per_session: int = 4) -> Path:
    """Write a tiny Tongji-style dataset (session1/session2) of synthetic palms."""
    root = Path(root)
    n = 0
    for ident in range(identities):
        for k in range(10):
            n = ident * 10 + k + 1
            if k >= 2 * per_session:
                continue
            session = 1 if k < per_session else 2
            d = root / f"session{session}"
            d.mkdir(parents=True, exist_ok=True)
            Image.fromarray((synthetic_palm(ident, k) * 255).astype(np.uint8)).save(d / f"{n:05d}.bmp")
    return root
