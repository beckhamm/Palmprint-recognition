"""Full benchmark: cross-session identification and verification on the Tongji contactless palmprint ROIs.

Protocol: session 1 (10 images per palm) is the gallery / training set, session 2 (collected on a different
day) is the probe set; 600 palms, 6,000 + 6,000 images. Results go to reports/metrics.json and reports/figures.

Run: ``PYTHONPATH=src python -m palmprint.run --data data/tongji/ROI``
     ``PYTHONPATH=src python -m palmprint.run --synthetic`` (tiny generated data, for a smoke test)
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from .data import index_folders, index_tongji, load_gray, write_synthetic_dataset
from .evaluate import cosine_scores, summarize, svm_pipeline, svm_scores
from .features import MobileNetV3Features, compcode, load_images, pixel_features

ROOT = Path(__file__).resolve().parents[2]


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def compcode_scores(g_codes, g_ids, p_codes, classes, n_orient=6, max_shift=1, chunk=500):
    """Class scores = -min angular distance to any gallery image of the class, over small shifts.

    Vectorised with one-hot codes: the angular distance between two codes is a bilinear form, so all
    probe x gallery distances for one shift are a single matrix product.
    """
    D = np.array([[min(abs(i - j), n_orient - abs(i - j)) for j in range(n_orient)] for i in range(n_orient)],
                 np.float32) / (n_orient // 2)
    eye = np.eye(n_orient, dtype=np.float32)
    h, w = g_codes.shape[1:]
    best = np.full((len(p_codes), len(g_codes)), np.inf, np.float32)
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            g = g_codes[:, max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)]
            p = p_codes[:, max(0, -dy):h + min(0, -dy), max(0, -dx):w + min(0, -dx)]
            cells = g.shape[1] * g.shape[2]
            G = eye[g.reshape(len(g), -1)].reshape(len(g), -1)                     # (Ng, cells*6)
            for i in range(0, len(p), chunk):
                P = (eye[p[i:i + chunk].reshape(-1, cells)] @ D).reshape(-1, cells * n_orient)
                best[i:i + chunk] = np.minimum(best[i:i + chunk], (P @ G.T) / cells)
    return np.stack([-best[:, g_ids == c].min(1) for c in classes], axis=1)


def run(samples, out: Path, variants=("small", "large"), weights="imagenet", few_shot=(1, 2, 3, 5, 10),
        include_compcode=True, svm_c=1.0):
    t_start = time.time()
    gal = [s for s in samples if s.session == 1]
    prb = [s for s in samples if s.session == 2]
    g_ids = np.array([s.identity for s in gal])
    p_ids = np.array([s.identity for s in prb])
    classes = np.unique(g_ids)
    true_idx = np.searchsorted(classes, p_ids)
    log(f"gallery {len(gal)} images / probe {len(prb)} images / {len(classes)} palms")

    g_img = load_images([s.path for s in gal])
    p_img = load_images([s.path for s in prb])
    results, timings = {}, {}

    if include_compcode:
        t = time.time()
        small_g = np.stack([load_gray(s.path, 128, clahe=False) for s in gal])
        small_p = np.stack([load_gray(s.path, 128, clahe=False) for s in prb])
        sc = compcode_scores(compcode(small_g), g_ids, compcode(small_p), classes)
        results["CompCode (Gabor, 2004 baseline)"] = summarize(sc, true_idx)
        timings["CompCode"] = round(time.time() - t, 1)
        log(f"CompCode rank-1 {results['CompCode (Gabor, 2004 baseline)']['rank1']:.4f}")

    t = time.time()
    n_comp = int(min(200, len(gal) - 1, 32 * 32))
    clf = svm_pipeline("linear", pca=n_comp, C=svm_c).fit(pixel_features(g_img), g_ids)
    results["Pixels + PCA + linear SVM"] = summarize(svm_scores(clf, pixel_features(p_img)), true_idx)
    timings["Pixels"] = round(time.time() - t, 1)
    log(f"Pixels rank-1 {results['Pixels + PCA + linear SVM']['rank1']:.4f}")

    feats = {}
    for v in variants:
        t = time.time()
        fx = MobileNetV3Features(v, weights=weights)
        fg, fp = fx.extract(g_img), fx.extract(p_img)
        timings[f"{fx.name} features"] = round(time.time() - t, 1)
        n_pca = int(min(512, len(gal) - 1))
        for view, label, pca in (("gap", "global pooling", None), ("grid", "7x7 mid-level grid", n_pca)):
            name = f"{fx.name} ({label})"
            clf = svm_pipeline("linear", pca=pca, C=svm_c).fit(fg[view], g_ids)
            results[f"{name} + linear SVM"] = summarize(svm_scores(clf, fp[view]), true_idx)
            results[f"{name} + cosine template"] = summarize(
                cosine_scores(fg[view], g_ids, fp[view], classes), true_idx)
            feats[name] = (fg[view], fp[view], pca)
            log(f"{name}: SVM rank-1 {results[f'{name} + linear SVM']['rank1']:.4f}, dim {fg[view].shape[1]}")

    # Few-shot: how many enrolment images per palm does the best extractor need?
    best_name = max(feats, key=lambda n: results[f"{n} + linear SVM"]["rank1"])
    fg, fp, pca = feats[best_name]
    curve = []
    for k in few_shot:
        keep = np.concatenate([np.flatnonzero(g_ids == c)[:k] for c in classes])
        row = {"images_per_palm": k,
               "cosine_rank1": summarize(cosine_scores(fg[keep], g_ids[keep], fp, classes), true_idx)["rank1"]}
        if k >= 2:
            p = min(pca, len(keep) - 1) if pca else None
            clf = svm_pipeline("linear", pca=p, C=svm_c).fit(fg[keep], g_ids[keep])
            row["svm_rank1"] = summarize(svm_scores(clf, fp), true_idx)["rank1"]
        curve.append(row)
    metrics = {
        "protocol": "cross-session: session 1 = gallery/train, session 2 = probe/test",
        "palms": int(len(classes)), "gallery_images": len(gal), "probe_images": len(prb),
        "results": {k: {m: v[m] for m in ("rank1", "rank5", "eer", "tar@far=1e-3")} for k, v in results.items()},
        "few_shot_features": best_name, "few_shot": curve, "seconds": timings,
        "total_minutes": round((time.time() - t_start) / 60, 1),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "curves.json").write_text(json.dumps({k: {"cmc": v["cmc"], "det": v["det"]} for k, v in results.items()}))
    from .plots import plot_all

    plot_all(results, curve, g_img, g_ids, p_img, p_ids, out / "figures")
    return metrics


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(ROOT / "data" / "tongji" / "ROI"))
    p.add_argument("--layout", choices=["tongji", "folders"], default="tongji")
    p.add_argument("--out", default=str(ROOT / "reports"))
    p.add_argument("--synthetic", action="store_true", help="run on generated palms (smoke test, not a result)")
    p.add_argument("--no-compcode", action="store_true")
    a = p.parse_args(argv)
    if a.synthetic:
        root = write_synthetic_dataset(Path(tempfile.mkdtemp()) / "synthetic", identities=10, per_session=4)
        return run(index_tongji(root), Path(a.out), few_shot=(1, 2, 4), include_compcode=not a.no_compcode)
    samples = index_tongji(a.data) if a.layout == "tongji" else index_folders(a.data)
    return run(samples, Path(a.out), include_compcode=not a.no_compcode)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
