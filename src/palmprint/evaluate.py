"""Classifiers and biometric metrics: rank-k identification, CMC, verification EER and TAR @ FAR."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC


def svm_pipeline(kind: str = "linear", pca: int | None = None, C: float = 1.0):
    steps = [Normalizer(), StandardScaler()]
    if pca:
        steps.append(PCA(pca, whiten=True, random_state=0))
    # libsvm's one-vs-one SVC: with 600 classes and 10 images each, its 180k tiny pairwise problems train in seconds,
    # while one-vs-rest LinearSVC needs hours to converge on the same data.
    kernel = "linear" if kind == "linear" else "rbf"
    steps.append(SVC(C=C, kernel=kernel, gamma="scale", decision_function_shape="ovr", cache_size=1000))
    return make_pipeline(*steps)


def svm_scores(clf, X: np.ndarray, chunk: int = 250) -> np.ndarray:
    """Decision scores (N_probe, N_classes), higher = more similar.

    Computed in chunks: one-vs-one SVC builds an (n, classes * (classes - 1) / 2) matrix internally, which is
    about 8.6 GB for 6,000 probes and 600 palms at once.
    """
    return np.concatenate([clf.decision_function(X[i:i + chunk]) for i in range(0, len(X), chunk)])


def cosine_scores(gallery: np.ndarray, g_ids: np.ndarray, probe: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Cosine similarity of each probe to each class template (mean of the class's L2-normalised features)."""
    g = gallery / np.linalg.norm(gallery, axis=1, keepdims=True)
    p = probe / np.linalg.norm(probe, axis=1, keepdims=True)
    templates = np.stack([g[g_ids == c].mean(0) for c in classes])
    templates /= np.linalg.norm(templates, axis=1, keepdims=True)
    return p @ templates.T


def cmc(scores: np.ndarray, true_idx: np.ndarray, max_rank: int = 10) -> np.ndarray:
    """Cumulative match characteristic: share of probes whose true class is within the top r, r = 1..max_rank."""
    true_score = scores[np.arange(len(scores)), true_idx][:, None]
    ranks = (scores > true_score).sum(1) + 1
    return np.array([(ranks <= r).mean() for r in range(1, max_rank + 1)])


def verification(scores: np.ndarray, true_idx: np.ndarray) -> dict:
    """Probe-vs-class verification from an identification score matrix.

    Genuine = probe vs its own class; impostor = probe vs every other class.
    """
    mask = np.zeros_like(scores, dtype=bool)
    mask[np.arange(len(scores)), true_idx] = True
    gen, imp = np.sort(scores[mask]), np.sort(scores[~mask])
    thresholds = np.unique(np.concatenate([gen, imp]))
    # For each threshold t: FAR = P(impostor >= t), FRR = P(genuine < t)
    far = 1 - np.searchsorted(imp, thresholds, side="left") / len(imp)
    frr = np.searchsorted(gen, thresholds, side="left") / len(gen)
    i = int(np.argmin(np.abs(far - frr)))
    out = {"eer": float((far[i] + frr[i]) / 2), "genuine": len(gen), "impostor": len(imp)}
    for target in (1e-2, 1e-3):
        ok = far <= target
        out[f"tar@far={target:g}"] = float(1 - frr[ok].min()) if ok.any() else 0.0
    out["curve"] = {"far": far[:: max(1, len(far) // 400)].tolist(), "frr": frr[:: max(1, len(frr) // 400)].tolist()}
    return out


def summarize(scores: np.ndarray, true_idx: np.ndarray) -> dict:
    c = cmc(scores, true_idx)
    v = verification(scores, true_idx)
    return {"rank1": round(float(c[0]), 4), "rank5": round(float(c[4]), 4), "eer": round(v["eer"], 4),
            "tar@far=1e-3": round(v["tar@far=0.001"], 4), "cmc": c.round(4).tolist(), "det": v["curve"]}
