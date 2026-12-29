"""Figures for the README: sample ROIs, CMC curves, DET curves and the few-shot curve."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_all(results, few_shot, g_img, g_ids, p_img, p_ids, out: Path):
    out.mkdir(parents=True, exist_ok=True)

    # Samples: 4 palms, 3 gallery images (session 1) and 2 probe images (session 2) each.
    palms = np.unique(g_ids)[:4]
    fig, axes = plt.subplots(len(palms), 5, figsize=(8, 1.75 * len(palms)))
    for r, c in enumerate(palms):
        imgs = list(g_img[g_ids == c][:3]) + list(p_img[p_ids == c][:2])
        for k, ax in enumerate(axes[r]):
            ax.imshow(imgs[k], cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title("session 1" if k < 3 else "session 2", fontsize=9)
        axes[r][0].set_ylabel(f"palm {c}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "samples.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 4))
    for name, v in results.items():
        ax.plot(range(1, len(v["cmc"]) + 1), v["cmc"], marker="o", ms=3, label=name)
    ax.set_xlabel("rank")
    ax.set_ylabel("identification rate")
    ax.set_title("CMC: is the right palm in the top k?")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "cmc.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 4))
    for name, v in results.items():
        far, frr = np.array(v["det"]["far"]), np.array(v["det"]["frr"])
        ok = (far > 0) & (frr > 0)
        ax.loglog(far[ok], frr[ok], label=f"{name} (EER {100 * v['eer']:.2f}%)")
    ax.set_xlabel("false accept rate")
    ax.set_ylabel("false reject rate")
    ax.set_title("Verification trade-off (DET)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out / "det.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ks = [r["images_per_palm"] for r in few_shot]
    ax.plot(ks, [r["cosine_rank1"] for r in few_shot], "o-", label="cosine template")
    svm = [(r["images_per_palm"], r["svm_rank1"]) for r in few_shot if "svm_rank1" in r]
    if svm:
        ax.plot(*zip(*svm), "s-", label="linear SVM")
    ax.set_xlabel("enrolment images per palm")
    ax.set_ylabel("rank-1 identification")
    ax.set_title("How many enrolment images are needed?")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "few_shot.png", dpi=150)
    plt.close(fig)
