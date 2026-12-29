# Palmprint Recognition with MobileNetV3 + SVM

![CI](https://github.com/beckhamm/palmprint-recognition/actions/workflows/ci.yml/badge.svg)
![Benchmark](https://github.com/beckhamm/palmprint-recognition/actions/workflows/benchmark.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Can a lightweight, phone-friendly CNN identify people by their palm, without any fine-tuning?** Yes, if you keep
the spatial layout: frozen **MobileNetV3** features + a **linear SVM** reach **99.3% rank-1** on 600 palms, up from
62-65% with the usual global pooling. The project benchmarks this against two classic baselines on the public
**Tongji contactless palmprint** dataset, using the standard *cross-session* protocol: enrol on images from one
day, recognise images taken on another day.

It reports both biometric tasks:

- **Identification (1:N):** who is this? Rank-1 / rank-5 accuracy and the CMC curve.
- **Verification (1:1):** is this the claimed person? Equal error rate (EER) and true-accept rate at a 0.1%
  false-accept rate.

## Results

**Key findings**

- **Where you pool decides everything.** The textbook recipe (global-average-pooled ImageNet features + SVM) gets
  only **61-65% rank-1**. Keeping a 7 x 7 grid of mid-level MobileNetV3 features instead lifts the same frozen
  network to **99.3% rank-1 and 0.32% EER**. A palm is identified by *where* its lines run, and global pooling
  throws exactly that away.
- **The classic baseline is still the one to beat.** CompCode, a hand-crafted Gabor method from 2004, scores
  **99.83% rank-1 / 0.17% EER** on this aligned, single-device dataset. Frozen MobileNetV3 gets within half a point
  without any palm-specific training; fine-tuning would be the next step.
- **One enrolment image is enough to start.** With the grid features, a single image per palm already identifies
  **97.5%** of next-day images by cosine similarity, and three images give 99.4% with the SVM.

<!-- RESULTS:START -->
Cross-session protocol on **600 palms**: 6,000 enrolment images (session 1), 6,000 test images taken on another day (session 2). Produced by the [`Benchmark`](.github/workflows/benchmark.yml) workflow on a GitHub-hosted CPU runner (14.4 min end to end).

| Method | Rank-1 | Rank-5 | EER | TAR @ FAR 0.1% |
|---|---|---|---|---|
| **CompCode (Gabor, 2004 baseline)** | **99.83%** | 99.93% | 0.17% | 99.78% |
| Pixels + PCA + linear SVM | 88.65% | 91.87% | 4.73% | 88.63% |
| MobileNetV3-Small (global pooling) + linear SVM | 64.80% | 77.12% | 9.20% | 65.97% |
| MobileNetV3-Small (global pooling) + cosine template | 43.43% | 59.32% | 15.20% | 32.75% |
| MobileNetV3-Small (7x7 mid-level grid) + linear SVM | 99.20% | 99.67% | 0.42% | 99.32% |
| MobileNetV3-Small (7x7 mid-level grid) + cosine template | 98.32% | 99.35% | 1.13% | 97.13% |
| MobileNetV3-Large (global pooling) + linear SVM | 61.70% | 73.22% | 11.13% | 62.55% |
| MobileNetV3-Large (global pooling) + cosine template | 40.62% | 55.97% | 16.55% | 27.58% |
| MobileNetV3-Large (7x7 mid-level grid) + linear SVM | 99.28% | 99.85% | 0.32% | 99.32% |
| MobileNetV3-Large (7x7 mid-level grid) + cosine template | 98.97% | 99.60% | 0.95% | 98.02% |

**Enrolment images needed** (MobileNetV3-Large (7x7 mid-level grid)):

| Images per palm | Cosine template rank-1 | Linear SVM rank-1 |
|---|---|---|
| 1 | 97.47% | – |
| 2 | 98.48% | 98.57% |
| 3 | 98.68% | 99.42% |
| 5 | 99.07% | 99.45% |
| 10 | 98.97% | 99.28% |

<p align="center">
  <img src="reports/figures/cmc.png" width="48%">
  <img src="reports/figures/det.png" width="48%">
</p>
<p align="center">
  <img src="reports/figures/few_shot.png" width="44%">
  <img src="reports/figures/samples.png" width="40%">
</p>
<!-- RESULTS:END -->

## Dataset and protocol

| | |
|---|---|
| Dataset | [Tongji contactless palmprint](https://cslinzhang.github.io/ContactlessPalm/), ROI release |
| Size | 300 people, **600 palms**, 12,000 images (2 sessions x 10 images per palm) |
| Gallery / training | session 1: 6,000 images |
| Probe / test | session 2 (a different day): 6,000 images |
| Input | 128 x 128 grayscale ROI -> CLAHE contrast equalisation -> 224 x 224 x 3 |

The images are not redistributed here; `make data` downloads them from the authors' link. Please cite
Zhang et al., *Towards contactless palmprint recognition: A novel device, a new benchmark, and a collaborative
representation based identification approach*, Pattern Recognition 69 (2017).

## Methods compared

| Method | What it is |
|---|---|
| **CompCode** | Competitive coding (Kong & Zhang, 2004): 6 Gabor orientations, winner-take-all code, angular distance with small shifts. The classic hand-crafted palmprint baseline. |
| **Pixels + PCA + SVM** | "Eigenpalms": 32 x 32 pixels, PCA whitening, linear SVM. |
| **MobileNetV3 (global pooling) + SVM** | Final 7 x 7 map, global-average-pooled (576-d Small, 960-d Large), L2 + standardisation, linear SVM (libsvm, one-vs-one). The textbook transfer-learning recipe. |
| **MobileNetV3 (7x7 mid-level grid) + SVM** | A stride-16 block (14 x 14 map) pooled to a 7 x 7 grid and flattened, signed square root + L2, PCA to 512, linear SVM. Keeps *where* the lines are. |
| **... + cosine template** | No training at all: each palm is the mean of its normalised features; match by cosine similarity. |

A few-shot experiment then asks how many enrolment images per palm (1, 2, 3, 5, 10) the best extractor needs.

```mermaid
flowchart LR
    A[ROI image<br/>128x128 gray] --> B[CLAHE<br/>resize 224]
    B --> C[MobileNetV3<br/>ImageNet, frozen]
    C --> D[GAP feature<br/>576 / 960-d]
    D --> E[L2 + scale]
    E --> F[Linear SVM<br/>600 palms]
    E --> G[Cosine to<br/>palm templates]
    F & G --> H[Rank-1, CMC,<br/>EER, TAR@FAR]
```

The vectorised CompCode matcher turns the angular distance into one matrix product per shift (one-hot codes
times an orientation-distance matrix), so 36 million image comparisons run in minutes on a CPU.

## Run it

```bash
pip install -r requirements.txt
make data        # downloads Tongji ROI images into data/tongji/ROI
make benchmark   # writes reports/metrics.json and reports/figures/*
make smoke       # 1-minute run on generated palm-like images (a wiring check, not a result)
make test        # 16 tests; no downloads needed
```

Use the recognizer on your own ROI images:

```python
from palmprint.recognizer import PalmRecognizer

rec = PalmRecognizer("large").enroll(train_paths, train_ids)
rec.identify(["new_palm.png"], top=3)   # [[(identity, score), ...]]
```

Any dataset laid out as `<root>/<person>/<image>` works with `--layout folders`.

## Project layout

```
src/palmprint/
  data.py        dataset indexing, CLAHE preprocessing, synthetic palms for tests
  features.py    MobileNetV3 extractor, pixel features, CompCode (Gabor bank + distance)
  evaluate.py    SVM / cosine scoring, CMC, EER, TAR @ FAR
  run.py         the benchmark protocol
  recognizer.py  enrol / identify API
  plots.py       README figures
scripts/         dataset download, job-summary table
```

## Limitations

- Features are frozen ImageNet features. Fine-tuning with a metric-learning loss (ArcFace, triplet) would very
  likely close the last half point to CompCode; this project measures how far a phone-sized, training-free
  backbone gets on its own.
- Tongji ROIs are already aligned by the dataset authors. A real system also needs palm detection and ROI
  extraction, plus liveness checks against printed or replayed palms.
- One dataset, one capture device. Cross-device performance is not measured here.
- Palmprints are biometric data: deploy only with consent, secure template storage and a clear retention policy.
