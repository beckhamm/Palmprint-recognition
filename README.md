# Palmprint Recognition with MobileNetV3 + SVM

![CI](https://github.com/beckhamm/palmprint-recognition/actions/workflows/ci.yml/badge.svg)
![Benchmark](https://github.com/beckhamm/palmprint-recognition/actions/workflows/benchmark.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Can a lightweight, phone-friendly CNN identify people by their palm, without any fine-tuning?**
This project extracts ImageNet features from **MobileNetV3** (Small and Large), trains a **linear SVM** on them,
and benchmarks the result against two classic baselines on the public **Tongji contactless palmprint** dataset,
using the standard *cross-session* protocol: enrol on images from one day, recognise images taken on another day.

It reports both biometric tasks:

- **Identification (1:N):** who is this? Rank-1 / rank-5 accuracy and the CMC curve.
- **Verification (1:1):** is this the claimed person? Equal error rate (EER) and true-accept rate at a 0.1%
  false-accept rate.

## Results

<!-- RESULTS:START -->
Results are produced by the [`Benchmark`](.github/workflows/benchmark.yml) workflow, which downloads the dataset
from the authors' link and runs the full protocol on a GitHub-hosted runner. The table and figures below are
filled in from its first run.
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
| **MobileNetV3-Small + SVM** | 576-d global-average-pooled ImageNet features, L2 + standardisation, linear SVM (libsvm, one-vs-one). |
| **MobileNetV3-Large + SVM** | Same with the 960-d Large backbone. |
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
make test        # 14 tests; no downloads needed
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
  likely do better; this project measures how far a phone-sized, training-free backbone gets on its own.
- Tongji ROIs are already aligned by the dataset authors. A real system also needs palm detection and ROI
  extraction, plus liveness checks against printed or replayed palms.
- One dataset, one capture device. Cross-device performance is not measured here.
- Palmprints are biometric data: deploy only with consent, secure template storage and a clear retention policy.
