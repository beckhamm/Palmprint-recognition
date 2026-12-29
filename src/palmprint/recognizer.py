"""Reusable recognizer: enrol labelled palm ROIs, then identify new ones with a confidence score."""
from __future__ import annotations

import numpy as np

from .evaluate import svm_pipeline, svm_scores
from .features import MobileNetV3Features, load_images


class PalmRecognizer:
    def __init__(self, variant: str = "large", weights: str | None = "imagenet", C: float = 1.0):
        self.extractor = MobileNetV3Features(variant, weights=weights)
        self.clf = svm_pipeline("linear", C=C)

    def enroll(self, paths: list[str], identities: list) -> "PalmRecognizer":
        self.clf.fit(self.extractor(load_images(paths)), np.asarray(identities))
        return self

    def identify(self, paths: list[str], top: int = 3) -> list[list[tuple]]:
        """For each image, the ``top`` most likely identities with their SVM decision scores."""
        scores = svm_scores(self.clf, self.extractor(load_images(paths)))
        if scores.ndim == 1:  # two enrolled identities
            scores = np.stack([-scores, scores], axis=1)
        classes = self.clf.classes_
        order = np.argsort(-scores, axis=1)[:, :top]
        return [[(classes[j], float(s[j])) for j in row] for row, s in zip(order, scores)]
