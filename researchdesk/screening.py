"""Active screening. Only confirmed, previously observed labels enter a ranker.

No model weights or feedback are shared across reviews. The compiler gets item IDs
only for joining confirmations; neither IDs nor position are classifier features.
"""

from __future__ import annotations
import hashlib
import re
import html
import unicodedata

import numpy as np
from .search_core import Sparse


def canonical(s):
    raw = " ".join(unicodedata.normalize("NFKC", html.unescape(str(s or ""))).split())
    return re.sub(r"[\W_]+", "", raw.casefold())


def fingerprint(s):
    return hashlib.sha256(unicodedata.normalize("NFKC", s).encode("utf-8")).hexdigest()


def unit(arr):
    n = np.linalg.norm(arr)
    return arr / max(n, 1.0e-10)


class Rank:
    methods = ("keywords", "bm_history", "bm_nearest", "tf_nearest", "rocchio", "linear")

    def __init__(self, goal: str, documents: dict[str, str], cancel=lambda: None):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import FeatureUnion

        if not 3 <= len(documents) <= 30000 or len({canonical(v) for v in documents.values()}) != len(
            documents
        ):
            raise ValueError("Supply 3 to 30,000 unique titles")
        if not goal.strip() or len(goal) > 16000:
            raise ValueError("Specify concise inclusion criteria")
        self.ids = sorted(documents, key=lambda i: fingerprint(canonical(documents[i])))
        self.ix = {k: i for i, k in enumerate(self.ids)}
        self.titles = [documents[i] for i in self.ids]
        self.bm = Sparse(self.titles)
        self.q = self.bm.score(goal)
        cancel()
        # Dictionary/IDF on the given unlabeled candidate set. No future feedback.
        tf = FeatureUnion(
            [
                ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32)),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, dtype=np.float32
                    ),
                ),
            ]
        )
        x = tf.fit_transform(self.titles)
        cancel()
        self.x = x.tocsr() / np.float32(2**0.5)
        self.query = tf.transform([goal]).tocsr() / np.float32(2**0.5)
        self.cached = {}

    def score(self, shown: dict[str, int]):
        """Feedback is a finite map of human include/exclude decisions, not model picks."""
        if not set(shown) <= self.ix.keys() or any(
            type(x) is not int or x not in (0, 1) for x in shown.values()
        ):
            raise ValueError("Feedback must map item IDs to binary decisions")
        pos = np.array([self.ix[k] for k, v in shown.items() if v == 1], dtype=int)
        neg = np.array([self.ix[k] for k, v in shown.items() if v == 0], dtype=int)
        scores = {"keywords": self.q}
        if not len(pos):
            return scores
        total = np.zeros(len(self.ids))
        best = np.zeros_like(total)
        for i in pos:
            if i not in self.cached:
                if len(self.cached) >= 64:
                    self.cached.pop(next(iter(self.cached)))
                self.cached[i] = self.bm.score(self.titles[i])
            z = self.cached[i]
            total += z
            best = np.maximum(best, z)
        scores["bm_nearest"] = best
        scores["bm_history"] = total / len(pos)
        X = self.x
        maximum = np.zeros(len(self.ids))
        for j in range(0, len(pos), 48):
            top = X[pos[j : j + 48]] @ X.T
            maximum = np.maximum(maximum, np.asarray(top.max(axis=0).toarray()).ravel())
        scores["tf_nearest"] = maximum
        center = self.query.toarray()[0] + 0.75 * np.asarray(X[pos].mean(0)).ravel()
        if len(neg):
            center -= 0.15 * np.asarray(X[neg].mean(0)).ravel()
        scores["rocchio"] = X @ unit(center)
        if len(neg):
            from sklearn.linear_model import LogisticRegression

            y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
            model = LogisticRegression(
                C=2.0, solver="liblinear", max_iter=600, random_state=7415, class_weight="balanced"
            )
            model.fit(X[np.r_[pos, neg]], y)
            if max(model.n_iter_) >= 600:
                raise ValueError("Classifier did not converge")
            scores["linear"] = model.decision_function(X)
        if not all(np.isfinite(v).all() and v.shape == (len(self.ids),) for v in scores.values()):
            raise ArithmeticError("Invalid score vector")
        return scores

    def ordered(self, score, excluded=()):
        skip = set(excluded)
        return [self.ids[j] for j in np.argsort(-score, kind="stable") if self.ids[j] not in skip]
