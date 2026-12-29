"""Online filing from explicit corrections, with a frozen encoder and reversible state.

No recommendation becomes its own training label. Reconstruct from confirmations
instead of mutating a global policy; forgetting an item means removing its gradient.
"""

from __future__ import annotations
import hashlib
import re
import unicodedata
import numpy as np

STOP = set(
    "the a to for and of with in on or through by its via at an are without their between from is using how can more do does you your we our these this that which model models learning paper papers".split()
)


def tokens(title):
    s = unicodedata.normalize("NFKC", title).casefold()
    return {w for w in re.findall("[a-z0-9]+|[\u3400-\u9fff]{2}", s) if len(w) > 1 and w not in STOP}


def stable(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Filer:
    def __init__(self, folders, histories, embeddings):
        self.names = tuple(folders)
        if (
            len(set(self.names)) != len(self.names)
            or len(self.names) < 2
            or len(histories) != len(self.names)
        ):
            raise ValueError("Need two or more distinct folders")
        records = []
        for i, rows in enumerate(histories):
            if not rows:
                raise ValueError("Empty profile")
            for j, k in enumerate(rows):
                records.append((j, stable(k), i, k))
        # Round-robin by order of confirmation in each folder. No sorted-label runs.
        records.sort()
        self.ids = [r[-1] for r in records]
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("Only single-label history may enter this fit")
        self.label = np.array([r[2] for r in records])
        vec = np.asarray([embeddings[k] for k in self.ids], dtype=np.float64)
        if vec.ndim != 2 or not np.isfinite(vec).all():
            raise ValueError("Invalid history")
        self.center = vec.mean(0)
        self.X = self.transform(vec)
        self.eye = np.eye(len(self.names))[self.label]
        self.prototypes = self.unit(self.eye.T @ self.X)
        self.W = self.fit()

    @staticmethod
    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)

    def transform(self, arr):
        x = np.atleast_2d(np.asarray(arr, dtype=np.float64))
        if x.shape[1] != self.center.shape[0] or not np.isfinite(x).all():
            raise ValueError("Invalid query")
        return self.unit(x - self.center)

    def fit(self):
        """Single pass multiclass passive-aggressive update with capped step."""
        w = np.zeros((len(self.names), self.X.shape[1]), np.float64)
        for x, gold in zip(self.X, self.label):
            y = w @ x
            rival = y.copy()
            rival[gold] = -np.inf
            k = int(rival.argmax())
            loss = 1.0 - y[gold] + y[k]
            if loss > 0:
                scale = min(0.60, loss / (2 * float(x @ x) + 1e-9))
                v = scale * x
                w[gold] += v
                w[k] -= v
        return w

    def rank(self, vectors):
        z = self.transform(vectors)
        centroids = z @ self.prototypes.T
        updates = z @ self.W.T
        similarity = z @ self.X.T
        # Average the closest three item vectors per folder, limited support for cold shelves.
        near = []
        for i in range(len(self.names)):
            s = similarity[:, self.label == i]
            n = min(3, s.shape[1])
            near.append(np.partition(s, -n, axis=1)[:, -n:].mean(1))
        local = np.array(near).T
        rank = 0.45 * centroids + 0.30 * local + 0.25 * updates
        return dict(centroid=centroids, neighbor=local, online=updates, combined=rank)

    def explain(self, vector, n=3):
        values = self.rank(vector)
        z = self.transform(vector)[0]
        sim = self.X @ z
        result = []
        for i in np.argsort(-values["combined"][0], kind="stable")[:n]:
            item = int(np.where(self.label == i, sim, -np.inf).argmax())
            result.append(
                dict(
                    folder=self.names[i],
                    example=self.ids[item],
                    support=int((self.label == i).sum()),
                    score=round(float(values["combined"][0, i]), 6),
                    online=float(values["online"][0, i]),
                    neighbor=float(values["neighbor"][0, i]),
                )
            )
        return result
