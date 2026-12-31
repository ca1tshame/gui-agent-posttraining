"""Opt-in multi-view screening: only text the user can read, never unconfirmed picks.
Paired controls use the same local title/abstract corpus, no neural service or external requests.
"""

from __future__ import annotations
import numpy as np
from .screening import Rank
from .search_core import Sparse

ORDER = ("keywords", "bm_history", "nearest", "rocchio", "bm_nearest", "fusion", "linear", "adaptive")


def positive_average(matrix, ids, shape):
    return np.asarray(matrix[ids].mean(axis=0)).ravel() if ids else np.zeros(shape, dtype=np.float32)


def normalize(v):
    return v / max(1.0e-8, float(np.linalg.norm(v)))


def rrf(scores, unseen, offset=9):
    result = np.zeros(len(unseen))
    for vec in scores:
        rank = np.argsort(-vec, kind="stable")
        rank = rank[unseen[rank]]
        result[rank] += 1 / (offset + np.arange(len(rank)))
    return result / len(scores)


class AbstractRank:
    """Two independent vocabularies for title vs. body. Only earlier human votes are labels."""

    def __init__(self, goal, docs, abstracts, cancel=lambda: None):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from scipy.sparse import hstack

        base = Rank(goal, docs, cancel)
        self.ids, self.ix, self.ordered = base.ids, base.ix, base.ordered
        self.titles = base.titles
        if set(docs) != set(abstracts) or any(not isinstance(v, str) for v in abstracts.values()):
            raise ValueError("Abstracts must be keyed by the corresponding paper ID")
        self.bodies = [" ".join(abstracts[i].split())[:4400] for i in self.ids]
        self.nbody = sum(len(t) >= 100 for t in self.bodies)
        if self.nbody < 3:
            raise ValueError("Supply at least three abstracts of 100+ characters, or use title-only")
        # Title is always retained, missing abstracts remain empty (no imputation).
        self.terms = [a + " " + b for a, b in zip(self.titles, self.bodies)]
        self.bm = Sparse(self.terms)
        cancel()
        tf = TfidfVectorizer(
            ngram_range=(1, 2),
            analyzer="word",
            sublinear_tf=True,
            min_df=1,
            max_features=55000,
            dtype=np.float32,
        )
        body = tf.fit_transform(self.bodies)
        from sklearn.preprocessing import normalize as l2

        self.x = l2(hstack((base.x, body), format="csr"))
        self.goal = l2(hstack((base.query, tf.transform([goal])), format="csr")).toarray()[0]
        self.q = self.bm.score(goal)
        self.lex = {}
        cancel()

    def score(self, known):
        from sklearn.linear_model import LogisticRegression

        if not known.keys() <= self.ix.keys() or any(
            type(x) is not int or x not in (0, 1) for x in known.values()
        ):
            raise ValueError("Only explicit binary decisions")
        seen = np.zeros(len(self.ids), dtype=bool)
        pi = [self.ix[k] for k, y in known.items() if y]
        ni = [self.ix[k] for k, y in known.items() if not y]
        seen[pi + ni] = True
        out = dict(keywords=self.q)
        if not pi:
            return out
        v = np.zeros(len(self.ids))
        w = np.zeros_like(v)
        for i in pi:
            if i not in self.lex:
                if len(self.lex) >= 192:
                    del self.lex[next(iter(self.lex))]
                self.lex[i] = self.bm.score(self.terms[i])
            v += self.lex[i]
            w = np.maximum(w, self.lex[i])
        out.update(bm_history=v / len(pi), bm_nearest=w)
        X = self.x
        z = np.zeros(len(self.ids))
        for i in range(0, len(pi), 40):
            z = np.maximum(z, np.asarray((X[pi[i : i + 40]] @ X.T).max(axis=0).toarray()).ravel())
        out["nearest"] = z
        pos = positive_average(X, pi, X.shape[1])
        neg = positive_average(X, ni, X.shape[1])
        out["rocchio"] = X @ normalize(self.goal + 0.75 * pos - 0.15 * neg)
        # Equal reciprocal ranks of three lexical and two vector controls.
        out["fusion"] = rrf([out[k] for k in ORDER[:5]], ~seen)
        if ni:
            n = pi + ni
            y = np.r_[np.ones(len(pi)), np.zeros(len(ni))]
            lr = LogisticRegression(
                C=2, solver="liblinear", class_weight="balanced", max_iter=600, random_state=7415
            )
            lr.fit(X[n], y)
            if max(lr.n_iter_) >= 600:
                raise RuntimeError("Classifier did not converge")
            out["linear"] = lr.decision_function(X)
            # Do not conflate a trained score with rules. Keep a separate, removable branch.
            out["adaptive"] = rrf([out["fusion"], out["linear"]], ~seen)
        if not all(s.shape == seen.shape and np.isfinite(s).all() for s in out.values()):
            raise ArithmeticError("Nonfinite scores")
        return out
