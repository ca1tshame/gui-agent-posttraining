"""Pairwise reference selection; no network, no gold labels. Research feature extraction.
A local title to cite + two candidate references + optional chronological earlier titles.
"""

from __future__ import annotations
import re
import unicodedata
import numpy as np
from .search_core import words


def canonical(s):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", s).casefold())


def unique_before(query, options, history):
    # Input sorted by increasing date. Keep the most recent occurrence of each title.
    block = [query, *options]
    seen = {canonical(t) for t in block}
    protected = [set(words(t)) for t in block]
    result = []
    for entry in reversed(history):
        s = " ".join(entry.split())
        title = canonical(s)
        if len(title) < 4 or title in seen:
            continue
        tok = set(words(s))
        if any(len(tok & a) >= 0.8 * max(1, len(tok | a)) for a in protected):
            continue
        result.append(s)
        seen.add(title)
    return result[::-1]


def lexical(query, options):
    q = set(words(query))
    return [len(q & set(words(k))) for k in options]


def token_sim(left, right):
    return len(left & right) / max(1, len(left | right))


def pair_features(query, options, history, q, c, h):
    """Two rows; invariant to candidate order. Direction of all contrasts is A minus B."""
    names = ["cos", "terms", "jaccard", "coverage", "lnlength", "literal_title"]
    prefix = set(words(query))
    hist = [set(words(t)) for t in history]
    result = []
    similarities = h @ q
    for title, vector in zip(options, c):
        tokens = set(words(title))
        shared = prefix & tokens

        def ngrams(s):
            return set(zip(s, s[1:]))

        exact = token_sim(ngrams(words(query)), ngrams(words(title)))
        row = [
            float(q @ vector),
            len(shared),
            token_sim(prefix, tokens),
            len(shared) / max(1, len(tokens)),
            np.log1p(len(title)),
            exact,
        ]
        evidence = [0.0] * 11
        if history:
            hs = h @ vector
            order = np.argsort(-similarities, kind="stable")
            top = order[:3]
            hs3 = np.sort(hs)[-3:]
            weights = np.exp((similarities - similarities.max()) * 20)
            a = np.array([token_sim(u, tokens) for u in hist])
            center = h.mean(0)
            evidence = [
                hs.mean(),
                hs.max(),
                hs3.mean(),
                hs[top].mean(),
                float(hs @ weights / weights.sum()),
                float(center @ vector) / max(1e-9, np.linalg.norm(center)),
                a.mean(),
                a.max(),
                a[top].mean(),
                float(a @ weights / weights.sum()),
                np.mean([len(u & tokens) for u in hist]),
            ]
        result.append(row + evidence)
    names.extend(
        [
            "mean",
            "max",
            "top3",
            "topic3",
            "soft",
            "prototype",
            "jac_mean",
            "jac_max",
            "jac_topic",
            "jac_soft",
            "overlap_mean",
        ]
    )
    r = np.asarray(result, dtype=np.float64)
    if r.shape != (2, len(names)) or not np.isfinite(r).all():
        raise ValueError("Incomplete pair observations")
    return dict(zip(names, (r[0] - r[1]).tolist()))


def profile_rank(f, n):
    weight = 0.80 * n / (n + 3)
    return (1 - weight) * f["cos"] + weight * f["prototype"]


def decide(s):
    return 1 if s >= 0 else 2
