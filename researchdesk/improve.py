"""Pure ranking from prior confirmations. No database, model server or automatic writes.

Treat a query as a *new* document. Pass only label-confirmed history, not
the current labels or recommendations. Batch before incorporating feedback.
"""

from __future__ import annotations

from collections import Counter
import re

import numpy as np

from .filing import Filer, stable, tokens
from .search_core import Sparse, ordered


def unambiguous(history, withheld=(), minimum=2):
    """Discard ambiguous supervision, including items filed in multiple places."""
    if type(minimum) is not int or minimum < 1:
        raise ValueError("Invalid minimum")
    hidden = set(withheld)
    counts = Counter(t for v in history.values() for t in set(v))
    clean = {}
    for k, v in history.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError("Invalid class")
        seq = [i for i in dict.fromkeys(v) if counts[i] == 1 and i not in hidden]
        if len(seq) >= minimum:
            clean[k] = seq
    return clean


def tfidf_probabilities(history, titles, queries):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion

    vec = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ]
    )
    samples = [titles[k] for group in history for k in group]
    classes = [i for i, g in enumerate(history) for _ in g]
    clf = LogisticRegression(C=4, max_iter=650, random_state=878)
    clf.fit(vec.fit_transform(samples), classes)
    return clf.predict_proba(vec.transform(queries))


def ranks(values, ids):
    if values.ndim != 2 or len(ids) != len(values) or not np.isfinite(values).all():
        raise ValueError("Misaligned scores")
    result = []
    for k, row in zip(ids, values):
        keys = np.array(sorted(range(len(row)), key=lambda j: stable(str(k) + ":" + str(j))))
        result.append(keys[ordered(row[keys])].tolist())
    return result


def recommend(history, titles, embeddings, ids, explain=False):
    """Return predictions for unseen ids. Order of folders must be stable for paired evaluations."""
    ids = list(ids)
    names = list(history)
    support = list(history.values())
    flat = [k for v in support for k in v]
    if len(flat) != len(set(flat)) or set(flat) & set(ids) or len(set(ids)) != len(ids):
        raise ValueError("Duplicate or overlapping identities")
    if not ids or len(names) < 2 or any(not g for g in support):
        raise ValueError("Need at least two populated folders and one query")
    if not all(isinstance(titles[t], str) and titles[t].strip() for t in flat + ids):
        raise ValueError("Invalid title")
    if set(titles[i].strip().casefold() for i in flat) & set(titles[i].strip().casefold() for i in ids):
        raise ValueError("Duplicate title across training/query sets")
    filer = Filer(names, support, embeddings)
    x = np.asarray([embeddings[k] for k in ids])
    texts = [titles[k] for k in ids]
    features = filer.rank(x)
    terms = Sparse([titles[k] for k in flat])
    edges = np.cumsum([0] + [len(g) for g in support])
    votes = np.array([np.add.reduceat(terms.score(q), edges[:-1]) for q in texts])
    tags = [tokens(re.sub("->", " ", n)) for n in names]
    lexical = np.array([[len(tokens(q) & t) for t in tags] for q in texts])
    unique = (lexical.max(1) > 0) & ((lexical == lexical.max(1)[:, None]).sum(1) == 1)
    scores = dict(
        plain=lexical,
        sparse=votes,
        tfidf=tfidf_probabilities(support, titles, texts),
        learn=features["combined"],
        centroid=features["centroid"],
        neighbor=features["neighbor"],
    )
    by_method = {k: ranks(v, ids) for k, v in scores.items()}
    out = []
    for i, k in enumerate(ids):
        row = {m: [names[j] for j in order[i][:3]] for m, order in by_method.items()}
        r = dict(item=k, tied=not bool(unique[i]), top=row, pred={m: q[0] for m, q in row.items()})
        if explain:
            r["neighbors"] = filer.explain(x[i])
        out.append(r)
    return out
