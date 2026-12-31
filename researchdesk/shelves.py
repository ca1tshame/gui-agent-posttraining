"""Title-only filing suggestions, not an instruction to move or write a file.
The example CLI checks minimized outcomes without needing scikit-learn.
"""

from __future__ import annotations
from collections import Counter
import re, unicodedata
from .memory import canonical, clean, Ranker

STOP = set(
    "the a to for and of with in on or through by its via at an are without their between from is using how can more do does you your we our these this that which model models learning paper papers".split()
)


def tokens(title):
    s = unicodedata.normalize("NFKC", title).casefold()
    return {w for w in re.findall("[a-z0-9]+|[\u3400-\u9fff]{2}", s) if len(w) > 1 and w not in STOP}


LIMIT = 300
HISTORY = 1200


def labels(names):
    if not 2 <= len(names) <= 12:
        raise ValueError("请在主题栏列出 2–12 个不同的书架名。")
    names = [clean(k, 80) for k in names]
    if len(set(names)) != len(names) or not all(canonical(k) for k in names):
        raise ValueError("书架名应包含文字且互不重复。")
    return names


def histories(mem, names):
    names = labels(names)
    hist = [p for p in mem.history() if p.goal in names][-HISTORY:]
    return hist


def titles_only(topics, history, questions, cancel=lambda: None):
    """Compute all controls on identical titles. No path, author, venue, year or DOI is a feature."""
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity

    names = labels(topics)
    questions = [clean(x) for x in questions]
    if (
        not questions
        or len(questions) > LIMIT
        or len(history) > HISTORY
        or any(x.goal not in names for x in history)
    ):
        raise ValueError("请先选择一批可读的单条书目。")
    cancel()
    # Preserve original insertion order for incremental memory.
    known = {canonical(x.title): x.goal for x in history}
    counts = Counter(e.goal for e in history)
    rank = Ranker(history)
    X = rank.vector.transform(questions) if rank.vector else None
    near = cosine_similarity(X, rank.x) if X is not None else None
    scores = rank.clf.predict_proba(X) if rank.clf is not None else None
    vocabulary = [tokens(n) for n in names]
    out = []

    def winner(arr):
        ordered = sorted(range(len(arr)), key=lambda j: -arr[j])
        if not np.isfinite(arr).all():
            raise ValueError("非有限分类值")
        a, b = ordered[:2]
        return (None if arr[a] <= 1e-10 or arr[a] - arr[b] < 1e-9 else a), float(arr[a] - arr[b])

    for i, q in enumerate(questions):
        cancel()
        literal, _ = winner([len(xs & tokens(q)) for xs in vocabulary])
        memory = known.get(canonical(q))
        most = [0.0] * len(names)
        proba = [0.0] * len(names)
        if near is not None:
            for title, amount in zip(history, near[i], strict=True):
                j = names.index(title.goal)
                most[j] = max(most[j], float(amount))
        if scores is not None:
            for name, amount in zip(rank.clf.classes_, scores[i], strict=True):
                proba[names.index(name)] = float(amount)
        neighbor, dn = winner(most)
        learned, dl = winner(proba)
        # Insufficient/imbalanced demonstrations => don't make an adaptation look reliable.
        ready = all(counts[x] >= 2 for x in names)
        if memory:
            suggested = names.index(memory)
            reason = "confirmed"
        elif ready and learned is not None and neighbor == learned and dl >= 0.04 and dn >= 0.025:
            suggested = learned
            reason = "agree"
        else:
            suggested = None
            reason = "review"
        top = (
            sorted(range(len(names)), key=lambda j: (-proba[j], -most[j], j))[:3]
            if ready and learned is not None
            else []
        )
        out.append(
            dict(
                top=top,
                words=literal,
                nearest=neighbor,
                adapted=learned if ready else None,
                verified=suggested,
                route=reason,
            )
        )
    return out
