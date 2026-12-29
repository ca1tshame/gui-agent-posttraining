"""Offline next-paper recommendation. A read-only CLI, not a file mover."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .citations import canonical
from .improve import recommend, unambiguous

DEMO = {
    "confirmed": {
        "Vision": ["a", "b"],
        "Language": ["c", "d"],
    },
    "titles": {
        "a": "Deep Residual Learning for Image Recognition",
        "b": "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
        "c": "Language Models are Few-Shot Learners",
        "d": "Improving Language Understanding by Generative Pre-Training",
        "e": "Aligning language models to follow instructions",
    },
    "queries": ["e"],
}


def predict(data):
    """No query labels. Keep a stable ordering for any tied scores."""
    if not isinstance(data, dict) or set(data) - {"titles", "confirmed", "queries", "embeddings"}:
        raise ValueError("Expected titles, confirmed, queries, and optionally embeddings")
    titles = data.get("titles")
    history = data.get("confirmed")
    ids = data.get("queries")
    if (
        not isinstance(titles, dict)
        or not isinstance(history, dict)
        or not isinstance(ids, list)
        or not ids
    ):
        raise ValueError("Need a title map, a history map and a nonempty list of query IDs")
    if any(not isinstance(v, list) for v in history.values()) or not all(
        isinstance(k, str) for k in history
    ):
        raise ValueError("Use lists of confirmed item IDs keyed by folder name")
    support = {k for group in history.values() for k in group if isinstance(k, str)}
    if not all(
        isinstance(k, str) and k.strip() and k in titles for seq in [*history.values(), ids] for k in seq
    ):
        raise ValueError("Unknown or missing document")
    if any(not isinstance(t, str) or not canonical(t) for t in titles.values()):
        raise ValueError("Empty title")
    if support.intersection(ids) or len(ids) != len(set(ids)):
        raise ValueError("Queries must be distinct and not previously filed")
    keys = sorted(support.union(ids))
    if len({canonical(titles[k]) for k in keys}) != len(keys):
        raise ValueError("Duplicate titles; consolidate aliases before comparing")
    clean = unambiguous({k: history[k] for k in sorted(history)})
    if "embeddings" in data:
        table = data["embeddings"]
        if not isinstance(table, dict) or not set(keys) <= set(table):
            raise ValueError("Need a vector per document")
        vec = np.asarray([table[k] for k in keys], dtype=float)
        if vec.ndim != 2 or not np.isfinite(vec).all() or vec.shape[1] < 2:
            raise ValueError("Invalid embedding matrix")
        norms = np.linalg.norm(vec, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms <= 1e-10).any():
            raise ValueError("Invalid embedding norms")
        vec /= norms
        representation = "provided-unit"
    else:
        # Stateless, illustrative sparse baseline; no model download or future fitting.
        from sklearn.feature_extraction.text import HashingVectorizer

        vec = (
            HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=2048)
            .transform([titles[k] for k in keys])
            .toarray()
        )
        representation = "char-hash (not E5)"
    result = recommend(clean, titles, dict(zip(keys, vec)), ids, explain=True)
    for r in result:
        if r["tied"]:
            # In interactive use do not present random tie resolution as a recommendation.
            r["pred"]["plain"] = None
            r["top"]["plain"] = []
    return dict(representation=representation, retained={k: len(v) for k, v in clean.items()}, rows=result)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true")
    group.add_argument("--input", type=Path, metavar="JSON", help="read only this UTF-8 file")
    a = p.parse_args(argv)
    try:
        data = DEMO if a.demo else json.loads(a.input.read_text(encoding="utf-8-sig"))
        output = predict(data)
    except (ValueError, TypeError, KeyError, OSError) as e:
        p.error(str(e))
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
