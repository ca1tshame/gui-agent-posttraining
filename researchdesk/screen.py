"""Offline title/abstract priority lists from local, explicit assessment history.

Run: python -m researchdesk.screen --demo
This module does not visit URLs, read file paths in records or write decisions.
It cannot tell whether a study is eligible for a systematic review.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import unicodedata

from .abstracts import AbstractRank, rrf
from .screening import Rank, canonical


def clean(raw, size):
    if not isinstance(raw, str):
        raise ValueError("Expected plain text")
    s = " ".join(raw.split())
    if not s or len(s) > size or not s.isprintable() or any(unicodedata.category(k) == "Cf" for k in s):
        raise ValueError("Invalid text")
    return s


def example():
    """Illustrative titles only. Not research data or observed performance."""
    return dict(
        criteria="Find research on interruptible GUI assistants",
        titles={
            "a": "Handling user interruptions in GUI control",
            "b": "Oceanic circulation models",
            "c": "Stopping a desktop task on request",
            "d": "Latency of visual assistance",
            "e": "Satellite scene segmentation",
            "f": "Personal document filing on shared computers",
        },
        feedback={"a": 1, "b": 0},
    )


def _bind(data):
    if not isinstance(data, dict) or set(data) - {"criteria", "titles", "feedback", "abstracts"}:
        raise ValueError("Unexpected data")
    goal = clean(data.get("criteria"), 4000)
    raw = data.get("titles")
    if not isinstance(raw, dict) or not 3 <= len(raw) <= 3500:
        raise ValueError("Need 3 to 3500 distinct titles")
    titles = {}
    for k, v in raw.items():
        if not isinstance(k, str) or clean(k, 100) != k:
            raise ValueError("Invalid identifier")
        titles[k] = clean(v, 520)
    if any(len(canonical(v)) < 6 for v in titles.values()) or len(
        set(map(canonical, titles.values()))
    ) != len(titles):
        raise ValueError("Short or duplicate titles")
    seen = data.get("feedback", {})
    if (
        not isinstance(seen, dict)
        or not (seen.keys() <= titles.keys())
        or any(type(y) is not int or y not in (0, 1) for y in seen.values())
    ):
        raise ValueError("Expected only explicit previous binary feedback")
    if "abstracts" in data:
        values = data["abstracts"]
        if not isinstance(values, dict) or not values.keys() <= titles.keys():
            raise ValueError("Invalid abstract IDs")
        values = {k: clean(v, 4400) for k, v in values.items()}
    else:
        values = None
    return goal, titles, dict(seen), values


def propose(data, limit=5, *, previous=None, residual=False):
    """Zero = explicitly deprioritize; omitted = undecided. Never read old unjudged papers into the fit."""
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("Limit outside 1..100")
    goal, titles, seen, values = _bind(data)
    extra = {}
    if previous is not None:
        old, docs, votes, bodies = _bind(previous)
        if not votes or goal != old or (values is None) != (bodies is None):
            raise ValueError("Need confirmed decisions and identical criteria and reading mode")
        names = {canonical(t): k for k, t in titles.items()}
        for k in votes:
            if k in titles or canonical(docs[k]) in names:
                raise ValueError("Remove previously judged IDs and title aliases from this batch")
            titles[k] = docs[k]
            if values is not None and k in bodies:
                values[k] = bodies[k]
        if len(titles) > 3500:
            raise ValueError("More than 3500 combined titles")
        seen.update(votes)
        extra["inherited"] = len(votes)
    if values is not None:
        bodies = {k: values.get(k, "") for k in titles}
        ranker = AbstractRank(goal, titles, bodies)
    else:
        ranker = Rank(goal, titles)
    scores = ranker.score(seen)
    skip = set(seen)
    if residual:
        import numpy as np

        if len(titles) - len(seen) < 12 or "linear" not in scores:
            raise ValueError("Need positive and negative feedback and at least 12 unread items")
        nearest = "nearest" if "nearest" in scores else "tf_nearest"
        controls = ("keywords", "bm_history", nearest, "rocchio", "bm_nearest")
        if "fusion" not in scores:
            scores["fusion"] = rrf(
                [scores[k] for k in controls], np.array([k not in seen for k in ranker.ids])
            )
        cap = max(1, round((len(titles) - len(seen)) * 0.05))
        omitted = {k for m in (*controls, "fusion") for k in ranker.ordered(scores[m], seen)[:cap]}
        skip.update(omitted)
        extra.update(omitted=len(omitted), per_rule=cap)
    return dict(
        input="title+abstract" if "abstracts" in data else "title",
        remaining=len(titles) - len(seen),
        confirmed=len(seen),
        positive=sum(seen.values()),
        proposals={name: ranker.ordered(s, skip)[:limit] for name, s in scores.items()},
        **extra,
    )


def unique_keys(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError("Repeated JSON keys")
    return d


def load_data(path):
    with path.open("rb") as f:
        raw = f.read(12 * 1024 * 1024 + 1)
    if len(raw) > 12 * 1024 * 1024:
        raise ValueError("Data exceeds 12 MiB")
    return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_keys)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true")
    group.add_argument("--input", type=Path)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument(
        "--previous", type=Path, help="Import only explicitly judged items from a matching earlier file"
    )
    parser.add_argument(
        "--residual",
        action="store_true",
        help="Hold out the union of six non-fitted shortlists for this call only",
    )
    args = parser.parse_args()
    if args.demo and (args.previous or args.residual):
        parser.error("Use --input to compare with your own records")
    if args.demo:
        data = example()
    else:
        data = load_data(args.input)
    previous = load_data(args.previous) if args.previous else None
    if args.previous and previous is None:
        parser.error("Previous history is empty")
    print(
        json.dumps(
            propose(data, args.limit, previous=previous, residual=args.residual), indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
