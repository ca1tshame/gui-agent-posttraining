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

from .abstracts import AbstractRank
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


def propose(data, limit=5):
    """No reference labels. Zero = explicitly deprioritize; omitted = undecided."""
    if not isinstance(data, dict) or set(data) - {"criteria", "titles", "feedback", "abstracts"}:
        raise ValueError("Unexpected data")
    goal = clean(data.get("criteria"), 4000)
    raw = data.get("titles")
    if not isinstance(raw, dict) or not 3 <= len(raw) <= 3500:
        raise ValueError("Need 3 to 3500 distinct titles")
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("Limit outside 1..100")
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
        bodies = {k: clean(values[k], 4400) if k in values else "" for k in titles}
        ranker = AbstractRank(goal, titles, bodies)
    else:
        ranker = Rank(goal, titles)
    scores = ranker.score(seen)
    return dict(
        input="title+abstract" if "abstracts" in data else "title",
        remaining=len(titles) - len(seen),
        confirmed=len(seen),
        positive=sum(seen.values()),
        proposals={name: ranker.ordered(s, seen)[:limit] for name, s in scores.items()},
    )


def unique_keys(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError("Repeated JSON keys")
    return d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true")
    group.add_argument("--input", type=Path)
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    if args.demo:
        data = example()
    else:
        with args.input.open("rb") as f:
            raw = f.read(12 * 1024 * 1024 + 1)
        if len(raw) > 12 * 1024 * 1024:
            raise ValueError("Data exceeds 12 MiB")
        data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_keys)
    print(json.dumps(propose(data, args.limit), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
