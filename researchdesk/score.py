"""Recompute paired results from minimized non-identifying live dispatch receipts (Python 3.10+, stdlib).
Time is measured in ms. A screen, not a strategy, is a sampling unit.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
import random
import statistics
from pathlib import Path

FIELDS = [
    "pick",
    "student",
    "teacher",
    "cold",
    "decision_ms",
    "inference_ms",
    "sent_ms",
    "wall_ms",
    "reason",
    "captures",
    "observe_ms",
]
PAIRS = {
    "dev": [("opd01", "cp2o"), ("cp2s", "cp2o"), ("owl4", "distill_pair"), ("history", "distill_pair")],
    "hold": [
        ("opd01", "pair"),
        ("owl4", "pair"),
        ("pair", "distill_pair"),
        ("opd01", "cp2o"),
        ("cp2s", "cp2o"),
        ("fixed", "history"),
        ("fixed_pair", "pair"),
        ("near", "history"),
        ("history", "distill_pair"),
        ("cp2o", "distill_pair"),
        ("owl4", "distill_pair"),
        ("base", "cp2o"),
        ("opd01", "cp1s"),
        ("cp1s", "cp1o"),
        ("cp1o", "cp2s"),
        ("cp1o", "cp2o"),
        ("fp2", "opd01"),
        ("fp4", "owl4"),
    ],
    "fast": [
        ("mix", "quick"),
        ("cp2o", "quick"),
        ("history", "quick"),
        ("owl4", "quick"),
        ("cp2o", "mix"),
        ("owl4", "mix"),
    ],
    "follow": [
        ("follow_initial", "follow"),
        ("e5_initial", "e5"),
        ("e5_recent", "e5"),
        ("student_initial", "student"),
        ("no_history", "student"),
        ("no_history", "follow"),
        ("nearest", "e5"),
        ("nearest", "follow"),
        ("e5", "follow"),
        ("student", "follow"),
        ("owl4", "follow"),
        ("student", "owl4"),
    ],
}


def need(x, msg="Invalid receipt"):
    if not x:
        raise ValueError(msg)


def pct(v, p):
    if not v:
        return None
    values = sorted(v)
    pos = p * (len(values) - 1)
    k = int(pos)
    return round(values[k] + (pos - k) * (values[min(k + 1, len(values) - 1)] - values[k]), 3)


def distribution(seq):
    v = [x for x in seq if x is not None]
    return dict(
        n=len(v), p50=pct(v, 0.5), p95=pct(v, 0.95), mean=round(statistics.mean(v), 3) if v else None
    )


def sign(good, bad):
    n = good + bad
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(good, bad) + 1)) / 2**n) if n else 1.0


def estimate(blocks, steps=4000):
    rng = random.Random(954384)
    sample = []
    for _ in range(steps):
        xs = rng.choices(blocks, k=len(blocks))
        sample.append(100 * sum(x for x, _ in xs) / sum(n for _, n in xs))
    return [pct(sample, 0.025), pct(sample, 0.975)]


def compare(rows, base, proposal, reps=4000):
    scores = []
    group = defaultdict(list)
    wall = []
    changed = 0
    for r in rows:
        a, b = [r["records"][k] for k in (base, proposal)]
        changed += int(b["pick"] != a["pick"])
        diff = int(b["pick"] == r["gold"]) - int(a["pick"] == r["gold"])
        scores.append(diff)
        group[r["block"]].append(diff)
        if not a["cold"] and not b["cold"]:
            wall.append(b["wall_ms"] - a["wall_ms"])
    good = scores.count(1)
    bad = scores.count(-1)
    d = [(sum(g), len(g)) for g in group.values()]
    return dict(
        n=len(rows),
        groups=len(d),
        fixed=good,
        broken=bad,
        changed=changed,
        delta_pp=round(100 * sum(scores) / len(rows), 3),
        cluster95_pp=estimate(d, reps),
        positive_groups=sum(x > 0 for x, _ in d),
        negative_groups=sum(x < 0 for x, _ in d),
        group_sign_p=round(sign(sum(x > 0 for x, _ in d), sum(x < 0 for x, _ in d)), 7),
        item_sign_p=round(sign(good, bad), 7),
        paired_wall_diff=distribution(wall),
    )


def by_method(rows, method):
    entries = [(r["records"][method], r["gold"]) for r in rows]
    good = sum(s["pick"] == y for s, y in entries)
    clicks = sum(s["pick"] != 0 for s, y in entries)
    warm = [s for s, _ in entries if not s["cold"]]
    groups = defaultdict(list)
    for r in rows:
        groups[r["block"]].append(r["records"][method]["pick"] == r["gold"])
    return dict(
        n=len(rows),
        correct=good,
        accuracy=round(good / len(rows), 6),
        wrong=clicks - good,
        abstain=len(entries) - clicks,
        clicked=clicks,
        teacher=sum(bool(s["teacher"]) for s, _ in entries),
        student=sum(bool(s["student"]) for s, _ in entries),
        reasons=dict(Counter(s["reason"] for s, _ in entries)),
        macro=round(statistics.mean(statistics.mean(g) for g in groups.values()), 6),
        all_in_group=sum(all(g) for g in groups.values()),
        groups=len(groups),
        same_choice_groups=sum(
            len({r["records"][method]["pick"] for r in rows if r["block"] == k}) == 1 for k in groups
        ),
        warm={
            k: distribution([s[k] for s in warm])
            for k in ["decision_ms", "inference_ms", "sent_ms", "wall_ms", "captures", "observe_ms"]
        },
        total_s=round(sum(s["wall_ms"] for s, _ in entries) / 1000, 3),
    )


def bins(series, rows):
    yield "all", rows
    if series == "follow":
        # Observed retrieval disagreement is a post-hoc diagnostic, not a separate test set.
        yield (
            "retrievers_disagree",
            [r for r in rows if r["records"]["nearest"]["pick"] != r["records"]["e5"]["pick"]],
        )
        return
    if series == "hold":
        yield "rule_unclear", [r for r in rows if r["rule_gap"]]
        yield (
            "disagree",
            [r for r in rows if r["records"]["opd01"]["pick"] != r["records"]["history"]["pick"]],
        )
    if series == "fast":
        yield "rule_unclear", [r for r in rows if r["rule_gap"]]
    yield "without_cues", [r for r in rows if not r["cue"]]
    for lang in ["zh", "en"]:
        yield lang, [r for r in rows if r["language"] == lang]


def parsed(doc):
    series = doc["series"]
    need(series in PAIRS and doc["fields"] == FIELDS and doc["format"] == "local-route-v1")
    arms = doc["arms"]
    need(len(set(arms)) == len(arms) and set(arms) >= set(k for p in PAIRS[series] for k in p))
    rows = []
    for e in doc["rows"]:
        need(len(e["trials"]) == len(arms) and type(e["gold"]) == int and 1 <= e["gold"] <= 4)
        row = {k: v for k, v in e.items() if k != "trials"}
        row["records"] = {}
        for arm, v in zip(arms, e["trials"]):
            need(len(v) == len(FIELDS))
            t = dict(zip(FIELDS, v))
            for k in ("pick", "student", "teacher"):
                need(type(t[k]) == int and 0 <= t[k] <= 4)
            need(type(t["cold"]) == bool and t["reason"] and t["wall_ms"] >= 0)
            need(t["pick"] == 0 if t["sent_ms"] is None else t["pick"] != 0)
            for k in ("decision_ms", "inference_ms", "sent_ms", "wall_ms", "observe_ms", "captures"):
                if t[k] is not None:
                    need(0 <= t[k] and math.isfinite(t[k]))
            if t["teacher"]:
                need(t["pick"] == t["teacher"])
            if t["student"] and not t["teacher"]:
                need(t["pick"] == t["student"])
            row["records"][arm] = t
        if series == "hold":
            need(row["rule_gap"] == (row["records"]["rule"]["reason"] == "abstain"))
        rows.append(row)
    need(len(rows) == {"hold": 130, "dev": 108, "fast": 130, "follow": 480}[series])
    need(len({r["index"] for r in rows}) == len(rows))
    if series == "follow":
        groups = defaultdict(list)
        for r in rows:
            groups[r["block"]].append(r["gold"])
        need(len(groups) == 120 and all(sorted(g) == [1, 2, 3, 4] for g in groups.values()))
    return rows


def summarize(doc, reps=4000):
    rows = parsed(doc)
    series = doc["series"]
    methods = doc["arms"]
    return {
        name: dict(
            n=len(chunk),
            arms={k: by_method(chunk, k) for k in methods},
            comparisons={a + "->" + b: compare(chunk, a, b, reps) for a, b in PAIRS[series]}
            if name in {"all", "rule_unclear", "retrievers_disagree", "disagree"}
            else {},
        )
        for name, chunk in bins(series, rows)
        if chunk
    }


def brief(doc, summary):
    print(
        doc["series"],
        "method | correct/n | wrong | abstain | student | teacher | decision p50 | whole p50/p95",
    )
    for k, a in summary["all"]["arms"].items():
        w = a["warm"]
        print(
            k,
            f"{a['correct']}/{a['n']}",
            a["wrong"],
            a["abstain"],
            a["student"],
            a["teacher"],
            w["decision_ms"]["p50"],
            w["wall_ms"]["p50"],
            w["wall_ms"]["p95"],
        )
    for k, r in summary["all"]["comparisons"].items():
        print(k, f"+{r['fixed']}/-{r['broken']}", r["delta_pp"], r["cluster95_pp"], r["item_sign_p"])


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("receipts", nargs="+", type=Path)
    for f in cli.parse_args().receipts:
        data = json.loads(f.read_bytes())
        brief(data, summarize(data))
