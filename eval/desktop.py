"""Verify actual app-level results and paired differences on the same 48 requests.
No new cases are introduced by the final run. Standard library, no GPU."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from math import isfinite

from eval.commute import BASE, executions, source
from researchdesk.score import need, estimate, distribution

DIGEST = "11e2fc6239871692f17fbb140f04d21c2120d47d03866b28be1df2d7ed18801f"
FLAGS = "loaded preview tools source written full same_pick same_flow student teacher memory extra released".split()
TIMES = "wall choose plan handoff".split()


def histories(rows):
    executions(rows)
    reports = {}
    table = {
        a: {t["case"]: t for t in rows if t["arm"] == a}
        for a in ["first", "draft", "later", "four", "tfidf"]
    }
    # Each pair has one goal phrase shared by two profiles with opposite output requirements.
    # Group numbers are assigned before the runs. They denote neither text nor user identity.
    paired = [(i, i + 2) for i in range(48) if i % 4 in (0, 1)]
    for name, items in table.items():
        both = sum(items[i]["match"] and items[j]["match"] for i, j in paired)
        neither = sum(not items[i]["match"] and not items[j]["match"] for i, j in paired)
        reports[name] = dict(both_plans=both, neither_plan=neither, one_plan=24 - both - neither)
    old = table["first"]
    new = table["draft"]
    changes = Counter()

    def reason(t):
        if t["full"]:
            return "complete"
        if t["error"]:
            return "tool failure"
        if t["review"]:
            return "deferred"
        if not t["subject"] and not t["match"]:
            return "both wrong"
        return "wrong source" if t["match"] else "wrong workflow"

    for k in range(48):
        a, b = old[k], new[k]
        if a["full"] == b["full"]:
            continue
        if a["full"]:
            changes["lost: " + reason(b)] += 1
        else:
            label = reason(a)
            if a["review"] and a["subject"]:
                label += " with correct source"
            changes["fixed: " + label] += 1
    need(
        sum(val for key, val in changes.items() if key.startswith("fixed:"))
        - sum(val for key, val in changes.items() if key.startswith("lost:"))
        == sum(int(new[i]["full"]) - int(old[i]["full"]) for i in old)
    )

    def diff(i):
        return int(new[i]["full"]) - int(old[i]["full"])

    return dict(
        pairs=reports,
        changes=dict(changes),
        paired_phrase_ci_pp=estimate([(diff(i) + diff(j), 2) for i, j in paired]),
    )


def check(data, cases):
    ref = {r["case"]: r for r in cases if r["arm"] == "draft"}
    need(len(data) == 48 and {r["case"] for r in data} == set(range(48)) == set(ref))
    for r in data:
        need(set(r) == set(FLAGS + TIMES + ["case", "block"]))
        need(
            type(r["case"]) is int and type(r["block"]) is int and r["block"] == ref[r["case"]]["block"]
        )
        need(all(type(r[k]) is bool for k in FLAGS))
        need(
            all(
                type(r[k]) in (float, int) and isfinite(r[k]) and r[k] >= 0
                for k in TIMES
                if k != "handoff" or r["written"]
            )
        )
        need(r["wall"] > 0 and r["choose"] > 0 and r["written"] == (r["handoff"] is not None))
        need(abs(r["wall"] - r["choose"] - r["plan"] - (r["handoff"] or 0)) < 0.1)
        need(r["full"] == (r["tools"] and r["source"] and r["written"]))
        need(not r["tools"] or r["written"])
        need(not r["released"] or r["written"])
        need(not r["loaded"] or not r["memory"])
        need(r["memory"] == (not r["student"] and not r["teacher"]))
        x = ref[r["case"]]
        if r["same_pick"]:
            need(r["source"] == x["subject"])
        if r["same_flow"]:
            need(r["written"] == x["executed"] and r["tools"] == x["match"])
    result = dict(totals={k: sum(r[k] for r in data) for k in FLAGS}, n=len(data))
    for name, include in [
        ("all", lambda x: True),
        ("writes", lambda x: x["written"]),
        ("correct", lambda x: x["full"]),
        ("loaded", lambda x: x["loaded"] and x["written"]),
        ("no_load", lambda x: not x["loaded"] and x["written"]),
        ("memory", lambda x: x["memory"] and x["written"]),
        ("review", lambda x: not x["written"]),
    ]:
        result[name] = {k: distribution(r[k] for r in data if include(r)) for k in TIMES}
    return result


def run():
    cases = source("cases")
    raw = (BASE / "desktop.json").read_bytes()
    need(hashlib.sha256(raw).hexdigest() == DIGEST, "Incorrect desktop receipt")
    return dict(context=histories(cases), desktop=check(json.loads(raw), cases))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
