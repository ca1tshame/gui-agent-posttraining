"""Recompute blinded decision outcomes without local application data or GPU access.
Order and hashes are intentional. No online data or private storage required.
"""

from __future__ import annotations
from collections import defaultdict
import json, hashlib
from pathlib import Path
from researchdesk.score import need, sign, estimate, distribution

BASE = Path(__file__).resolve().parents[1] / "results" / "commute"
HASHES = dict(
    cases="4e1ee504d1dc9b15eb02bbee5be69f528ea303b6dd7d14376fe861d26cfe5f99",
    filing="15b73974bfa2b1381f521e51eac33ea9009780a8f3dc8385cc41640da9069aa3",
    lookup="0ec9a4cd61ff38e948fe4c8fc59974a29b6d78e507369e8e5bcd9ffe10edf0a1",
    startup="b0bdf0fdfd4a4535a5f9157946ffbba107affea2ccdcda604cb0a55e571a0dd9",
)
ARMS = ["first", "later", "draft", "tfidf", "four"]


def source(k):
    data = (BASE / (k + ".json")).read_bytes()
    need(hashlib.sha256(data).hexdigest() == HASHES[k], "Changed outcome rows: " + k)
    return json.loads(data)


def executions(rows):
    need(len(rows) == 240)
    need({(r["arm"], r["case"]) for r in rows} == {(arm, i) for arm in ARMS for i in range(48)})
    need(len({r["block"] for r in rows}) == 16)
    for r in rows:
        need(r["ms"] > 0 and r["level"] in ("none", "neighbor", "supported", "view"))
        need(not r["executed"] or r["offered"])
        need(not r["match"] or r["offered"])
    return measure(rows, ARMS)


def measure(rows, arms):
    out = {}
    m = {a: {r["case"]: r for r in rows if r["arm"] == a} for a in arms}
    need(len(rows) == len(arms) * len(m["draft"]))
    for a in arms:
        g = list(m[a].values())
        need(set(m[a]) == set(m["draft"]))
        need(all(x["block"] == m["draft"][x["case"]]["block"] for x in g))
        need(
            all(
                x["full"] == (x["subject"] and x["match"] and x["executed"])
                and x["review"] + x["executed"] + x["error"] == 1
                for x in g
            )
        )
        groups = defaultdict(list)
        for x in g:
            y = m["draft"][x["case"]]
            groups[x["block"]].append(int(y["full"]) - int(x["full"]))
        change = sum(list(groups.values()), [])
        out[a] = dict(
            n=len(g),
            **{
                k: sum(x[k] for x in g)
                for k in "subject match offered executed full review error cold teacher student conflict".split()
            },
            shown=sum(x["level"] == "view" for x in g),
            wrong_tool=sum(x["offered"] and not x["match"] for x in g),
            incorrect=sum(x["executed"] and not x["full"] for x in g),
            time=distribution(x["ms"] for x in g),
            written=distribution(x["ms"] for x in g if x["executed"]),
            hot=distribution(x["ms"] for x in g if x["executed"] and not x["cold"]),
            decision=distribution(x["decision_ms"] for x in g),
            versus_draft=dict(
                fixed=change.count(1),
                broken=change.count(-1),
                case_p=sign(change.count(1), change.count(-1)),
                ci=estimate([(sum(v), len(v)) for v in groups.values()]),
            ),
        )
    return out


def filing(v):
    names = "words initial nearest adapted dense strict confirmed".split()
    rows = v["rows"]
    need(len(rows) == 1190)
    need({(r["method"], r["case"]) for r in rows} == {(n, k) for n in names for k in range(170)})
    goals = {r["case"]: r["goal"] for r in rows if r["method"] == "adapted"}
    ref = {r["case"]: int(r["success"]) for r in rows if r["method"] == "adapted"}
    summary = {}
    for n in names:
        data = [r for r in rows if r["method"] == n]
        groups = defaultdict(list)
        for r in data:
            need(goals[r["case"]] == r["goal"] and r["goal"] in range(10))
            need((r["pick"] is not None) == r["acted"] and (r["pick"] == r["goal"]) == r["success"])
            need(r["pick"] is None or r["pick"] in range(10))
            groups[r["goal"]].append(ref[r["case"]] - int(r["success"]))
        delta = sum(list(groups.values()), [])
        a, b = delta.count(1), delta.count(-1)
        summary[n] = dict(
            n=len(data),
            right=sum(r["success"] for r in data),
            wrong=sum(r["acted"] and not r["success"] for r in data),
            declined=sum(not r["acted"] for r in data),
            time=v["times"][n],
            adapted_vs_arm=dict(
                fixed=a,
                broken=b,
                case_p=sign(a, b),
                block_ci=estimate([(sum(p), len(p)) for p in groups.values()]),
            ),
        )
    top = {}
    for n in ("first", "grown"):
        ranked = v["top"][n]
        need(
            len(ranked) == len(goals)
            and all(len(set(r)) == len(r) == 3 and all(a in range(10) for a in r) for r in ranked)
        )
        final = "initial" if n == "first" else "adapted"
        need(all(ranked[r["case"]][0] == r["pick"] for r in rows if r["method"] == final))
        top[n] = sum(goals[i] in options for i, options in enumerate(ranked))
    return dict(split=summary, recall_at_3=top)


def lookup(v):
    rows = v["rows"]
    need(len({r["i"] for r in rows}) == len(rows) == 224)
    for r in rows:
        need(
            r["correct"]
            == (
                (r["response"] == "unique")
                if r["kind"] in ("past", "fresh")
                else r["response"] == r["kind"]
            )
        )
    return {
        k: dict(
            n=len(group),
            correct=sum(r["correct"] for r in group),
            scan=distribution(r["scan"] for r in group),
            indexed=distribution(r["fast"] for r in group),
        )
        for k in ("past", "fresh", "missing", "multiple", "short")
        for group in [[r for r in rows if r["kind"] == k]]
    }


def startup(v):
    need(v["stop"]["released"] and v["stop"]["no_receipt"])
    group = defaultdict(list)
    origins = {}
    rows = v["rows"]
    for r in rows:
        i = r["seq"]
        need(
            i in range(12)
            and r["origin"] in ("fast_memory", "agree", "disagree")
            and r["mode"] in ("eager", "lazy")
        )
        need(r["origin"] == origins.setdefault(i, r["origin"]))
        need(r["loads"] == int(r["mode"] == "eager" or r["origin"] != "fast_memory"))
        need(r["ms"] > 0 and r["full"] >= r["ms"] and r["captures"] >= 2)
        k = "memory" if r["origin"] == "fast_memory" else "visual"
        group[k + "_" + r["mode"]].append(r)
    need(len(rows) == len({(r["seq"], r["mode"]) for r in rows}) == 24)
    return {
        k: dict(
            loads=sum(x["loads"] for x in g),
            click=distribution(x["ms"] for x in g),
            total=distribution(x["full"] for x in g),
        )
        for k, g in group.items()
    }


def run():
    return dict(
        live=executions(source("cases")),
        filing=filing(source("filing")),
        lookup=lookup(source("lookup")),
        startup=startup(source("startup")),
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
