"""Recompute scorecards from minimized local app receipts. Does not simulate clicks or retrain."""

from __future__ import annotations

import argparse, hashlib, json, math
from pathlib import Path
from collections import Counter
from researchdesk.score import (
    need,
    FIELDS,
    PAIRS,
    parsed,
    distribution,
    by_method,
    compare,
    sign,
    estimate,
)

BASE = Path(__file__).resolve().parents[1] / "results" / "compass"
HASH = "8e531586ebdc4d99b56781c8da2b75e3af07d952f58c46051f859a9a59e8b6a5"
CASES = dict(dev=108, hold=130, fast=130, follow=480, validate=84, future=160, check=62, new=59)
EXTRA = dict(week=100, transfer=80, manual=38, dispatch=177, discovery=96)
PAIRED = {
    "validate": [("cp2o", "cp3s"), ("cp2o", "cp3o"), ("owl4", "route")],
    "future": [("cp2o", "cp3s"), ("cp2o", "cp3o"), ("cp3s", "cp3o"), ("owl4", "route"), ("e5", "route")],
    "check": [("cp2o", "testref_aclfileo"), ("quick", "updated_quick")],
    "new": [
        ("cp2o", "quick"),
        ("owl4", "quick"),
        ("history", "quick"),
        ("opd01", "quick"),
        ("cp2o", "testref_aclfiles"),
        ("cp2o", "testref_aclfileo"),
        ("quick", "updated_quick"),
        ("initial", "history"),
    ],
}


def load():
    def digest(data):
        return hashlib.sha256(data).hexdigest()

    seal = (BASE / "manifest.json").read_bytes()
    need(digest(seal) == HASH, "Unexpected manifest")
    h = json.loads(seal)
    need(set(h) == set(CASES) | set(EXTRA) | {"workday", "training", "quotes"})
    out = {}
    for k, v in h.items():
        raw = (BASE / (k + ".json")).read_bytes()
        need(v == digest(raw), k)
        out[k] = json.loads(raw)
    return out


def details(series, doc):
    need(doc["series"] == series and doc["fields"] == FIELDS)
    if series in PAIRS:
        rows = parsed(doc)
    else:
        need(doc["format"] == ("field-v1" if series in ("check", "new") else "first-sentence-v1"))
        rows = []
        need(len(set(doc["arms"])) == len(doc["arms"]))
        for entry in doc["rows"]:
            row = {k: v for k, v in entry.items() if k != "trials"}
            need(1 <= row["gold"] <= 4)
            row["records"] = {}
            for k, v in zip(doc["arms"], entry["trials"], strict=True):
                r = dict(zip(FIELDS, v, strict=True))
                for col in ("pick", "teacher", "student"):
                    need(type(r[col]) is int and 0 <= r[col] <= 4)
                need((r["pick"] == 0) == (r["sent_ms"] is None))
                need(r["pick"] == (r["teacher"] or r["student"] or r["pick"]))
                need(type(r["cold"]) is bool and r["reason"])
                for col in (
                    "decision_ms",
                    "inference_ms",
                    "sent_ms",
                    "wall_ms",
                    "captures",
                    "observe_ms",
                ):
                    need(r[col] is None or (math.isfinite(r[col]) and r[col] >= 0))
                row["records"][k] = r
            rows.append(row)
    need(len(rows) == len({r["index"] for r in rows}) == CASES[series])
    return rows


def measure(series, doc, reps):
    rows = details(series, doc)
    pairs = PAIRS.get(series) or PAIRED[series]

    def summarize(chunk):
        return dict(
            n=len(chunk),
            arms={m: by_method(chunk, m) for m in doc["arms"]},
            pairs={a + "->" + b: compare(chunk, a, b, reps) for a, b in pairs},
        )

    answer = {"all": summarize(rows)}
    for key in ("rule_gap", "hard"):
        subset = [x for x in rows if x.get(key)]
        if subset:
            answer[key] = summarize(subset)
    return answer


def counts(rows, *fields):
    return {k: sum(x[k] for x in rows) for k in fields}


def workflows(data):
    for k, n in EXTRA.items():
        need(len(data[k]) == n, k)
    week = data["week"]
    need(all(t["performed"] for t in week))
    demos = [r for r in week if r["phase"] == "demonstrate"]
    test = [r for r in week if r["phase"] == "application"]
    need(len(demos) == 40 and len(test) == 60)
    recipes = dict(
        n=len(test),
        demos=len(demos),
        **counts(test, "keyword", "nearest", "near_suggested", "suggested", "on_target", "actual_auto"),
        tools=dict(Counter(a for x in week for a in x["tools"])),
    )
    items = data["transfer"]
    need(len({t["i"] for t in items}) == len(items))

    def run(sub):
        return dict(
            n=len(sub),
            saved=sum(x["saved"] for x in sub),
            correct_and_saved=sum(x["saved"] and x["signals"]["learned"] == 1 for x in sub),
            methods={
                k: {
                    "right": sum(x["signals"][k] == 1 for x in sub),
                    "wrong": sum(x["signals"][k] == -1 for x in sub),
                }
                for k in items[0]["signals"]
            },
            plan=distribution(x["suggest_ms"] for x in sub),
            write=distribution(x["ms"] for x in sub if x["saved"]),
        )

    transfer = {"all": run(items)}
    for kind in sorted({x["source"] for x in items}):
        transfer[kind] = run([x for x in items if x["source"] == kind])
    links = data["dispatch"]
    need(len(set((t["arm"], t["case"]) for t in links)) == len(links))
    complete = {}
    for mode in ("cp2o", "owl4", "quick"):
        selected = [r for r in links if r["arm"] == mode]
        need({r["case"] for r in selected} == set(range(59)))
        for r in selected:
            need(r["full"] == bool(r["correct"] and r["dispatched"] and r["match"]))
            need(
                math.isclose(
                    r["total_active_ms"], r["web_ms"] + r["suggest_ms"] + r["out_ms"], abs_tol=0.001
                )
            )
        delivered = [v for v in selected if v["dispatched"]]
        complete[mode] = dict(
            n=len(selected),
            **counts(selected, "correct", "dispatched", "match", "full", "nearest", "surface", "literal"),
            bad_files=sum(not x["full"] for x in delivered),
            active_ms=distribution(x["total_active_ms"] for x in delivered),
        )
    winners = {m: {r["case"] for r in links if r["arm"] == m and r["full"]} for m in complete}
    for m in ("cp2o", "owl4"):
        a, b = winners[m], winners["quick"]
        complete[m]["vs_quick"] = {
            "gained": len(b - a),
            "lost": len(a - b),
            "p": sign(len(b - a), len(a - b)),
        }
    return dict(week=recipes, transfer=transfer, dispatch=complete)


def library(rows):
    result = {}
    need(len({r["i"] for r in rows}) == len(rows) == 38)
    for m in rows[0]["records"]:
        a = [r["records"][m] for r in rows if r["supported"]]
        b = [r["records"][m] for r in rows if not r["supported"]]
        need(len(a) == 32 and len(b) == 6)
        need(all(t["done"] + t["wrong"] == int(t["opened"]) and not (t["none"] and t["opened"]) for t in a))
        result[m] = dict(
            n=len(a),
            nav_failure=sum(not (t["none"] or t["opened"]) for t in a),
            **counts(a, "done", "wrong", "none", "student", "teacher"),
            active_ms=distribution(x["elapsed"] for x in a),
            extra_opens=sum(t["opened"] for t in b),
        )
    return result


def catalog(rows, reps):
    need(len({r["i"] for r in rows}) == len(rows) == 96)
    top = {
        k: {j: sum((x["ranks"][k] or 100000) <= j for x in rows) for j in (1, 4, 10, 50)}
        for k in ("bm25", "hybrid", "semantic")
    }
    out = {}
    for m in ("student", "teacher", "fast"):
        a = [x["trials"][m] for x in rows]
        need(
            all(
                t["pick"] in range(1, 5) and t["correct"] == (t["pick"] == r["ranks"]["hybrid"])
                for t, r in zip(a, rows)
            )
        )
        z = [int(t["correct"]) - int(r["ranks"]["hybrid"] == 1) for t, r in zip(a, rows)]
        out[m] = dict(
            **counts(a, "correct", "student", "teacher"),
            total_ms=distribution(x["ms"] for x in a if not x["cold"]),
            gains=z.count(1),
            losses=z.count(-1),
            delta95=estimate([(d, 1) for d in z], reps),
        )
    return dict(n=len(rows), shortlist=top, arms=out)


def long_form(rows, reps):
    # One continuous clock per fresh task and arm, measured again from the application UI.
    modes = ("cold", "nearest", "early", "current", "expert")
    pairs = {(t["case"], t["arm"]): t for t in rows}
    need(len(pairs) == len(rows) == 105)
    need(set(pairs) == {(i, m) for i in range(21) for m in modes})
    for (i, _), r in pairs.items():
        need(0 <= r["block"] < 7 and r["block"] == pairs[i, "current"]["block"])
        need(r["full"] == (r["subject"] and r["recipe"] and r["executed"]))
        need(sum([r["review"], r["executed"], r["error"]]) == 1)
        need(not r["executed"] or (r["attempted"] and r["app_ms"] > 0))
        need(0 < r["ms"] < math.inf and (r["select_ms"] or 0) + (r["app_ms"] or 0) <= r["ms"] + 1)
    out = {}
    for m in modes:
        g = [pairs[i, m] for i in range(21)]
        need(set(Counter(r["block"] for r in g).values()) == {3})
        delta = [int(pairs[r["case"], "current"]["full"]) - int(r["full"]) for r in g]
        blocks = [(sum(d for d, r in zip(delta, g) if r["block"] == b), 3) for b in range(7)]
        out[m] = dict(
            n=len(g),
            **counts(
                g,
                "attempted",
                "subject",
                "recipe",
                "executed",
                "review",
                "full",
                "error",
                "cold",
                "teacher",
                "student",
            ),
            bad_artifact=sum(r["executed"] and not r["full"] for r in g),
            all_ms=distribution(x["ms"] for x in g),
            written_ms=distribution(x["ms"] for x in g if x["executed"]),
            warm_written_ms=distribution(x["ms"] for x in g if x["executed"] and not x["cold"]),
            current_minus_this=dict(
                gains=delta.count(1),
                losses=delta.count(-1),
                p_case=sign(delta.count(1), delta.count(-1)),
                interval=estimate(blocks, reps),
            ),
        )
    return out


def exact(d):
    rows = d["rows"]
    need(len(rows) == 96 and {r["i"] for r in rows} == set(range(96)))
    need(all(not r["missing"] and r["ms"] > 0 for r in rows))
    return dict(
        n=len(rows),
        **counts(rows, "correct", "missing"),
        refused=d["controls"],
        ms=distribution(r["ms"] for r in rows),
    )


def training(rows):
    need(len(rows) == 4)
    phases = []
    for i, r in enumerate(rows, 1):
        need(r["round"] == i and r["correct"] == r["sft"]["examples"] <= r["teacher"])
        need(0 < r["kept"] == sum(r["decisions"].values()) <= r["student"])
        need(0 <= r["native_right"] <= r["student"] and 0 <= r["replay"] <= r["correct"])
        need(r["kept"] + r["replay"] == r["opd"]["examples"])
        phases.extend([r["sft"], r["opd"]])
    for t in phases:
        need(t["epochs"] * t["examples"] == t["exposures"])
        need(0 < t["steps"] <= t["exposures"] <= t["accum"] * t["steps"])
    return dict(
        **counts(rows, "teacher", "correct", "student", "native_right", "kept", "replay"),
        **counts(phases, "steps", "exposures", "wall_ms", "runs"),
        peak_allocated_mib=max(t["peak_allocated"] for t in phases) / 2**20,
    )


def run(reps=4000):
    data = load()
    tables = {k: measure(k, data[k], reps) for k in CASES}
    for r in data["dispatch"]:
        v = data["new"]
        q = v["rows"][r["case"]]
        need(
            q["index"] == r["case"]
            and r["correct"] == (q["gold"] == q["trials"][v["arms"].index(r["arm"])][0])
        )
    return dict(
        **tables,
        **workflows(data),
        manual=library(data["manual"]),
        discovery=catalog(data["discovery"], reps),
        workday=long_form(data["workday"], reps),
        quotes=exact(data["quotes"]),
        training=training(data["training"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    doc = run()
    if args.json:
        print(json.dumps(doc, ensure_ascii=True, allow_nan=False))
    else:
        print("Correct / all. Times in milliseconds, cold rows excluded from four-choice latency.")
        for k in CASES:
            a = doc[k]["all"]
            print(k, a["n"], {m: r["correct"] for m, r in a["arms"].items()})
        for k in [*EXTRA, "workday", "training", "quotes"]:
            print(k, doc[k]["all"] if k == "transfer" else doc[k])
