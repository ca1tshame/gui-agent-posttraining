"""Read-only recomputation of anonymous future-priority and residual-queue evidence.
Two diagnostics on the same reviews. Do not conflate precision with coverage.
"""

from __future__ import annotations
import argparse
from collections import defaultdict, Counter
import hashlib
import json
from .local_screening import DATA, paired, check, within

SHA = "bdb3acb98dc4bba65ed42ea5700aa34817a0a36da949f51f90f5edd99aaf1d3f"
ARMS = ("keywords", "bm_history", "fusion", "fixed", "linear")
VOTING = ARMS[1:]


def load(folder=DATA):
    b = (folder / "transfer.json").read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(b).hexdigest() == SHA, "unexpected transfer evidence")
    return json.loads(b)


def summary(data, arms):
    budget = sum(k for g, k, d in data)
    groups = defaultdict(list)
    for src, k, d in data:
        check(set(d) == set(arms) and all(within(y, k) for y in d.values()), "invalid hit count")
        groups[src].append({m: y / k for m, y in d.items()})
    out = dict(
        reviews=len(data),
        origins=len(groups),
        budget=budget,
        hits={m: sum(d[m] for g, k, d in data) for m in arms},
        precision={m: sum(d[m] / k for g, k, d in data) / len(data) for m in arms},
    )
    for control in ("fusion", "fixed", "bm_history"):
        arrays = [[x["linear"] - x[control] for x in cluster] for cluster in groups.values()]
        out["vs_" + control] = dict(
            macro=paired([(d["linear"] - d[control]) / k for _, k, d in data]),
            source=paired([sum(a) / len(a) for a in arrays]),
        )
    return out


def calculate(rows):
    check(
        len(rows) == 69
        and all(within(t["source"], 52) for t in rows)
        and len({t["source"] for t in rows}) == 53,
        "wrong review universe",
    )
    common, tail, live = [], [], []
    skipped = Counter()
    fed = judged = 0
    for r in rows:
        g, n, k, p, h, a, left = [
            r[z] for z in ("source", "n", "length", "positive", "history", "labels", "left")
        ]
        check(
            within(n, 3500)
            and n >= 12
            and within(k, n)
            and k == round(n * 0.1)
            and within(p, n)
            and within(left, p),
            "review size",
        )
        check(
            within(h, 3500 - n)
            and h > 0
            and within(a, h)
            and within(r["fit"], 1)
            and within(r["before"], r["fit"]),
            "history size",
        )
        check(r["fit"] == int(0 < a < h), "unfitted classifier")
        for phase, table, limit in [("common", common, p), ("hard", tail, left)]:
            d = r[phase]
            check(all(within(y, min(k, limit)) for y in d.values()), "impossible hit count")
            if not r["fit"]:
                check(d["linear"] == d["keywords"], "missing fallback")
            if not r["before"]:
                check(d["fixed"] == d["keywords"], "missing fixed fallback")
            table.append((g, k, d))
        check(max(r["common"][m] for m in ARMS[:3]) <= p - left, "impossible removal")
        b = r["votes"]
        check(within(r["warm"], 3500), "invalid warmup")
        fed += r["warm"]
        if isinstance(b, str):
            skipped[b] += 1
            continue
        check(
            within(b["steps"], 8) and b["steps"] == 8 and within(b["reads"], 32) and b["reads"] >= 8,
            "invalid ballot size",
        )
        judged += b["reads"]
        live.append((g, b["steps"], b["hits"]))
    totals = {
        j: sum(r[j] for r in rows) for j in ("n", "positive", "labels", "history", "fit", "before", "left")
    }
    check(tuple(totals.values()) == (15907, 571, 266, 4825, 60, 54, 274), "temporal population")
    check(skipped == {"no_positive": 9, "size": 2} and (fed, judged) == (2511, 1599), "replay population")
    return dict(
        future=totals,
        skipped=dict(skipped),
        warm=fed,
        read=judged,
        common=summary(common, ARMS),
        residual=summary(tail, ARMS),
        ballots=summary(live, VOTING),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    d = calculate(load())
    if parser.parse_args().json:
        print(json.dumps(d, indent=2, allow_nan=False))
    else:
        for name in ("common", "residual", "ballots"):
            r = d[name]
            m = r["vs_fusion"]["macro"]
            print(
                f"{name} ({r['reviews']} reviews) macro precision: "
                + ", ".join(f"{k}={v:.2%}" for k, v in r["precision"].items())
            )
            print(f"  refit minus fusion: {m['pp']:+.2f} pp, p={m['p']:.3f}")


if __name__ == "__main__":
    main()
