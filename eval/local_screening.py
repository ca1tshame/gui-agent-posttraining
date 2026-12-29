"""Recompute locally exported anonymous screening results, including non-improvements.

Install the desk extra for NumPy. No publication, title, or user data are loaded.
The three seed repeats form one unit of evidence per review; never pool decisions for CIs.
"""

from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "results" / "screening"
MANIFEST = "494af1e2b50a92d275fd11a93cc4b6f9cc7f30607a05f3f3fac55397cf06d2cc"
TOTALS = {
    "computing": (13, 6371, 184, 13),
    "confirmation": (44, 22500, 1087, 29),
    "abstracts": (12, 35306, 683, 12),
}
PRIMARY = "bm_history fixed_seed_bm frozen_linear keywords linear random rocchio tf_nearest".split()
LABELS = "keywords bm_history linear fixed".split()
SHARED = "keywords bm_history bm_nearest rocchio tf_nearest fusion frozen_linear fixed_seed_bm mix linear".split()
TWOVIEW = [
    p + "_" + v
    for p in ["title", "full"]
    for v in "keywords bm_history bm_nearest nearest rocchio mixed fusion frozen linear".split()
]
COLD = [p + "_" + v for p in ["title", "full"] for v in "keywords bm_history mixed fusion linear".split()]


def check(test, hint):
    if not test:
        raise ValueError(hint)


def load(root=DATA):
    def get(path, sha):
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        check(hashlib.sha256(raw).hexdigest() == sha, "digest mismatch: " + path.name)
        return json.loads(raw)

    files = get(root / "manifest.json", MANIFEST)
    check(set(files) == {k + ".json" for k in TOTALS}, "cohort list")
    return {k: get(root / (k + ".json"), files[k + ".json"]) for k in TOTALS}


def within(x, n):
    return type(x) is int and 0 <= x <= n


def paired(samples):
    arr = np.asarray(samples, dtype=np.float64)
    n = len(arr)
    check(1 <= n <= 1000 and np.all(np.isfinite(arr)), "paired input")
    value = arr.mean()
    if n <= 16:
        bits = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
        p = float(np.mean(np.abs(((1 - 2 * bits) @ arr) / n) >= abs(value) - 1.0e-12))
        rng = np.random.default_rng(5391)
    else:
        rng = np.random.default_rng(74154)
        count = 0
        for _ in range(100):
            signs = 2 * rng.integers(0, 2, (1000, n), dtype=np.int8) - 1
            count += int(np.sum(np.abs((signs * arr).mean(axis=1)) >= abs(value) - 1.0e-12))
        p = (1 + count) / 100001
    ci = 100 * np.percentile(rng.choice(arr, (10000, n)).mean(axis=1), [2.5, 97.5])
    return dict(
        n=n,
        pp=100 * float(value),
        p=p,
        ci=ci.tolist(),
        won=int(np.sum(arr > 1.0e-12)),
        lost=int(np.sum(arr < -1.0e-12)),
        tied=int(np.sum(abs(arr) <= 1.0e-12)),
    )


def ballots(rows):
    yes = {k: 0 for k in LABELS}
    seen = 0
    for r in rows:
        t = r["top"]
        n = t["n"]
        check(within(n, round(0.1 * r["n"])), "masked rounds")
        for field in ("yes", "lost", "gained", "identical"):
            check(
                set(t[field]) == set(LABELS) and all(within(x, n) for x in t[field].values()),
                "masked counts",
            )
        for k in LABELS:
            w, lost, c = t["gained"][k], t["lost"][k], t["yes"][k]
            check(
                w <= n - c
                and lost <= c
                and c + w - lost == t["yes"]["linear"]
                and t["identical"][k] <= n - w - lost,
                "paired votes",
            )
            yes[k] += c
        seen += n
    return dict(rounds=seen, yes=yes)


def measures(rows, section, methods, contrasts):
    denoms = []
    data = []
    hits = []
    total = 0
    for row in rows:
        cold = section in {"cold", "each"}
        p = row["positives"] - int(not cold)
        n = row["n"] - 2 * int(not cold)
        cap = round(0.1 * n)
        if section in {"common", "tail"}:
            cap -= round(0.05 * n)
        sample = row[section]
        check(set(sample) == set(methods), "methods")
        sums = {}
        for key, v in sample.items():
            if cold:
                v = [v]
            check(isinstance(v, list) and len(v) == (1 if cold else 3), "number of repeats")
            for j, x in enumerate(v):
                limit = min(p, cap)
                if section == "tail":
                    left = row["left"][j]
                    extra = row["remaining"][j]
                    check(within(left, n) and within(extra, min(p, left)), "tail size")
                    limit = min(limit, extra)
                check(within(x, limit), "hit count")
            sums[key] = sum(v) / len(v)
        hits.append(sums)
        denoms.append(p)
        total += cap
        data.append({k: x / p for k, x in sums.items()})

    def tests(cohort):
        return {a + ">" + b: paired([rec[b] - rec[a] for rec in cohort]) for a, b in contrasts}

    def mean(seq):
        return {k: float(np.mean([s[k] for s in seq])) for k in methods}

    origins = defaultdict(list)
    for r, d in zip(rows, data, strict=True):
        origins[r["origin"]].append(d)
    clustered = [mean(g) for g in origins.values()]
    out = dict(
        reviews=len(rows),
        origins=len(origins),
        budget=total,
        denominator=sum(denoms),
        macro=mean(data),
        hits={k: sum(t[k] for t in hits) for k in methods},
        comparisons=tests(data),
    )
    if len(origins) != len(rows):
        out.update(collapsed=mean(clustered), by_source=tests(clustered))
    return out


def calculate(groups):
    check(set(groups) == set(TOTALS), "datasets")
    old = set()
    out = {}
    for name, totals in TOTALS.items():
        rows = groups[name]
        for r in rows:
            check(
                within(r["n"], 30000)
                and 12 <= r["n"]
                and within(r["positives"], r["n"] - 2)
                and r["positives"] >= 2,
                "row sizes",
            )
            check(within(r["origin"], 100) and r["origin"] > 0, "group id")
        ids = {r["origin"] for r in rows}
        check(
            (len(rows), sum(r["n"] for r in rows), sum(r["positives"] for r in rows), len(ids)) == totals,
            "cohort sizes",
        )
        if name == "abstracts":
            check(not old & ids, "shared earlier origin")
        old.update(ids)
        compare = [("frozen_linear", "linear"), ("bm_history", "linear"), ("fixed_seed_bm", "bm_history")]
        if name != "abstracts":
            out[name + "/seeded"] = measures(rows, "primary", PRIMARY, compare)
        if name == "computing":
            out[name + "/masked"] = ballots(rows)
            out[name + "/sequential"] = measures(
                rows,
                "each",
                ["keywords", "bm_history", "linear"],
                [("keywords", "bm_history"), ("keywords", "linear"), ("bm_history", "linear")],
            )
        else:
            deep = [
                ("full_fusion", "full_linear"),
                ("title_fusion", "full_fusion"),
                ("title_linear", "full_linear"),
                ("full_fusion", "full_mixed"),
                ("full_bm_history", "full_linear"),
            ]
            if name == "abstracts":
                out[name + "/cold"] = measures(rows, "cold", COLD, deep)
            for section in ("common", "tail"):
                more = (
                    deep + [("full_frozen", "full_linear"), ("title_frozen", "title_linear")]
                    if name == "abstracts"
                    else compare + [("fusion", "linear"), ("fusion", "mix")]
                )
                out[name + "/" + section] = measures(
                    rows, section, TWOVIEW if name == "abstracts" else SHARED, more
                )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    stats = calculate(load())
    if args.json:
        print(json.dumps(stats, indent=2, allow_nan=False))
        return
    for name, s in stats.items():
        print(name)
        if "macro" not in s:
            print(s)
            continue
        print(f"  reviews={s['reviews']} paired budget={s['budget']}; macro average (%):")
        print("  " + "  ".join(f"{k}={v * 100:.2f}" for k, v in s["macro"].items()))
        for k, v in s["comparisons"].items():
            print(f"  {k} (second minus first) {v['pp']:+.2f} pp  p={v['p']:.5g}")
    print(
        "Screening aggregates and anonymous grouping counts verified; review rows are not raw selections."
    )


if __name__ == "__main__":
    main()
