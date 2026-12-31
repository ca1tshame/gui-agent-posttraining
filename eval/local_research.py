"""Validate exported counts and replay paired evaluations (no packages, network or inference).
ICLR results are task-level decisions. Citation results are aggregate cross-tables only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "results" / "local_research"
SEAL = "e6d222aa19724223364a1159c2d41cc5e339445063d5727ba22f660328f47ea1"
SETS = {"papers": 240, "transfer": 153, "retrieval": 36, "filing": 1086, "sequence": 888}
TOTALS = {"citation_totals", "latency_ms", "audit_totals"}
CONTRASTS = {
    "papers": ["base>opd01", "opd01>read01s", "opd01>read01o", "tfidf>read01o", "base>owl4"],
    "transfer": ["forced>history_gated", "history32>history334", "tfidf>history_gated", "tfidf>owl4"],
    "filing": ["bm12>learn12", "tfidf12>learn12", "centroid12>learn12"],
    "sequence": ["static>learn", "fixed_text>tfidf", "wrong_feedback>learn", "sparse>learn"],
    "retrieval": ["hybrid>personal", "other_shelf>personal", "bm25>personal"],
}


def check(value, why):
    if not value:
        raise ValueError(why)


def exact(won, lost):
    """Two-sided paired exact binomial p-value. Uses big integers before dividing."""
    check(all(type(t) is int and t >= 0 for t in (won, lost)), "invalid discordance")
    n = won + lost
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(min(won, lost) + 1)) / (1 << n))


def paired(n, a, b, won, lost):
    check(all(type(i) is int and 0 <= i <= n for i in (a, b, won, lost)) and n > 0, "count out of range")
    check(b - a == won - lost and lost <= a and won <= n - a, "inconsistent paired margins")
    return dict(won=won, lost=lost, delta_pp=100 * (b - a) / n, p=exact(won, lost))


def load(root=DATA):
    def read(item, sha):
        raw = (root / item).read_bytes().replace(b"\r\n", b"\n")
        check(hashlib.sha256(raw).hexdigest() == sha, "wrong digest: " + item)
        return json.loads(raw)

    manifest = read("manifest.json", SEAL)
    check(set(manifest) == {k + ".json" for k in set(SETS) | TOTALS}, "incorrect inventory")
    return {k[:-5]: read(k, v) for k, v in manifest.items()}


def validate(name, rows):
    n = SETS[name]
    check(
        len(rows) == n and [i["id"] for i in rows] == list(range(1, n + 1)), name + ": missing/repeated IDs"
    )
    key = "ranks" if name == "retrieval" else "pred"
    arms = rows[0][key].keys()
    for row in rows:
        check(type(row["id"]) is int and type(row["track"]) is int, "invalid group")
        scores = row[key]
        check(scores.keys() == arms and all(type(v) is int for v in scores.values()), "unpaired arms")
        if key == "ranks":
            check(all(1 <= v <= 11425 for v in scores.values()), "rank out of range")
            continue
        if name in {"filing", "sequence"}:
            check(type(row["tied"]) is bool and row["track"] == row["gold"], "invalid stratum")
        if name == "filing":
            check(
                len(set(row["learn_top3"])) == 3 and row["learn_top3"][0] == scores["learn12"],
                "invalid top3",
            )
            check(all(type(v) is int and 1 <= v <= 29 for v in row["learn_top3"]), "invalid shelf")
        if name == "sequence":
            check(row["session"] in range(2, 6), "wrong session")
        valid = {"filing": range(1, 30), "sequence": range(14)}.get(name, range(1, 5))
        check(type(row["gold"]) is int and row["gold"] in valid, "bad gold")
        check(all(v in valid or (m == "lexical" and v == 0) for m, v in scores.items()), "bad decision")
    if name == "sequence":
        sessions = [r["session"] for r in rows]
        check(sessions == sorted(sessions) and len(set(sessions)) == 4, "wrong chronology")


def summarize(name, rows, k=1):
    if name == "retrieval":
        hit = [{a: v <= k for a, v in row["ranks"].items()} for row in rows]
    else:
        hit = [{a: v == row["gold"] for a, v in row["pred"].items()} for row in rows]
    counts = {a: sum(r[a] for r in hit) for a in hit[0]}
    pairs = {}
    for contrast in CONTRASTS[name]:
        a, b = contrast.split(">")
        diff = [int(r[b]) - int(r[a]) for r in hit]
        pairs[contrast] = paired(len(rows), counts[a], counts[b], diff.count(1), diff.count(-1))
    if name == "filing":
        counts["learn12_top3"] = sum(r["gold"] in r["learn_top3"] for r in rows)
    return dict(n=len(rows), counts=counts, pairs=pairs)


def calculate(data):
    out = {}
    for k in SETS:
        rows = data[k]
        validate(k, rows)
        if k == "retrieval":
            for cutoff in (1, 5):
                out[f"retrieval@{cutoff}"] = summarize(k, rows, cutoff)
        else:
            tied = [r for r in rows if r.get("tied", r["pred"].get("lexical") == 0)]
            out[k] = summarize(k, rows)
            out[k + "/ties"] = summarize(k, tied)
    for k, d in data["citation_totals"].items():
        n = d["n"]
        counts = d["counts"]
        check(all(type(v) is int and 0 <= v <= n for v in counts.values()), "citation counts")
        pairs = {}
        for ab, values in d["pairs"].items():
            a, b = ab.split(">")
            pairs[ab] = paired(n, counts[a], counts[b], **values)
        out["citation/" + k] = dict(n=n, counts=counts, pairs=pairs)
    aux = data["audit_totals"]
    check(
        sum(aux["screen_clicks"].values()) == 3360 and set(aux["ocr_clicks"].values()) == {560},
        "incomplete execution",
    )
    check(aux["disjoint"]["remaining_shared"] == 0, "purge failed")
    for series, measurements in data["latency_ms"].items():
        n = 240 if series == "papers" else 560
        for per_arm in measurements.values():
            for q in per_arm.values():
                check(q["n"] == n and 0 < q["p50"] <= q["p95"] and q["mean"] > 0, "timing mismatch")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    data = load()
    out = calculate(data)
    if args.json:
        print(
            json.dumps(
                dict(tables=out, latency_ms=data["latency_ms"], audit=data["audit_totals"]), indent=2
            )
        )
        return
    for k, row in out.items():
        print(k, "n=" + str(row["n"]), " ".join(f"{a}:{n}" for a, n in row["counts"].items()))
        for name, r in row["pairs"].items():
            print(f"  {name:<27} +{r['won']} -{r['lost']}  {r['delta_pp']:+.2f} pp  p={r['p']:.4g}")
    print("PASS: hashes, task rows, aggregate margins and paired counts. Not a new GUI run.")


if __name__ == "__main__":
    main()
