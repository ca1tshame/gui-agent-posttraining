"""Recompute title-only disagreement controls. No model, download or author details."""

from __future__ import annotations
from pathlib import Path
import hashlib
import json
from .local_research import load, check, paired, validate

DATA = Path(__file__).resolve().parents[1] / "results/filing_repeat.json"
SEAL = "336df463a859ef3fbd900008c53f2065b0a5239cc864208dacabd741b1955d90"
ARM = ("fixed_text", "tfidf", "neighbor", "sparse", "centroid", "static", "learn", "first_batch")
# Each pair contains two initial time slots followed by prospective slot counts.
SPEC = {
    "2024": (13, [43, 64, 50, 41, 49, 42, 40, 37]),
    "2025": (14, [78, 67, 70, 66, 68, 79]),
}


def cohorts():
    blob = DATA.read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(blob).hexdigest() == SEAL, "Filing replication digest mismatch")
    contents = json.loads(blob)
    check(set(contents) == set(SPEC), "Wrong year inventory")
    for y, (k, sizes) in SPEC.items():
        rows = contents[y]
        expected = [slot for slot, n in enumerate(sizes) if slot >= 2 for _ in range(n)]
        check(len(rows) == len(expected), "Incomplete comparison")
        for i, (r, slot) in enumerate(zip(rows, expected), 1):
            check(
                set(r) == {"id", "slot", "pred", "gold", "tied"} and type(r["tied"]) is bool,
                "Invalid fields",
            )
            check(set(r["pred"]) == set(ARM), "Missing methods")
            check(
                type(r["id"]) is int and type(r["slot"]) is int and r["id"] == i and r["slot"] == slot,
                "Wrong position",
            )
            check(
                all(type(v) is int and 0 <= v < k for v in [r["gold"], *r["pred"].values()]),
                "Invalid choice",
            )
            if i == 1:
                check(r["pred"]["first_batch"] == r["pred"]["tfidf"], "Lookahead on first prediction")
    return contents


def subset(r):
    """No labels, fitted model, or performance information in membership."""
    if not r["tied"]:
        return "other"
    p = r["pred"]
    if p["neighbor"] == p["sparse"]:
        return "agree"
    return "three" if p["centroid"] not in [p["neighbor"], p["sparse"]] else "split"


def aggregate(rows):
    def one(data):
        if not data:
            return {"n": 0}
        n = len(data)
        counts = {k: sum(r["pred"][k] == r["gold"] for r in data) for k in data[0]["pred"]}
        comp = {}
        for m in ["fixed_text", "neighbor", "sparse", "centroid", "first_batch"]:
            if m not in counts:
                continue
            changes = [(r["pred"]["tfidf"] == r["gold"]) - (r["pred"][m] == r["gold"]) for r in data]
            comp[m] = paired(n, counts[m], counts["tfidf"], changes.count(1), changes.count(-1))
        return dict(n=n, correct=counts, versus=comp)

    return dict(
        all=one(rows),
        tied=one([r for r in rows if r["tied"]]),
        hard=one([r for r in rows if subset(r) in {"three", "split"}]),
        three=one([r for r in rows if subset(r) == "three"]),
        agree=one([r for r in rows if r["tied"] and r["pred"]["neighbor"] == r["pred"]["tfidf"]]),
        disagree=one([r for r in rows if r["tied"] and r["pred"]["neighbor"] != r["pred"]["tfidf"]]),
    )


def compute():
    older = load()["sequence"]
    validate("sequence", older)
    groups = cohorts()
    return {
        k: aggregate(v)
        for k, v in {"original": older, **groups, "repeat": sum(groups.values(), [])}.items()
    }


def main():
    for k, blocks in compute().items():
        print(k, ":")
        for label in ("tied", "hard", "three"):
            data = blocks[label]
            if not data["n"]:
                print(label, 0)
                continue
            counts = data["correct"]
            versus = data["versus"]
            print(
                f"{label} ({data['n']}): fixed {counts['fixed_text']}, updated {counts['tfidf']}, neighbors {counts['neighbor']}, sparse {counts['sparse']}, centroid {counts['centroid']}"
            )
            for m in ("fixed_text", "neighbor", "first_batch"):
                if m not in versus:
                    continue
                a = versus[m]
                print(f"  vs {m}: +{a['won']}/-{a['lost']} ({a['delta_pp']:+.2f} pp, p={a['p']:.4g})")


if __name__ == "__main__":
    main()
