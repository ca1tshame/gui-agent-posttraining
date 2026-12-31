"""Score a chronological stream of confirmed shelves, never labels from the current session.

Use this with your own labels. The module does not scan folders, follow links, or
write decisions. A session is one feedback batch. Expose choices only after scoring.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from .app import predict
from .citations import canonical


def replay(data):
    """Do all scoring, including the static comparator, before exposing session labels."""
    if not isinstance(data, dict) or set(data) - {"confirmed", "titles", "embeddings", "sessions"}:
        raise ValueError("Only confirmed, titles, sessions and optional embeddings are allowed")
    if not isinstance(data.get("sessions"), list) or not data["sessions"]:
        raise ValueError("Please provide chronological feedback sessions")
    fixed = copy.deepcopy(data["confirmed"])
    adaptive = copy.deepcopy(fixed)
    records = []
    past = {k for v in fixed.values() for k in v}
    earlier = {canonical(data["titles"][k]) for k in past}
    for t, session in enumerate(data["sessions"]):
        if not isinstance(session, dict) or not session:
            raise ValueError("Each session must map new IDs to folders")
        ids = list(session)
        if past.intersection(ids) or any(canonical(data["titles"][k]) in earlier for k in ids):
            raise ValueError("Repeated decision or duplicate title")
        if any(label not in fixed for label in session.values()):
            raise ValueError("Use a fixed set of folders for this comparison")

        def forecast(history):
            args = dict(titles=data["titles"], confirmed=history, queries=ids)
            if "embeddings" in data:
                args["embeddings"] = data["embeddings"]
            return predict(args)

        static = forecast(fixed)
        updated = forecast(adaptive) if t else static
        if len(static["retained"]) != len(fixed) or set(static["retained"]) != set(updated["retained"]):
            raise ValueError("Each folder must begin with at least two distinct single-label papers")
        for a, b in zip(static["rows"], updated["rows"], strict=True):
            k = a["item"]
            if b["item"] != k:
                raise ValueError("Decision order changed")
            records.append(
                dict(
                    session=t + 1,
                    item=k,
                    tied=b["tied"],
                    static=a["pred"],
                    adaptive=b["pred"],
                    gold=session[k],
                )
            )
        # The only label update. Never append predictions, or update mid-session.
        for k, shelf in session.items():
            adaptive[shelf].append(k)
            past.add(k)
            earlier.add(canonical(data["titles"][k]))

    def table(rows):
        result = {}
        for m in ("plain", "sparse", "tfidf", "centroid", "neighbor", "learn"):
            old = [r["static"][m] == r["gold"] for r in rows]
            new = [r["adaptive"][m] == r["gold"] for r in rows]
            result[m] = dict(
                start=sum(old),
                updated=sum(new),
                fixed=sum(not a and b for a, b in zip(old, new)),
                hurt=sum(a and not b for a, b in zip(old, new)),
            )
        return dict(n=len(rows), counts=result)

    return dict(
        representation=static["representation"],
        all=table(records),
        ties=table([r for r in records if r["tied"]]),
        retrieval_disagreement=table(
            [r for r in records if r["tied"] and r["adaptive"]["sparse"] != r["adaptive"]["neighbor"]]
        ),
        three_way=table(
            [
                r
                for r in records
                if r["tied"] and len({r["adaptive"][k] for k in ("sparse", "neighbor", "centroid")}) == 3
            ]
        ),
        records=records,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument(
        "--include-rows", action="store_true", help="include local item IDs and feedback in stdout"
    )
    a = p.parse_args()
    try:
        out = replay(json.loads(a.input.read_text(encoding="utf-8-sig")))
    except (OSError, ValueError, KeyError, TypeError) as e:
        p.error(str(e))
    if not a.include_rows:
        del out["records"]
    print(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
