"""Recompute reduced next-step trials; never grant access to a desktop or a user session."""

import json
from pathlib import Path

from researchdesk.habits import Habits

DATA = Path(__file__).resolve().parents[1] / "results" / "confirmed_workflows.json"

# The first study uses a fresh project. The next three are fresh processes
# in a second project; they share only prior positively reviewed examples.
# These are approval boundaries, not assumed immediate feedback.
CUTOFFS = {
    "reading": (0, 0, 0, 0, 4, 4, 4, 4),
    "rows": (0, 0, 0, 0),
    "notes": (4, 5, 5, 7),
    "exception": (8, 9, 10, 10),
}


def summarise(dataset):
    if dataset.get("version") != 1 or dataset.get("origin") != "controlled-app-trials":
        raise ValueError("not the controlled study")
    sessions = dataset["sessions"]
    if [s["series"] for s in sessions] != list(CUTOFFS):
        raise ValueError("session mix-up")
    result = {}
    live = Habits()
    for block in sessions:
        name = block["series"]
        rows = block["rows"]
        if name in ("reading", "rows"):
            live = Habits()
        if (
            set(block) != {"series", "rows", "totals"}
            or tuple(r["after"] for r in rows) != CUTOFFS[name]
        ):
            raise ValueError("approval timeline mismatch")
        fixed = live.freeze()
        pending = []
        count = {k: [0, 0, 0] for k in ("stable", "fixed", "latest")}

        def flush():
            for example in pending:
                live.confirm(len(live), example, approved=True)
            pending.clear()

        for row in rows:
            if set(row) != {"after", "observed", "forecast"} or type(row["after"]) is not int:
                raise ValueError("unexpected per-trial fields")
            if row["after"] != len(live):
                flush()
            if row["after"] != len(live):
                raise ValueError("unavailable future feedback")
            seq = row["observed"]
            if len(seq) != (4 if name == "reading" else 3) or len(row["forecast"]) != len(seq) - 1:
                raise ValueError("invalid trace length")
            for i, outcome in enumerate(seq[1:], 1):
                choice = live.predict(seq[:i])
                if choice.stable != row["forecast"][i - 1]:
                    raise ValueError("recorded pre-action forecast disagrees")
                methods = {
                    "stable": choice.stable,
                    "fixed": fixed.predict(seq[:i]).stable,
                    "latest": choice.latest,
                }
                for method, answer in methods.items():
                    count[method][2 if answer is None else int(answer != outcome)] += 1
            pending.append(seq)
        flush()
        if block["totals"] != count:
            raise ValueError("online/recomputed score mismatch")
        result[name] = count
    return result


if __name__ == "__main__":
    print("Counts per method: [correct, wrong, abstain]")
    print(json.dumps(summarise(json.loads(DATA.read_text("utf-8"))), indent=2))
