"""Portable next-step memory for already reduced workflow examples.

No sensors, personal data, persistence, automatic actions, network or model calls.
The caller owns segmentation, positive approval and one stable result slot per
project. The public experiment uses invented integer slots and a small alphabet.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass


VOCAB = frozenset(
    {
        "manual",
        "paper",
        "browser",
        "pick-table",
        "pick-reference",
        "pick-log",
        "open-note",
        "open-text",
        "open-source",
        "open-table",
        "save-note",
        "save-text",
        "save-source",
        "save-table",
        "change-note",
        "change-text",
        "change-source",
        "rename-table",
    }
)
OUTPUTS = frozenset(s for s in VOCAB if s.startswith(("save-", "change-", "rename-")))


def _steps(seq):
    if (
        not isinstance(seq, (list, tuple))
        or not 1 <= len(seq) <= 14
        or any(type(token) is not str or token not in VOCAB for token in seq)
    ):
        raise ValueError("expected a short sequence of abstract step labels")
    return tuple(seq)


def _slot(key):
    if type(key) is not int or not 0 <= key < 1000:
        raise ValueError("use a bounded integer within this study")
    return key


def _contexts(seq):
    for j in range(max(0, len(seq) - 5), len(seq)):
        yield seq[j:]


@dataclass(frozen=True)
class Guess:
    stable: str | None
    latest: str | None


class Habits:
    """One instance per project. Read-only forecasts. Forget by rebuilding votes."""

    def __init__(self):
        self._examples = {}
        self._votes = {}
        self._last = {}

    def __len__(self):
        return len(self._examples)

    def freeze(self):
        other = Habits()
        other._examples = self._examples.copy()
        other._build()
        return other

    def confirm(self, slot, sequence, *, approved=False, replace=False):
        if approved is not True:
            raise PermissionError("explicit confirmation required")
        slot = _slot(slot)
        seq = _steps(sequence)
        if len(set(seq)) < 2 or seq[-1] not in OUTPUTS:
            raise ValueError("no work product")
        if len(seq) == 2 and seq[0].startswith("open-") and seq[1] == "save-" + seq[0][5:]:
            raise ValueError("bare open and save")
        if slot in self._examples:
            if self._examples[slot] == seq:
                return False
            if replace is not True:
                raise ValueError("review replacement separately")
            del self._examples[slot]
        self._examples[slot] = seq
        self._build()
        return True

    def forget(self, slot):
        if self._examples.pop(_slot(slot), None) is None:
            return False
        self._build()
        return True

    def _build(self):
        self._votes.clear()
        self._last.clear()
        for seq in self._examples.values():
            unique = defaultdict(set)
            for i in range(1, len(seq) + 1):
                step = seq[i] if i < len(seq) else None
                for context in _contexts(seq[:i]):
                    unique[context].add(step)
                    self._last[context] = step
            for context, values in unique.items():
                # Within-example ambiguity counts as one abstaining vote.
                vote = next(iter(values)) if len(values) == 1 else None
                self._votes[context] = (*self._votes.get(context, ())[-3:], vote)

    def predict(self, prefix):
        p = _steps(prefix)
        for context in _contexts(p):
            if context not in self._votes:
                continue
            recent = self._votes[context]
            step, n = Counter(recent).most_common(1)[0]
            if (
                step is None
                or step == p[-1]
                or n < 2
                or 4 * n < 3 * len(recent)
                or recent[-2:] != (step, step)
            ):
                step = None  # never back off from a contradictory longer match
            return Guess(step, self._last[context])
        return Guess(None, None)
