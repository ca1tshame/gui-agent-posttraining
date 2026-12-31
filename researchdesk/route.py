"""Portable lazy decision boundary used by the local reading assistant.
Calls take *no labels or memory records*. Pass callables bound to the
same read-only request + live screenshot; this module never clicks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable
from .memory import need_teacher

Answer = Callable[[], int]
MIN_SUPPORT = 5
MIN_MARGIN = 0.08


@dataclass(frozen=True)
class Choice:
    pick: int
    reason: str
    calls: tuple[str, ...]


def clear(rank):
    values = sorted(rank["scores"])
    return (
        rank["support"] >= MIN_SUPPORT
        and len(values) == 4
        and values[-1] - values[-2] >= MIN_MARGIN
        and rank["tfidf"] in range(1, 5)
    )


def _pick(value):
    if type(value) is not int or value not in range(5):
        raise ValueError("Expected 0 (no decision) or visible index from 1 to 4")
    return value


def route(rank: dict, student: Answer, teacher: Answer | None, *, fast=True) -> Choice:
    """Class-based suggestions. Missing expert or a refusal -> no action.
    Non-fast mode always consults the student; unlike the actual app,
    these callbacks are synchronous and are NOT latency measurements.
    """
    memory = _pick(rank["tfidf"])
    values = list(rank["scores"])
    if type(rank["support"]) is not int or rank["support"] < 0 or len(values) not in (0, 4):
        raise ValueError("Invalid history summary")
    if any(type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1 for p in values):
        raise ValueError("Invalid classifier scores")
    if memory and not rank["support"]:
        raise ValueError("Missing examples")
    if fast and clear(rank):
        if values.index(max(values)) + 1 != memory:
            raise ValueError("Pick does not match maximal score")
        return Choice(memory, "fast_memory", ())
    calls = ()
    if memory or not fast:
        s = _pick(student())
        calls = ("student",)
        if not s:
            return Choice(0, "review", calls)
        if not need_teacher(s, memory):
            return Choice(s, "agree", calls)
    if teacher is None:
        return Choice(0, "review", calls)
    n = _pick(teacher())
    reason = "disagree" if memory else "no_text_support"
    return Choice(n, reason if n else "review", calls + ("teacher",))


def retrieve(sparse: int, dense: int, student: Answer, teacher: Answer | None) -> Choice:
    """Reading-history / first-sentence mode: two independent retrievers, then vision."""
    a, b = _pick(sparse), _pick(dense)
    if a and a == b:
        return Choice(b, "retrieval", ())
    n = _pick(student())
    if n and n == b:
        return Choice(n, "matched", ("student",))
    if not n or not teacher:
        return Choice(0, "review", ("student",))
    n = _pick(teacher())
    return Choice(n, "escalate" if n else "review", ("student", "teacher"))
