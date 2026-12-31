"""Pure decision rules only. No environment access and no self-issued labels.

Apply to externally checked, training-split states with verified support only.
The caller must verify the common image/prompt and native student identity.
"""

from __future__ import annotations

from dataclasses import dataclass
from .score import sign
from math import isfinite, exp


def posterior(logits):
    z = list(logits)
    if len(z) != 4 or any(type(v) not in (int, float) or not isfinite(v) for v in z):
        raise ValueError("Four finite legal action logits required")
    a = max(z)
    x = [exp(t - a) for t in z]
    return [v / sum(x) for v in x]


def select(on_policy: bool, target: int, student, teacher, fingerprint: str) -> str | None:
    """The action is 1-indexed. Correctness must NOT come from either network."""
    if on_policy is not True:
        return None
    if type(target) is not int or not 1 <= target <= 4:
        raise ValueError("No external target")
    if (
        not isinstance(fingerprint, str)
        or len(fingerprint) != 64
        or any(t not in "0123456789abcdef" for t in fingerprint)
    ):
        raise ValueError("Missing identity")
    a, b = posterior(student), posterior(teacher)
    k = target - 1
    if b.index(max(b)) != k:
        return None
    right = a.index(max(a)) == k
    if not right and b[k] >= 0.56:
        return "correct_student_error"
    if right and b[k] >= 0.64 and b[k] - a[k] >= 0.08:
        return "low_margin_better_teacher"
    if right and b[k] > 0.92 and a[k] > 0.85 and int(fingerprint[:8], 16) % 13 == 0:
        return "confident_retention"
    return None


@dataclass(frozen=True)
class Comparison:
    fixed: int
    broken: int
    old_wrong: int
    new_wrong: int
    paired_p: float
    eligible: bool


def compare_future(gold, baseline, proposal, *, extra: int, max_p=0.05) -> Comparison:
    """Precommit extra and max_p. Abstention is not success. This is not deployment."""
    cases = list(zip(gold, baseline, proposal, strict=True))
    if type(extra) is not int or extra < 1 or not 0 < max_p <= 0.05 or not cases:
        raise ValueError("Invalid evaluation cohort or promotion rule")
    for y, a, b in cases:
        if any(type(i) is not int or i not in range(5) for i in (y, a, b)) or not y:
            raise ValueError("Invalid proposed action")
    pos = sum(b == y and a != y for y, a, b in cases)
    neg = sum(b != y and a == y for y, a, b in cases)
    old = sum(a not in (y, 0) for y, a, _ in cases)
    new = sum(b not in (y, 0) for y, _, b in cases)
    p = sign(pos, neg)
    return Comparison(pos, neg, old, new, p, p <= max_p and pos >= neg + extra and new <= old)
