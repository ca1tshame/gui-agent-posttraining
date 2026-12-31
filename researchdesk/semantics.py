"""Second-chance retrieval of local, verified recipes; never grants execution rights.
Uses the user's own examples only. It receives no document body or external context.
"""

from __future__ import annotations

from . import skills
from .memory import clean, valid_trace
import re

# Fixed on the original development phrases, not on the follow-up workflows.
LOW, GAP, WINDOW = 0.878, 0.024, 64
BLOCK = re.compile(
    r"仅|只要|单独|不要|忽略|退出|拒绝|回退|重命名|移到|发出|同步到|发一|分享|删掉|启动|卸载|下载|打开链接|转账|网络|粘贴|复制到|移动到|转给|群发|打印|投简历|发布|清空|登录|密码|push|invoke|\bonly\b|\bmove\b|\bcopy\b|download|install|publish|password|https?[:/]",
    re.I,
)


def assess(examples, source, command, *, embed=None):
    rows = list(examples)
    fallback = skills.assess(rows, source, command)
    q = clean(command, 80)
    if skills.CONSTRAINT.search(q) or BLOCK.search(q) or skills.explicit(source, q) is False:
        return dict(fallback, steps=None, reason="new_constraint")
    if fallback["reason"] not in ("no_support", "one_example") or len(rows) < 2:
        return fallback
    rows = rows[:WINDOW]
    if len({t for _, t in rows}) < 2:
        # No negative demonstration to bound the distance of an unfamiliar request.
        return fallback
    # Inject a trusted, local multilingual-E5-small embedder. Do not use a remote service.
    if embed is None:
        return fallback
    import numpy as np

    vec = embed([q] + [p for p, _ in rows], query=True)
    if (
        vec.ndim != 2
        or len(vec) != len(rows) + 1
        or not np.isfinite(vec).all()
        or not np.allclose(np.linalg.norm(vec, axis=1), 1, atol=1e-4)
    ):
        raise ValueError("Expected one finite, unit-length representation per phrase")
    sims = vec[1:] @ vec[0]
    rank = sorted(((round(float(v), 5), t, p) for (p, t), v in zip(rows, sims)), key=lambda a: -a[0])
    winner = rank[0][1]
    eligible = [r for r in rank if r[1] == winner]
    rival = max(r[0] for r in rank if r[1] != winner)
    summary = dict(fallback, method="semantic-v1", rival=rival, reason="semantic_uncertain")
    if len(eligible) < 2 or eligible[1][0] < LOW or eligible[1][0] - rival < GAP:
        return summary
    if fallback["reason"] == "one_example" and fallback["evidence"][0]["steps"] != list(winner):
        return dict(summary, reason="ambiguity")
    if fallback["literal"] and fallback["literal"] != list(winner):
        return dict(summary, reason="requested_apps_differ")
    return dict(
        summary,
        steps=valid_trace(list(winner)),
        support=2,
        reason="semantic_neighbors",
        evidence=[dict(query=p, steps=list(t), similarity=v) for v, t, p in eligible[:2]],
    )


def suggest(memory, source, command, *, embed=None):
    return assess(skills.entries(memory, source), source, command, embed=embed)


def approved(memory, source, command, plan, *, consent=False, embed=None):
    if consent is not True:
        raise PermissionError("请确认所建议的流程")
    current = suggest(memory, source, command, embed=embed)
    if not current["steps"] or current != plan:
        raise ValueError("记忆或用途已改变，请刷新建议。")
    return valid_trace(current["steps"])
