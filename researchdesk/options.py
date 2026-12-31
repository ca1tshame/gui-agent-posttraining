"""Non-authorizing draft layer. Views do NOT become approved recipes.
A prior action order may be displayed; only interactive confirmation can adopt it.
"""

from __future__ import annotations
import re
from . import current, skills, semantics
from .memory import clean, tag, valid_trace

MORE = re.compile(
    r"改一下|另外|这次想|重做|转交|发到|帮我发|帮我寄|递交|报销|付款|换|替我|自动|附上|加密|隐私|外发|仅|发信|密码|转存|同步到|签到|加好友|代我|\b(never|instead|different|additional|other|drop|transfer|automatically|attach|encrypt|sign|enrol|pay|reply|submit|cancel|forward|email|invite)\b",
    re.I,
)


def proposal(rows, kind, text, *, embed=None):
    cmd = clean(text, 80)
    rows = list(rows)

    def none(reason):
        return dict(level="none", draft=None, demo=None, reason=reason, history=tag(rows), steps=None)

    if (
        len(skills.brief(cmd)) < 2
        or MORE.search(cmd)
        or current.VETO.search(cmd)
        or semantics.BLOCK.search(cmd)
        or skills.CONSTRAINT.search(cmd)
    ):
        return none("constraint")
    plan = current.suggest(rows, kind, cmd, embed=embed)
    if plan["steps"]:
        return dict(
            level="supported",
            draft=None,
            demo=None,
            reason=plan["reason"],
            history=tag(rows),
            steps=plan["steps"],
        )
    if plan["reason"] not in ("semantic_uncertain", "no_support", "one_example"):
        return none(plan["reason"])
    # Never add new tools to explicit requests, guess operations, or resolve conflicting histories.
    if skills.explicit(kind, cmd) is not None:
        return none("explicit")
    recent = list(dict.fromkeys(rows[-64:]))
    if len(recent) < 3 or len(set(t for g, t in recent)) < 2:
        return none("insufficient")
    ranked = sorted([(skills.similarity(g, cmd), g, t) for g, t in recent], key=lambda v: -v[0])
    top, g, path = ranked[0]
    rival = max(s for s, _, p in ranked if p != path)
    if top < 0.105 or top - rival < 0.045 or sum(p == path for _, p in recent) < 2:
        return none("ambiguous")
    # Not a confidence. This is a UI hint with provenance, subject to review even in batch.
    return dict(
        level="view",
        draft=valid_trace(list(path)),
        demo=g,
        reason="surface_neighbor",
        history=tag(rows),
        steps=None,
    )


def view(mem, kind, text, *, embed=None):
    return proposal(skills.entries(mem, kind), kind, text, embed=embed)


def check(mem, kind, text, plan, *, confirmed=False, embed=None):
    if confirmed is not True:
        raise PermissionError("预览不是写入授权。")
    latest = view(mem, kind, text, embed=embed)
    if latest != plan or latest["level"] != "view" or latest["steps"] is not None:
        raise ValueError("用途或记忆已改变，请重新查阅。")
    return valid_trace(latest["draft"])
