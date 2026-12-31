"""Consent-only transfer from earlier personal confirmations.
This is a proposal API; it never dispatches a tool by itself.
"""

from __future__ import annotations
from . import semantics, skills
from .memory import clean, tag, valid_trace
import re

# Additional veto terms, including preference changes, before any inference.
VETO = re.compile(
    r"暂停|终止|停下|停止|重来|算了|算啦|无需|旧的|不用|照旧以外|取消|改[为用成]|禁用|删|替代|考试代|新建账号|分享|传到|链接|重置|重启|关机|安装|系统设置|安排会议|[录记]屏|发出|给.+?发|发给|登录|网盘|贴到|右键|点击|命令|执行|脚本|路径|爬取|合约|签字|确认支付|下载|付款|收款|\\|://|[;&|`]|"
    r"\b(run|execute|post|erase|discard|shell|move|publish|start|stop|halt|abort|message|print|remove|different|download|login|buy|pay|copy|close|reboot|sign|rather|nowhere|rename|forget|ignore|disregard|override)\b",
    re.I,
)


def abstain(rows, why):
    return dict(reason=why, steps=None, support=0, examples=len(rows), history_id=tag(rows), evidence=[])


def suggest(rows, kind, goal, *, embed=None):
    q = clean(goal, 80)
    rows = list(rows)
    if VETO.search(q) or semantics.BLOCK.search(q) or skills.CONSTRAINT.search(q):
        return abstain(rows, "new_constraint")
    if skills.explicit(kind, q) is False:
        return abstain(rows, "requested_apps_differ")
    data = skills.assess(rows, kind, q)
    if data["reason"] not in ("one_example", "no_support"):
        return data
    # Never overturn lexical contradictions or new constraints.
    recent = rows[-64:]
    if len({t for _, t in recent}) < 2:
        return data
    samples = list(dict.fromkeys(recent))
    if embed is None:
        return data
    import numpy as np

    x = embed([q] + [s for s, _ in samples], query=True)
    if (
        x.ndim != 2
        or x.shape[0] != len(samples) + 1
        or not np.isfinite(x).all()
        or not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-4)
    ):
        raise ValueError("Bad local representation")
    scores = sorted(
        ((round(float(d), 5), p, g, skills.similarity(q, g)) for d, (g, p) in zip(x[1:] @ x[0], samples)),
        key=lambda t: -t[0],
    )
    best = scores[0][1]
    eligible = [x for x in scores if x[1] == best]
    rival = max(s for s, p, _, _ in scores if p != best)
    if len(eligible) < 2 or eligible[1][0] < 0.878 or eligible[1][0] - rival < 0.024:
        return dict(data, reason="semantic_uncertain")
    if data["nearest"] and list(best) != data["nearest"] and data["matches"]:
        return dict(data, reason="ambiguity")
    if data["literal"] and list(best) != data["literal"]:
        return dict(data, reason="requested_apps_differ")
    return dict(
        data,
        steps=valid_trace(list(best)),
        support=2,
        reason="semantic_neighbors",
        evidence=[dict(query=g, steps=list(t), similarity=v) for v, t, g, _ in eligible[:2]],
    )


def recommend(mem, kind, goal, *, embed=None):
    return suggest(skills.entries(mem, kind), kind, goal, embed=embed)


def use(mem, kind, goal, plan, *, consent=False, embed=None):
    if consent is not True:
        raise PermissionError("派发前必须明确授权。")
    checked = recommend(mem, kind, goal, embed=embed)
    if checked != plan or not checked["steps"]:
        raise ValueError("候选用途或偏好已改变，请重新确认。")
    return valid_trace(checked["steps"])
