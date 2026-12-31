"""Transparent, revocable, read-only recipe suggestions. No hidden demo playback.
Only previously executed, verified action NAMES are transferable across cases.
"""

from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
import json, re
from .memory import valid_trace, clean, tag

LABELS = {
    "paper": "选读",
    "manual": "查手册",
    "metric": "实验对比",
    "lesson": "课程",
    "review": "文献组",
    "note": "写 JupyterLab",
    "writer": "生成 ODT + PDF",
    "calc": "核对 Excel",
    "ris": "导出 RIS",
    "verify": "回读核对",
}
TOOLS = {
    "paper": ["ris", "note", "writer"],
    "metric": ["calc", "writer", "note"],
    "manual": ["note", "writer"],
    "lesson": ["writer", "note"],
    "review": ["ris", "writer"],
}


def trace(source, tools):
    if source not in TOOLS:
        raise ValueError("未支持的来源")
    return valid_trace([source, *tools, "verify"])


def label(steps):
    return " → ".join(LABELS[k] for k in valid_trace(steps))


def brief(s):
    return re.sub(r"[\W_]+", "", clean(s, 80).casefold())


def entries(memory, source):
    if source not in TOOLS:
        raise ValueError("source")
    group = []
    for _, goal, v, _ in memory.list("traces"):
        path = tuple(valid_trace(json.loads(v)))
        if path[0] == source:
            group.append((goal, path))
    return group


def explicit(source, command):
    """A no-history comparator, including explicit apps and common synonyms.
    Unsupported and ambiguous actions are abstentions, not inferred authorizations.
    """
    s = clean(command, 80).casefold()
    flags = {
        "ris": r"ris\b|题录|zotero|文献库|参考文献|引文|书目",
        "writer": r"writer|pdf\b|odt\b|文档|文稿|打印|纸质|简报|报告|排版",
        "calc": r"calc|excel|xlsx|ods\b|表格|工作簿|制表|报表",
        "note": r"jupyter|笔记|手账|记一笔|备忘|摘记|日志本|日记|记录本",
    }
    found = []
    for key, rule in flags.items():
        m = re.search(rule, s)
        if m:
            if key not in TOOLS[source]:
                return False
            found.append((m.start(), key))
    return trace(source, [k for _, k in sorted(found)]) if found else None


CONSTRAINT = re.compile(
    r"不|别|撤销|取消|改为|撤回|禁止|删除|付款|发送|投递|提交|上传|分享|只能|而非|换成|转发|覆盖|替换|除外|改成|仅限|邮箱|邮件|简历|支付|购买|微信|发给|短信|跳过|群聊|上交|erase|\bno\b|\bnot\b|don['’]?t|without|except|transfer|send|upload|share|submit|delete|cancel|remove|overwrite|instead|exclude|post\b|e-?mail|replace|skip\b",
    re.I,
)


def simple(source, command):
    q = clean(command, 80)
    return None if CONSTRAINT.search(q) else (explicit(source, q) or None)


def features(s):
    q = brief(s)
    return set(q[i : i + n] for n in (2, 3) for i in range(len(q) + 1 - n))


def similarity(a, b):
    if a == b:
        return 1.0
    x, y = features(a), features(b)
    dice = 2 * len(x & y) / max(1, len(x) + len(y))
    seq = SequenceMatcher(None, brief(a), brief(b), autojunk=False).ratio()
    return (dice + seq) / 2


def assess(rows, source, query):
    q = clean(query, 80)
    if len(brief(q)) < 2:
        raise ValueError("用途过短")
    if any(p[0] != source for _, p in rows):
        raise ValueError("mixed sources")
    for g, steps in rows:
        clean(g, 80)
        valid_trace(list(steps))
    ranked = sorted(((similarity(q, g), p, g) for g, p in rows), key=lambda x: -x[0])
    literal = simple(source, q)
    outcome = dict(
        steps=None,
        reason="no_support",
        support=0,
        examples=len(rows),
        literal=literal,
        nearest=None,
        history_id=tag(rows),
        evidence=[],
        matches=0,
    )
    if not ranked:
        return outcome
    high = ranked[0][0]
    top = {p for score, p, _ in ranked if score == high}
    if len(top) == 1 and high > 0:
        outcome["nearest"] = list(next(iter(top)))
    # Exact preference overrides generalization. Do NOT resolve conflicts using older near matches.
    exact = [r for r in ranked if r[0] == 1]
    eligible = exact or [r for r in ranked if r[0] >= 0.36 and r[0] >= high - 0.32]
    counts = Counter(p for _, p, _ in eligible)
    if not eligible:
        return outcome
    best, n = counts.most_common(1)[0]
    outcome.update(
        support=n,
        matches=len(eligible),
        evidence=[dict(query=g, steps=list(p), similarity=round(c, 4)) for c, p, g in eligible[:4]],
    )
    if len(counts) > 1:
        return dict(outcome, reason="ambiguity")
    if n < 2 or 3 * n < 2 * len(eligible):
        return dict(outcome, reason="ambiguity" if len(counts) > 1 else "one_example")
    if literal and list(best[1:-1]) != literal[1:-1]:
        return dict(outcome, reason="requested_apps_differ")
    if CONSTRAINT.search(q) or explicit(source, q) is False:
        return dict(outcome, reason="new_constraint")
    return dict(outcome, steps=list(best), reason="verified_repeat" if exact else "corroborated")


def suggest(memory, source, command):
    return assess(entries(memory, source), source, command)


def approved(memory, source, command, plan, *, consent=False):
    if consent is not True:
        raise PermissionError("需要明确确认执行")
    current = suggest(memory, source, command)
    if not current["steps"] or plan != current:
        raise ValueError("已撤回、存在歧义或历史已变化。请重新确认。")
    return valid_trace(current["steps"])
