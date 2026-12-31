"""Local-only descriptive audit. Does not write, fit or release a model."""

from __future__ import annotations
import json
from collections import Counter, defaultdict
from . import skills, current, semantics
from .memory import valid_trace


def audit(mem, *, limit=90):
    # Prior window: exact action histories in the same recorded order as live suggestion.
    # A bounded and explainable lexical control (not an estimate of the semantic model).
    rows = mem.list("traces")
    if not 1 <= limit <= 200:
        raise ValueError("lookback")
    counts = {key: Counter() for key in ("explicit", "frozen", "nearest", "growing")}
    tracked = Counter()
    prior = defaultdict(list)
    for idx, (_, q, raw, _) in enumerate(rows):
        actual = valid_trace(json.loads(raw))
        source = actual[0]
        examples = prior[source]
        if idx >= len(rows) - limit and len(examples) >= 4:
            tracked["tasks"] += 1
            tracked["seen"] += int(any(g == q for g, _ in examples))
            if (
                current.VETO.search(q)
                or semantics.BLOCK.search(q)
                or skills.CONSTRAINT.search(q)
                or skills.explicit(source, q) is False
                or len(skills.brief(q)) < 2
            ):
                predictions = dict.fromkeys(counts)
            else:
                live = skills.assess(examples[-64:], source, q)
                predictions = dict(
                    explicit=live["literal"],
                    frozen=skills.assess(examples[:4], source, q)["steps"],
                    nearest=live["nearest"],
                    growing=live["steps"],
                )
            for name, p in predictions.items():
                counts[name]["none" if not p else "hit" if p == actual else "miss"] += 1
            old = predictions["frozen"] == actual
            now = predictions["growing"] == actual
            tracked["fixed"] += int(now and not old)
            tracked["lost"] += int(old and not now)
        examples.append((q, tuple(actual)))
    return dict(confirmed=len(rows), limit=limit, counts=counts, tracked=tracked)


def describe(mem):
    a = audit(mem)
    t = a["tracked"]
    if not t["tasks"]:
        return (
            "还没有足够的同类交付。每种材料至少需要 5 条你确认过的流程，前 4 条用于建立起点。\n\n"
            "记住的流程只保存在本机。忘记后它们会一起退出比较。"
        )
    out = [
        f"回看 {t['tasks']} 次交付，其中 {t['seen']} 次用途原文已有先例。",
        "顺序完全相同 / 不同 / 未建议",
    ]
    for key, label in [
        ("explicit", "只读用途"),
        ("frozen", "最初 4 条"),
        ("nearest", "单条近邻"),
        ("growing", "近期累积"),
    ]:
        v = a["counts"][key]
        out.append(f"{label}　{v['hit']} / {v['miss']} / {v['none']}")
    out.extend(
        [
            "",
            f"与最初相比，多对 {t['fixed']} 次、少对 {t['lost']} 次。",
            "仅回算保留的已确认流程，每次只用此前同类记录；按文字匹配，不含语义模型。"
            "最多回看近 90 次，累积参考近 64 条。结果可能受先前建议影响，不是盲测或成功率。",
        ]
    )
    return "\n".join(out)


# Prospective, optional. Compute predictions WITHOUT the manual answer, hold in RAM
# until after export verification and explicit confirmation. Store no raw request here.
from .memory import tag

SCHEMA = "blind-v1"


def predict(mem, kind, cmd, key, *, embed=None):
    examples = skills.entries(mem, kind)
    # Do not score a repeated object as a new case.
    with mem.open() as db:
        if db.execute("SELECT 1 FROM traces WHERE case_id=?", (key,)).fetchone():
            return None
    now = current.suggest(examples, kind, cmd, embed=embed)
    first = current.suggest(examples[:4], kind, cmd, embed=embed)
    compare = skills.assess(examples, kind, cmd)
    veto = now["reason"] in ("new_constraint", "requested_apps_differ")
    return dict(
        schema=SCHEMA,
        anchor=tag([kind, cmd, key, examples]),
        n=len(examples),
        predictions=dict(
            explicit=None if veto else compare["literal"],
            frozen=first["steps"],
            nearest=None if veto else compare["nearest"],
            growing=now["steps"],
        ),
    )


def setup(db):
    db.execute(
        "CREATE TABLE IF NOT EXISTS skill_scores (seq INTEGER PRIMARY KEY, version TEXT NOT NULL, prior INT NOT NULL, explicit INT NOT NULL, frozen INT NOT NULL, nearest INT NOT NULL, growing INT NOT NULL)"
    )
    # Forgetting a trace changes the reference history, so invalidate *all* dependent estimates.
    db.execute(
        "CREATE TRIGGER IF NOT EXISTS invalidate_scores AFTER DELETE ON traces BEGIN DELETE FROM skill_scores; END"
    )


def record(mem, pred, key, *, consent=False):
    if consent is not True:
        raise PermissionError("未允许记录")
    if not pred or pred["schema"] != SCHEMA:
        return False
    with mem.open() as db:
        setup(db)
        row = db.execute("SELECT seq,goal,trace FROM traces WHERE case_id=?", (key,)).fetchone()
        if not row:
            return False
        seq, cmd, raw = row
        answer = valid_trace(json.loads(raw))
        kind = answer[0]
        prior = db.execute(
            "SELECT goal,trace FROM traces WHERE seq<? ORDER BY seq DESC LIMIT 5000", (seq,)
        ).fetchall()
        earlier = [
            (goal, tuple(p))
            for goal, raw in reversed(prior)
            if (p := valid_trace(json.loads(raw)))[0] == kind
        ]
        if pred["anchor"] != tag([kind, cmd, key, earlier]) or len(earlier) != pred["n"]:
            return False

        def score(label):
            v = pred["predictions"][label]
            return 0 if not v else (1 if answer == v else -1)

        values = tuple(score(t) for t in ("explicit", "frozen", "nearest", "growing"))
        return (
            db.execute(
                "INSERT OR IGNORE INTO skill_scores VALUES (?,?,?,?,?,?,?)",
                (seq, SCHEMA, len(earlier), *values),
            ).rowcount
            == 1
        )


def scores(mem):
    with mem.open() as db:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='skill_scores'"
        ).fetchone():
            return []
        return db.execute(
            "SELECT prior,explicit,frozen,nearest,growing FROM skill_scores JOIN traces USING(seq) WHERE version=? ORDER BY seq",
            (SCHEMA,),
        ).fetchall()


def report(mem):
    data = scores(mem)
    prefix = [f"隐藏建议 · 事先预测 {len(data)} 次"]
    items = [x for x in data if x[0] >= 4]
    if items:
        prefix.extend([f"已有至少 4 条同类记录：{len(items)} 次", "顺序完全相同 / 不同 / 未建议"])
        for name, seq in zip(("只读用途", "最初 4 条", "单条近邻", "近期累积"), list(zip(*items))[1:]):
            prefix.append(f"{name}　{seq.count(1)} / {seq.count(-1)} / {seq.count(0)}")
        prefix.append("仅统计手选、回读后确认的新对象；按操作顺序对照，非随机实验。")
    else:
        prefix.append("在载入新材料前勾选「隐藏建议」，手选交付工具，回读后确认学习。")
    return "\n".join(prefix) + "\n\n文字历史回算（非实测）\n" + describe(mem)
