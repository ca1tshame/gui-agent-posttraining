"""Exercise access boundaries and paired evidence without opening applications."""

import pytest
from researchdesk import route, skills, semantics, continual, current
from researchdesk.memory import Memory, tag, Example
from eval import local_routing


def unexpected():
    raise AssertionError("unneeded inference")


def test_routes():
    high = dict(scores=[0.2, 0.41, 0.18, 0.21], support=5, tfidf=2)
    assert route.route(high, unexpected, unexpected).calls == ()
    low = dict(high, support=4)
    assert route.route(low, lambda: 2, unexpected).calls == ("student",)
    assert route.route(low, lambda: 1, lambda: 3).pick == 3
    assert route.route(low, lambda: 1, None).pick == 0
    assert route.route(dict(tfidf=0, scores=[], support=0), unexpected, lambda: 4).calls == ("teacher",)
    with pytest.raises(ValueError):
        route.route(dict(high, tfidf=1), unexpected, unexpected)
    with pytest.raises(ValueError):
        route.route(dict(high, scores=[0.2, 0.2, 0.2, float("inf")]), unexpected, unexpected)
    assert route.retrieve(3, 3, unexpected, unexpected).pick == 3
    assert route.retrieve(3, 1, lambda: 1, unexpected).calls == ("student",)
    assert route.retrieve(3, 1, lambda: 2, lambda: 3).pick == 3


def test_revoke(tmp_path):
    path = tmp_path / "temp.sqlite"
    mem = Memory(path)
    with pytest.raises(PermissionError):
        mem.confirm("A", "First", tx="a")
    assert mem.confirm("A", "First", tx="a", consent=True)
    assert not mem.confirm("A", "First", tx="a", consent=True)
    with pytest.raises(ValueError):
        mem.confirm("B", "First", tx="b", consent=True)
    mem.confirm("B", "First", tx="b", correct=True, consent=True)
    assert Memory(path).history() == [Example("B", "First")]
    with pytest.raises(ValueError):
        Memory(path, research=True)
    mem.forget(mem.list()[0][0], consent=True)
    assert Memory(path).history() == []


def test_recheck_on_write(tmp_path):
    mem = Memory(tmp_path / "temp.sqlite")
    demo = skills.trace("paper", ["ris", "writer"])
    for k in range(2):
        mem.record("preparation", tag(k), demo, consent=True)
    plan = semantics.suggest(mem, "paper", "preparation")
    assert plan["steps"] == demo
    with pytest.raises(PermissionError):
        semantics.approved(mem, "paper", "preparation", plan)
    assert not semantics.suggest(mem, "paper", "only preparation")["steps"]
    mem.forget(mem.list("traces")[0][0], table="traces", consent=True)
    with pytest.raises(ValueError):
        semantics.approved(mem, "paper", "preparation", plan, consent=True)
    with pytest.raises(ValueError):
        skills.trace("metric", ["ris"])


def test_update():
    yes, no = [8, 0, 0, 0], [0, 8, 0, 0]
    assert continual.select(False, 1, no, yes, tag(4)) is None
    assert continual.select(True, 1, no, no, tag(4)) is None
    assert continual.select(True, 1, no, yes, tag(4)) == "correct_student_error"
    assert not continual.compare_future([1] * 8, [2, 1] * 4, [1] * 8, extra=2).eligible
    assert continual.compare_future([1] * 8, [2] * 8, [1] * 8, extra=2).eligible
    assert not continual.compare_future([1] * 10, [0] * 10, [1] * 9 + [2], extra=2).eligible
    with pytest.raises(ValueError):
        continual.select(True, 1, [float("nan")] * 4, no, tag(4))


def test_current_refresh(tmp_path):
    store = Memory(tmp_path / "local.sqlite")
    for i in [1, 2]:
        store.record("reading hour", tag(i), skills.trace("paper", ["ris"]), consent=True)
    plan = current.recommend(store, "paper", "reading hour")
    assert current.use(store, "paper", "reading hour", plan, consent=True)[1] == "ris"
    assert not current.recommend(store, "paper", "post reading hour")["steps"]
    store.forget_all(consent=True)
    with pytest.raises(ValueError):
        current.use(store, "paper", "reading hour", plan, consent=True)


def test_receipts():
    doc = local_routing.run(reps=32)
    assert doc["fast"]["all"]["arms"]["quick"]["correct"] == 104
    assert doc["new"]["all"]["arms"]["quick"]["correct"] == 46
    assert doc["dispatch"]["quick"]["full"] == 27
    assert doc["manual"]["dynamic"]["done"] == 21
    assert doc["discovery"]["n"] == 96

    assert doc["training"]["kept"] == 87
    assert doc["quotes"]["correct"] == 96
    assert doc["workday"]["current"]["n"] == 21


def test_blind_before_confirm_and_erase(tmp_path):
    from researchdesk import progress

    mem = Memory(tmp_path / "local.sqlite")
    path = skills.trace("paper", ["ris"])
    for i in range(4):
        mem.record("quiet hour", tag(i), path, consent=True)
    chosen = tag(73)
    anchor = progress.predict(mem, "paper", "quiet hour", chosen)
    assert anchor["n"] == 4
    assert not progress.record(mem, anchor, chosen, consent=True)
    mem.record("quiet hour", chosen, path, consent=True)
    with pytest.raises(PermissionError):
        progress.record(mem, anchor, chosen)
    assert progress.record(mem, anchor, chosen, consent=True)
    assert not progress.record(mem, anchor, chosen, consent=True)
    assert progress.predict(mem, "paper", "quiet hour", chosen) is None
    assert len(progress.scores(mem)) == 1
    assert list(progress.scores(mem)[0])[-1] == 1
    mem.forget(mem.list("traces")[0][0], table="traces", consent=True)
    assert not progress.scores(mem)


def test_preview_does_not_authorize(tmp_path):
    from researchdesk import options

    mem = Memory(tmp_path / "local.sqlite")
    for i, goal in enumerate(["bedtime chapter", "bedtime preparation", "monthly team", "monthly reading"]):
        mem.record(goal, tag(i), skills.trace("paper", ["ris" if i < 2 else "writer"]), consent=True)
    for cmd in ("send bedtime file", "这次想换流程", "cancel bedtime chapter", "different bedtime chapter"):
        assert options.view(mem, "paper", cmd)["level"] == "none"
    for cmd in ("bedtime chapter before sunrise", "chapter by the fire", "prepare at bedtime", "team briefing first"):
        proposal = options.view(mem, "paper", cmd)
        if proposal["level"] == "view":
            break
    assert proposal["level"] == "view" and not proposal["steps"]
    with pytest.raises(PermissionError):
        options.check(mem, "paper", cmd, proposal)
    assert options.check(mem, "paper", cmd, proposal, confirmed=True) == proposal["draft"]
    mem.forget_all(consent=True)
    with pytest.raises(ValueError):
        options.check(mem, "paper", cmd, proposal, confirmed=True)


def test_verified_delivery_is_not_a_click():
    from eval import commute

    table = commute.run()["live"]
    assert table["draft"]["full"] == 37
    assert table["draft"]["incorrect"] == 9
    assert table["first"]["full"] == 23
    assert table["tfidf"]["full"] == table["four"]["full"] == 36


def test_file_recommendations_are_not_permissions():
    from researchdesk.shelves import titles_only

    labels = ["atlas", "field"]
    batch = ["workbench", "an unrelated puzzle"]
    suggestions = titles_only(labels, [Example("field", "WorkBench")], batch)
    assert suggestions[0]["route"] == "confirmed" and suggestions[0]["verified"] == 1
    assert suggestions[1]["route"] == "review" and suggestions[1]["verified"] is None
    assert not any(x["top"] for x in suggestions)
    with pytest.raises(ValueError):
        titles_only(labels, [Example("secrets", batch[0])], batch)
    with pytest.raises(ValueError):
        titles_only(labels, [], ["foo"] * 301)


def test_counterbalanced_histories_and_desktop_are_distinct():
    from eval import desktop

    summary = desktop.run()
    assert summary["context"]["pairs"]["draft"]["both_plans"] == 23
    assert summary["context"]["pairs"]["tfidf"]["both_plans"] == 24
    assert summary["context"]["changes"] == {
        "fixed: deferred with correct source": 10,
        "fixed: wrong source": 2,
        "fixed: wrong workflow": 2,
    }
    outcome = summary["desktop"]
    assert outcome["n"] == 48
    assert outcome["totals"]["written"] + outcome["review"]["wall"]["n"] == 48
    assert outcome["totals"]["full"] == outcome["correct"]["wall"]["n"]


def test_cannot_hide_desktop_errors_or_replace_the_denominator():
    import json
    from eval import desktop

    data = json.loads((desktop.BASE / "desktop.json").read_bytes())
    ref = desktop.source("cases")
    with pytest.raises(ValueError):
        desktop.check(data[:-1] + [data[0]], ref)
    with pytest.raises(ValueError):
        desktop.check([dict(data[0], full=not data[0]["full"])] + data[1:], ref)
    with pytest.raises(ValueError):
        desktop.check([dict(data[0], wall=float("nan"))] + data[1:], ref)
