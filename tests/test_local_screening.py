"""Previously confirmed items never occur in the proposed queue."""

import json
import pytest
from eval.local_screening import calculate, load, paired, ballots
from researchdesk.screen import example, propose, unique_keys


def test_feedback_only_and_stable_top():
    d = example()
    seen = d["feedback"]
    p = propose(d)
    assert set(p["proposals"]["linear"]) == d["titles"].keys() - seen.keys()
    assert "fixed" not in p["proposals"]
    d["titles"] = dict(reversed(list(d["titles"].items())))
    assert propose(d) == p
    assert set(propose(dict(d, feedback={}))["proposals"]) == {"keywords"}
    assert "linear" not in propose(dict(d, feedback={"a": 1}))["proposals"]
    bodies = {
        k: ("This is illustrative text to exercise the abstract vectorizer. " + v + " ") * 2
        for k, v in d["titles"].items()
    }
    x = propose(dict(d, abstracts=bodies))
    assert {"linear", "fusion", "adaptive"} <= set(x["proposals"])
    for proposal in x["proposals"].values():
        assert set(proposal) == d["titles"].keys() - seen.keys()
    with pytest.raises(ValueError):
        propose(dict(d, abstracts={"unknown": "extra"}))


def test_no_future_fields_or_duplicate_titles():
    d = example()
    for invalid in (
        dict(truth={"b": 1}),
        dict(feedback={"bad": 1}),
        dict(feedback={"a": True}),
        dict(feedback={"a": 2}),
        dict(titles={**d["titles"], "z": "Oceanic: circulation MODELS!"}),
    ):
        with pytest.raises(ValueError):
            propose(dict(d, **invalid))
    with pytest.raises(ValueError):
        json.loads('{"records":{"k":0,"k":1}}', object_pairs_hook=unique_keys)


def test_recompute_grouped_effects_and_integrity():
    rows = load()
    ans = calculate(rows)
    assert ans["computing/sequential"]["hits"] == {"keywords": 40, "linear": 84, "bm_history": 92}
    assert ans["computing/masked"]["rounds"] == 134
    r = ans["confirmation/seeded"]
    assert r["comparisons"]["frozen_linear>linear"]["pp"] == pytest.approx(4.470918, abs=1e-5)
    assert r["origins"] == 29
    assert r["by_source"]["frozen_linear>linear"]["n"] == 29
    assert ans["abstracts/cold"]["hits"]["full_linear"] == 456
    tail = ans["abstracts/tail"]
    assert tail["budget"] == 1761
    assert tail["comparisons"]["full_fusion>full_linear"]["pp"] == pytest.approx(-1.66639, abs=1e-5)
    assert paired([1, 1, 1])["p"] == 0.25
    rows["computing"][0]["top"]["lost"]["fixed"] = 100000
    with pytest.raises(ValueError):
        ballots(rows["computing"])
    rows["computing"][0]["primary"]["linear"][0] = 100000
    with pytest.raises(ValueError, match="hit count"):
        calculate(rows)


def test_later_cohort_and_residual_isolation():
    old = example()
    incoming = {"r" + str(i): "Environmental control with feedback " + str(i) for i in range(18)}
    current = dict(criteria=old["criteria"], titles=incoming)
    a = propose(current, limit=40, previous=old)
    b = propose(current, limit=40, previous=old, residual=True)
    assert a["inherited"] == 2 and a["remaining"] == len(incoming)
    assert set(a["proposals"]["linear"]) == set(incoming)
    assert b["omitted"] > 0 and "fusion" in b["proposals"]
    for name, lst in b["proposals"].items():
        assert len(lst) == len(incoming) - b["omitted"]
        assert not any(x in lst for m, v in a["proposals"].items() if m != "linear" for x in v[:1])
    # Unknown old titles have no effect. Current input & picks were not mutated.
    changed = dict(old, titles={**old["titles"], "c": "Completely unrelated old text"})
    assert a == propose(current, limit=40, previous=changed) and old == example()
    assert len(current["titles"]) == 18
    for problem in (
        dict(old, criteria="other goal"),
        dict(old, feedback={}),
        dict(old, abstracts={}),
        dict(old, titles={**old["titles"], "a": incoming["r0"]}),
    ):
        with pytest.raises(ValueError):
            propose(current, previous=problem)
    with pytest.raises(ValueError):
        propose(current, residual=True)


def test_future_publication_and_aligned_decisions():
    from eval import local_transfer as v

    rows = v.load()
    d = v.calculate(rows)
    assert d["ballots"]["hits"] == dict(fixed=39, bm_history=45, linear=43, fusion=49)
    assert d["warm"] + d["read"] == 4110 and d["future"]["fit"] == 60
    assert d["residual"]["vs_fusion"]["macro"]["pp"] == pytest.approx(-0.685698, abs=1e-5)
    assert d["residual"]["vs_fusion"]["source"]["n"] == 53
    assert d["common"]["budget"] == 1591 and d["common"]["hits"]["linear"] == 206
    rows[0]["hard"]["linear"] = 1 + rows[0]["left"]
    with pytest.raises(ValueError):
        v.calculate(rows)
