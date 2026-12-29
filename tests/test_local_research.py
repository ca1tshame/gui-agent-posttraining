"""Regression tests for local-only evidence and before-feedback evaluation."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from eval.local_research import calculate, exact, load, paired
from researchdesk.app import DEMO, predict
from researchdesk.citations import pair_features, unique_before
from researchdesk.improve import unambiguous
from researchdesk.search_core import scores
from researchdesk.stream import replay


def test_local_results_recompute_and_margin_guards():
    data = load()
    r = calculate(data)
    assert r["sequence/ties"]["n"] == 570
    assert r["sequence/ties"]["pairs"]["fixed_text>tfidf"]["lost"] == 17
    assert r["citation/purged_ties"]["counts"]["profile"] == 461
    assert r["citation/ocr"]["counts"]["screen_past"] == 322
    assert r["retrieval@5"]["counts"]["personal"] == 33
    assert r["papers"]["counts"]["read01o"] == 160
    assert exact(0, 0) == 1 and exact(0, 4) == 0.125 and exact(650, 650) == 1
    with pytest.raises(ValueError, match="margins"):
        paired(8, 7, 7, 2, 2)
    data["papers"][1]["id"] = 1
    with pytest.raises(ValueError, match="IDs"):
        calculate(data)


def test_explicit_support_and_refusal_to_self_score():
    assert unambiguous({"A": ["1", "2", "3"], "B": ["1", "4", "5"]}, withheld=["2"]) == {"B": ["4", "5"]}
    with pytest.raises(ValueError, match="previously"):
        predict(dict(DEMO, queries=["a"]))
    fake = dict(DEMO, titles={**DEMO["titles"], "e": DEMO["titles"]["a"].upper() + "!"})
    with pytest.raises(ValueError, match="Duplicate titles"):
        predict(fake)
    with pytest.raises(ValueError, match="embedding"):
        predict(dict(DEMO, embeddings={k: [0, 0] for k in DEMO["titles"]}))
    result = predict(dict(DEMO, embeddings={k: [1, 0] if k in "ab" else [0, 1] for k in DEMO["titles"]}))
    assert result["rows"][0]["pred"]["learn"] == "Language"
    assert result["rows"][0]["neighbors"][0]["example"] in ("c", "d")


def test_late_labels_have_no_effect_and_previous_batch_does():
    ex = Path(__file__).parents[1] / "examples" / "research_feedback.json"
    data = json.loads(ex.read_text("utf-8"))
    modified = copy.deepcopy(data)
    modified["sessions"][0] = {"e": "Vision", "f": "Language"}
    a, b = replay(data), replay(modified)
    for u, v in zip(a["records"], b["records"]):
        assert u["static"] == v["static"]
        if u["session"] == 1:
            assert u["static"] == u["adaptive"] == v["adaptive"]
    assert any(
        u["adaptive"]["sparse"] != v["adaptive"]["sparse"]
        for u, v in zip(a["records"][2:], b["records"][2:])
    )
    assert a["all"]["n"] == 4 and a["ties"]["n"] == 4
    for output in [a, b]:
        rows = [
            r
            for r in output["records"]
            if r["tied"] and r["adaptive"]["sparse"] != r["adaptive"]["neighbor"]
        ]
        assert output["retrieval_disagreement"]["n"] == len(rows)
        assert output["three_way"]["n"] <= len(rows)
        for m in ("tfidf", "sparse", "neighbor"):
            assert output["retrieval_disagreement"]["counts"][m]["updated"] == sum(
                r["gold"] == r["adaptive"][m] for r in rows
            )
    data["sessions"].append({"e": "Vision"})
    with pytest.raises(ValueError, match="Repeated decision"):
        replay(data)


def test_followup_filing_and_label_free_disagreement():
    from eval.local_filing import compute, subset

    comparison = compute()
    assert comparison["original"]["hard"]["n"] == 274
    assert comparison["repeat"]["all"]["n"] == 542
    hard = comparison["repeat"]["hard"]
    assert hard["n"] == 128
    assert hard["correct"]["first_batch"] == 44
    assert hard["correct"]["tfidf"] == 46
    assert hard["correct"]["neighbor"] == 63
    assert hard["versus"]["neighbor"]["lost"] == 40
    assert subset(dict(tied=True, pred=dict(sparse=0, neighbor=1, centroid=2))) == "three"


def test_history_changes_rank_not_query_and_candidate_order_is_antisymmetric():
    q = np.array([0.7, 0.714])
    c = np.eye(2)
    h = np.array([[1.0, 0.0]])
    result = scores(np.zeros(2), q, c, h)
    assert np.argmax(result["hybrid"]) == 1 and np.argmax(result["personal"]) == 0
    goal = "Fast attention for machines"
    opts = ["Kernel methods", "Visual navigation"]
    prior = unique_before(goal, opts, [goal, opts[1].upper(), "Neural kernels", "Neural kernels"])
    assert prior == ["Neural kernels"]
    a = pair_features(goal, opts, prior, q, c, h)
    b = pair_features(goal, opts[::-1], prior, q, c[::-1], h)
    assert len(a) == 17 and all(a[k] == pytest.approx(-b[k]) for k in a)
