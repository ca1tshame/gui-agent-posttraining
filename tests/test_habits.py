"""Controlled-study regression. No desktop dependencies or user traces."""

import json
import pytest

from eval.confirmed_workflows import DATA, summarise
from researchdesk.habits import Guess, Habits

DOC = ("manual", "pick-table", "open-note", "save-note")
CHANGE = ("manual", "pick-table", "open-source", "save-source")


def test_consent_identity_and_reversal():
    bank = Habits()
    with pytest.raises(PermissionError):
        bank.confirm(1, DOC)
    for invalid in (("arbitrary", "save-note"), ("manual",), ("open-note", "save-note")):
        with pytest.raises(ValueError):
            bank.confirm(1, invalid, approved=True)
    assert bank.confirm(1, DOC, approved=True)
    assert not bank.confirm(1, DOC, approved=True)
    assert bank.predict(DOC[:2]) == Guess(None, "open-note")
    bank.confirm(2, DOC, approved=True)
    assert bank.predict(DOC[:2]).stable == "open-note"
    before = bank.freeze()
    with pytest.raises(ValueError):
        bank.confirm(2, CHANGE, approved=True)
    bank.confirm(2, CHANGE, approved=True, replace=True)
    assert len(bank) == 2 and bank.predict(DOC[:2]) == Guess(None, "open-source")
    assert bank.forget(2) and not bank.forget(2)
    assert bank.predict(DOC[:2]) == Guess(None, "open-note")
    assert before.predict(DOC[:2]) == Guess("open-note", "open-note")


def test_endings_and_competing_continuations():
    bank = Habits()
    for k in range(4):
        bank.confirm(k, DOC, approved=True)
    assert bank.predict(DOC).stable is None
    for k in range(4, 7):
        bank.confirm(k, CHANGE, approved=True)
        assert bank.predict(DOC[:2]).stable == ("open-source" if k == 6 else None)
    for k in range(7, 10):
        bank.confirm(k, DOC + CHANGE, approved=True)
    assert bank.predict(DOC[:2]) == Guess(None, "open-source")


def test_blind_scores_and_no_future_approvals():
    dataset = json.loads(DATA.read_text("utf-8"))
    scores = summarise(dataset)
    assert scores["reading"]["stable"] == [11, 1, 12]
    assert scores["notes"]["latest"] == [6, 1, 1]
    assert scores["exception"]["fixed"] == [7, 1, 0]
    dataset["sessions"][0]["rows"][2]["after"] = 2
    with pytest.raises(ValueError):
        summarise(dataset)
    dataset = json.loads(DATA.read_text("utf-8"))
    dataset["sessions"][0]["rows"][1]["forecast"][0] = "pick-table"
    with pytest.raises(ValueError):
        summarise(dataset)
