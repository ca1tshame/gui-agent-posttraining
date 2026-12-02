"""Recompute V7 Skill-Gap SFT, Pass@4 screening, PPO-RLOO, Dev-19 (@25/@35), and Blind-20 metrics."""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any, Mapping, Sequence

from eval.v5_recompute import _verify_split_table
from eval.v6_recompute import _assert_breakdown_totals


def _assert_category_totals(
    doc: Mapping[str, Any],
    expected_n: int,
    expected_sub_total: int,
    *,
    require_all_arms: bool = True,
) -> None:
    """Verify category breakdown arithmetic matches run totals and rounded success rates."""
    for arm, rec in doc["runs"].items():
        rep = rec["reported"]
        by_cat = rep.get("by_category")
        if by_cat is None:
            if require_all_arms:
                raise AssertionError(f"{arm}: missing reported.by_category")
            continue
        sum_n = 0
        sum_succ = 0
        sum_sp = 0
        sum_st = 0
        for cat_name, c_rec in by_cat.items():
            cn = int(c_rec["n_tasks"])
            cs = int(c_rec["n_success"])
            csp = int(c_rec["subtasks_passed"])
            cst = int(c_rec["subtasks_total"])
            assert round(cs / cn, 4) == c_rec["success_rate"], f"{arm}.{cat_name}: success_rate mismatch"
            assert round(csp / cst, 4) == c_rec["subtask_rate"], f"{arm}.{cat_name}: subtask_rate mismatch"
            sum_n += cn
            sum_succ += cs
            sum_sp += csp
            sum_st += cst
        assert sum_n == expected_n, f"{arm}: by_category n_tasks={sum_n} != {expected_n}"
        assert sum_succ == int(rep["n_success"]), f"{arm}: by_category n_success mismatch"
        assert sum_sp == int(rep["subtasks_passed"]), f"{arm}: by_category subtasks_passed mismatch"
        assert sum_st == expected_sub_total, f"{arm}: by_category subtasks_total mismatch"


def _assert_no_leaked_task_identities(doc: Mapping[str, Any]) -> None:
    assert doc.get("task_names_withheld") is True
    assert doc.get("per_task_vectors_withheld") is True
    for rec in doc.get("runs", {}).values():
        assert "anonymized_tasks" not in rec
    for p_rec in doc.get("paired_comparisons", {}).values():
        assert "b_only_tasks" not in p_rec
        assert "a_only_tasks" not in p_rec


def verify_v7_results(results_dir: pathlib.Path | str | None = None) -> dict[str, Any]:
    """Verify published V7 anonymized JSON summary via direct arithmetic and paired McNemar checks."""
    rdir = pathlib.Path(results_dir) if results_dir else pathlib.Path(__file__).resolve().parents[1] / "results"
    doc = json.loads((rdir / "v7_rl_summary.json").read_text(encoding="utf-8"))

    # 1. Stage 0 procedural blind freeze & Stage 1 dataset + firewall accounting
    s0 = doc["stage0_procedural_blind_freeze"]
    assert s0["n_tasks"] == 20 and s0["n_subtasks"] == 61

    ds = doc["stage1_dataset_and_firewall"]
    assert ds["v6_self_rows"] + ds["v7_expert_rows"] + ds["m3_replay_rows"] == ds["total_rows"] == 7172
    assert sum(int(v) for v in ds["action_dist"].values()) == ds["total_rows"]
    assert sum(int(v) for v in ds["v7_expert_episodes_passed_by_origin"].values()) == 126
    assert ds["leakage_checks_passed"] is True
    assert all(int(v) == 0 for v in ds["overlap_checks"].values())

    # 2. Stage 3 Pass@4 screening arithmetic
    s3 = doc["stage3_pass4_screen"]
    assert "pool_task_ids" not in s3
    bc = s3["band_counts"]
    assert sum(int(v) for v in bc.values()) == s3["n_screened"] == 36
    assert int(bc["medium_hard_band"]) + int(bc["subtask_var_only"]) == s3["n_rloo_pool"] == 18

    # 3. Stage 4 PPO-RLOO Round 0 & Round 1 group accounting + KL drift observation
    rloo = doc["stage4_ppo_rloo"]
    r0 = rloo["rounds"]["round_0"]
    r1 = rloo["rounds"]["round_1"]
    for rnd in (r0, r1):
        assert (
            rnd["skipped_zero_var_groups"] + rnd["skipped_all_pass_eff_groups"] + rnd["active_groups"]
            == rnd["total_task_groups"]
            == 12
        )
        assert rnd["active_trajectories"] == rnd["active_groups"] * rloo["config"]["g"]
        assert rnd["n_rollouts"] == rnd["total_task_groups"] * rloo["config"]["g"] == 48
    kl_drift_ratio = round(r1["mean_kl"] / r0["mean_kl"], 2)
    assert kl_drift_ratio > 40.0, f"Expected >40x Round 1 KL drift, got {kl_drift_ratio}"

    # 4. Dev-19 @ 35 steps
    dev35_doc = doc["dev_19_s35"]
    _assert_no_leaked_task_identities(dev35_doc)
    dev35_chk = _verify_split_table(dev35_doc, expected_n=19, expected_sub_total=55)
    _assert_breakdown_totals(dev35_doc, expected_n=19)
    _assert_category_totals(dev35_doc, expected_n=19, expected_sub_total=55, require_all_arms=True)

    # 5. Dev-19 @ 25 steps
    dev25_doc = doc["dev_19_s25"]
    _assert_no_leaked_task_identities(dev25_doc)
    dev25_chk = _verify_split_table(dev25_doc, expected_n=19, expected_sub_total=55)
    _assert_breakdown_totals(dev25_doc, expected_n=19)
    _assert_category_totals(dev25_doc, expected_n=19, expected_sub_total=55, require_all_arms=False)

    # 6. Procedural Blind-20 @ 35 steps
    blind_doc = doc["procedural_blind_20_s35"]
    _assert_no_leaked_task_identities(blind_doc)
    blind_chk = _verify_split_table(blind_doc, expected_n=20, expected_sub_total=61)
    _assert_breakdown_totals(blind_doc, expected_n=20)
    _assert_category_totals(blind_doc, expected_n=20, expected_sub_total=61, require_all_arms=True)

    return {
        "ok": True,
        "dataset": {
            "total_rows": ds["total_rows"],
            "v7_expert_episodes_passed": 126,
            "leakage_checks_passed": ds["leakage_checks_passed"],
        },
        "pass4_screen": {
            "n_screened": s3["n_screened"],
            "n_rloo_pool": s3["n_rloo_pool"],
        },
        "ppo_rloo": {
            "round_0_mean_kl": r0["mean_kl"],
            "round_1_mean_kl": r1["mean_kl"],
            "kl_drift_ratio": kl_drift_ratio,
        },
        "dev_19_s35": dev35_chk,
        "dev_19_s25": dev25_chk,
        "procedural_blind_20_s35": blind_chk,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Recompute and verify anonymized V7 experiment results.")
    parser.add_argument("--results-dir", default=None)
    args = parser.parse_args(argv)
    report = verify_v7_results(args.results_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
