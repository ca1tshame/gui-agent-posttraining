"""Recompute V6 RL post-training, tree-branching, RLOO, Dev-19, and Fresh-Holdout-14 headline metrics."""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any, Mapping, Sequence

from eval.v5_recompute import _verify_split_table


def _assert_breakdown_totals(doc: Mapping[str, Any], expected_n: int) -> None:
    for arm, rec in doc["runs"].items():
        rep = rec["reported"]
        for key in ("failure_mode_counts", "status_counts"):
            if key in rep:
                total = sum(int(v) for v in rep[key].values())
                assert total == expected_n, f"{arm}.{key}: sum={total} != {expected_n}"


def verify_v6_results(results_dir: pathlib.Path | str | None = None) -> dict[str, Any]:
    """Verify published V6 anonymized JSON summary via direct arithmetic and paired McNemar checks."""
    rdir = pathlib.Path(results_dir) if results_dir else pathlib.Path(__file__).resolve().parents[1] / "results"
    doc = json.loads((rdir / "v6_rl_summary.json").read_text(encoding="utf-8"))

    # 1. Splits & zero leakage check
    splits = doc["splits"]
    tier_sum = sum(int(v) for v in splits["v6_train_pool_tiers"].values())
    assert tier_sum == int(splits["v6_train_pool_n"]), f"tier sum {tier_sum} != {splits['v6_train_pool_n']}"
    assert splits["zero_leakage_verified"] is True

    # 2. Tree-branching semantic dedup accounting & dataset manifests
    tb = doc["tree_branching_and_datasets"]
    p1 = tb["pass1_m3_ep2"]
    p2 = tb["pass2_m3_ep1"]
    comb = tb["combined_accounting"]

    assert p1["nodes_probed"] + p2["nodes_probed"] == comb["nodes_probed"] == 162
    assert p1["replay_mismatch"] + p2["replay_mismatch"] == comb["replay_mismatch"] == 20
    assert comb["nodes_probed"] + comb["replay_mismatch"] == comb["attempted_nodes"] == 182
    assert p1["skipped_single_semantic"] + p2["skipped_single_semantic"] == comb["skipped_single_semantic"] == 112
    assert comb["skipped_single_semantic"] + comb["node_branched"] == comb["nodes_probed"]
    assert round(comb["skipped_single_semantic"] / comb["nodes_probed"], 4) == comb["semantic_prune_rate"]
    assert p1["branches_executed"] + p2["branches_executed"] == comb["branches_executed"] == 64
    assert p1["branch_success"] + p2["branch_success"] == comb["branches_rescued"] == 18
    assert round(comb["branches_rescued"] / comb["branches_executed"], 4) == comb["branch_rescue_rate"]

    ds_p1 = tb["datasets"]["rft_pass1_used_for_v6_rft"]
    assert ds_p1["rft_self_rows"] + ds_p1["rft_replay_rows"] == ds_p1["rft_total_rows"] == 1783
    assert ds_p1["leakage_checks_passed"] is True

    ds_comb = tb["datasets"]["combined_pass1_pass2"]
    assert ds_comb["rft_self_rows"] + ds_comb["rft_replay_rows"] == ds_comb["rft_total_rows"] == 2885
    assert (
        ds_comb["dpo_stats"]["pair_strong_pass_vs_fail"]
        + ds_comb["dpo_stats"]["pair_subtask_gain"]
        + ds_comb["dpo_stats"]["pair_efficiency_gain"]
    ) == ds_comb["dpo_total_pairs"] == 27
    assert ds_comb["leakage_checks_passed"] is True

    # 3. Dev-19 (9 runs + 8 paired comparisons against M3 Ep2)
    dev_doc = doc["dev_19"]
    assert dev_doc["task_names_withheld"] is True
    assert dev_doc["per_task_vectors_withheld"] is True
    dev_chk = _verify_split_table(dev_doc, expected_n=19, expected_sub_total=55)
    _assert_breakdown_totals(dev_doc, expected_n=19)

    # 4. Online RLOO group/step arithmetic
    rloo = doc["training_runs"]["v6_online_rloo"]
    r0 = rloo["rounds"]["round_0"]
    r1 = rloo["rounds"]["round_1"]
    assert r0["skipped_zero_var_groups"] + r0["active_groups"] == r0["total_task_groups"] == 12
    assert r1["skipped_zero_var_groups"] + r1["active_groups"] == r1["total_task_groups"] == 12
    assert r0["active_trajectories"] == r0["active_groups"] * rloo["config"]["g"] == 20
    assert r1["active_trajectories"] == r1["active_groups"] * rloo["config"]["g"] == 32
    eff = rloo["rloo_efficiency_summary"]
    assert eff["rft_ep2_total_steps"] == dev_doc["runs"]["dev_v6_rft_ep2"]["reported"]["total_steps"]
    assert eff["rloo_r0_total_steps"] == dev_doc["runs"]["dev_v6_rloo_r0"]["reported"]["total_steps"]
    assert eff["rloo_r1_total_steps"] == dev_doc["runs"]["dev_v6_rloo_r1"]["reported"]["total_steps"]
    assert eff["rloo_total_opt_steps"] == r0["n_opt_steps"] + r1["n_opt_steps"] == 7
    pct_red = round(
        (eff["rft_ep2_total_steps"] - eff["rloo_r1_total_steps"]) / eff["rft_ep2_total_steps"] * 100.0,
        2,
    )
    assert pct_red == eff["rloo_r1_step_reduction_pct"]

    # 5. Fresh-Holdout-14 aggregate + isolation invariant
    fh_doc = doc["fresh_holdout_14"]
    assert fh_doc["task_names_withheld"] is True
    assert fh_doc["per_task_vectors_withheld"] is True
    assert "task_level_comparison" not in fh_doc
    for rec in fh_doc["runs"].values():
        assert "anonymized_tasks" not in rec
    fh_chk = _verify_split_table(fh_doc, expected_n=14, expected_sub_total=41)
    _assert_breakdown_totals(fh_doc, expected_n=14)

    return {
        "ok": True,
        "splits": {"v6_train_pool_n": tier_sum, "v6_fresh_holdout_n": splits["v6_fresh_holdout_n"]},
        "tree_accounting": {
            "attempted_nodes": comb["attempted_nodes"],
            "nodes_probed": comb["nodes_probed"],
            "skipped_single_semantic": comb["skipped_single_semantic"],
            "node_branched": comb["node_branched"],
            "semantic_prune_rate": comb["semantic_prune_rate"],
            "branches_executed": comb["branches_executed"],
            "branches_rescued": comb["branches_rescued"],
            "branch_rescue_rate": comb["branch_rescue_rate"],
        },
        "rloo_summary": {
            "total_opt_steps": eff["rloo_total_opt_steps"],
            "r1_step_reduction_pct": eff["rloo_r1_step_reduction_pct"],
        },
        "dev_19": dev_chk,
        "fresh_holdout_14": fh_chk,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Recompute and verify anonymized V6 experiment results.")
    parser.add_argument("--results-dir", default=None)
    args = parser.parse_args(argv)
    report = verify_v6_results(args.results_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
