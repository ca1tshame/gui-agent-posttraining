"""Pure-CPU unit tests for V7 PPO-clipped Online RLOO, Pass@K screening, firewall, and recomputation."""

from __future__ import annotations

import pathlib
import subprocess
import sys

import pytest

from eval.v7_recompute import verify_v7_results
from rl.pool_screener import (
    assert_v7_dataset_firewall,
    classify_task_difficulty_band,
    exclude_all_pass_tasks,
    summarize_screened_pool,
)
from rl.train_ppo_rloo import (
    compute_v7_rloo_reward,
    filter_and_score_rloo_groups,
    is_all_pass_pure_efficiency_group,
    ppo_clipped_rloo_step_loss,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# V7 Reward, group filtering & all-pass exclusion
# ---------------------------------------------------------------------------


def test_v7_rloo_reward_and_all_pass_group_filtering() -> None:
    r_fast = compute_v7_rloo_reward(
        {"oracle_terminal_success": True, "subtask_eval": {"subtasks_passed": 4, "subtasks_total": 4}, "n_steps": 14},
        max_steps=35,
    )
    r_slow = compute_v7_rloo_reward(
        {"oracle_terminal_success": True, "subtask_eval": {"subtasks_passed": 4, "subtasks_total": 4}, "n_steps": 35},
        max_steps=35,
    )
    r_partial_fail = compute_v7_rloo_reward(
        {"oracle_terminal_success": False, "subtask_eval": {"subtasks_passed": 2, "subtasks_total": 4}, "n_steps": 10},
        max_steps=35,
    )
    assert r_fast == pytest.approx(0.65 + 0.35 + 0.02 * (1.0 - 14.0 / 35.0))
    assert r_slow == pytest.approx(1.0)
    # Efficiency bonus must be strictly gated on terminal success (0 even for short failing rollouts).
    assert r_partial_fail == pytest.approx(0.35 * 0.5)

    def _ep(tid: str, passed: bool, sp: int, st: int, n_steps: int) -> dict:
        raw_tc = '<tool_call>{"name": "computer_use", "arguments": {"action": "key", "keys": ["Enter"]}}</tool_call>'
        return {
            "task_id": tid,
            "goal": f"Goal {tid}",
            "oracle_terminal_success": passed,
            "subtask_eval": {"subtasks_passed": sp, "subtasks_total": st},
            "n_steps": n_steps,
            "steps": [
                {
                    "parse_ok": True,
                    "parsed_action": {"action": "key", "keys": ["Enter"]},
                    "raw_output": raw_tc,
                    "before_image": "dummy.png",
                }
            ],
        }

    all_pass_eff_grp = [_ep("t_all", True, 3, 3, 12), _ep("t_all", True, 3, 3, 25)]
    zero_var_grp = [_ep("t_zero", False, 1, 3, 35), _ep("t_zero", False, 1, 3, 35)]
    mixed_grp = [_ep("t_mix", True, 3, 3, 20), _ep("t_mix", False, 1, 3, 35)]

    assert is_all_pass_pure_efficiency_group(all_pass_eff_grp) is True
    assert is_all_pass_pure_efficiency_group(mixed_grp) is False
    assert is_all_pass_pure_efficiency_group([]) is False

    active_groups, stats = filter_and_score_rloo_groups(
        {"t_all": all_pass_eff_grp, "t_zero": zero_var_grp, "t_mix": mixed_grp},
        max_steps=35,
        check_image_exists=False,
    )
    assert stats["total_task_groups"] == 3
    assert stats["skipped_zero_var_groups"] == 1
    assert stats["skipped_all_pass_eff_groups"] == 1
    assert stats["active_groups"] == 1
    assert stats["active_trajectories"] == 2

    advs = [tr["advantage"] for tr in active_groups[0]]
    assert sum(advs) == pytest.approx(0.0, abs=1e-6)
    assert advs[0] > 0.0 > advs[1]


# ---------------------------------------------------------------------------
# PPO-Clipped RLOO surrogate loss & K3 KL
# ---------------------------------------------------------------------------


def test_ppo_clipped_rloo_step_loss_ratio_check_and_asymmetric_clipping() -> None:
    torch = pytest.importorskip("torch")

    mask = torch.tensor([[True, True, False], [True, False, False]])
    ref_lp = torch.tensor([[-1.0, -0.5, -2.0], [-0.8, -1.5, -1.0]])

    # 1. Exact init: pol == old == ref -> ratio == 1.0, KL == 0.0, first-step check passes.
    out0 = ppo_clipped_rloo_step_loss(
        ref_lp.clone(),
        ref_lp.clone(),
        ref_lp.clone(),
        mask,
        advantage=0.5,
        clip_eps=0.2,
        kl_beta=0.04,
        first_step_check=True,
    )
    assert out0["mean_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert out0["step_kl"].abs().max().item() == pytest.approx(0.0, abs=1e-7)
    assert out0["clip_frac"] == pytest.approx(0.0, abs=1e-7)
    assert out0["pg_loss_per_sample"].mean().item() == pytest.approx(-0.5, abs=1e-6)

    # 2. First-step check raises AssertionError if pol != old beyond threshold.
    bad_pol = ref_lp + 0.1
    with pytest.raises(AssertionError):
        ppo_clipped_rloo_step_loss(bad_pol, ref_lp, ref_lp, mask, advantage=0.5, first_step_check=True)

    # 3. Asymmetric PPO clipping when ratio > 1 + eps with positive advantage:
    # surrogate should cap ratio at 1 + eps = 1.2 (pg_loss = -1.2 * adv), not raw ratio ~ e^0.5.
    single_mask = torch.tensor([[True]])
    old_single = torch.tensor([[-1.0]])
    pol_high = torch.tensor([[-0.5]])  # ratio = exp(0.5) ~= 1.6487 > 1.2
    out_pos_clip = ppo_clipped_rloo_step_loss(
        pol_high, old_single, old_single, single_mask, advantage=1.0, clip_eps=0.2, kl_beta=0.0
    )
    assert out_pos_clip["clip_frac"] == pytest.approx(1.0)
    assert out_pos_clip["pg_loss_per_sample"].item() == pytest.approx(-1.2, abs=1e-5)

    # Same ratio > 1 + eps with negative advantage: minimum selects unclipped surr1 = ratio * (-1.0).
    out_pos_unclip = ppo_clipped_rloo_step_loss(
        pol_high, old_single, old_single, single_mask, advantage=-1.0, clip_eps=0.2, kl_beta=0.0
    )
    expected_unclipped = float(torch.exp(torch.tensor(0.5)).item())
    assert out_pos_unclip["pg_loss_per_sample"].item() == pytest.approx(expected_unclipped, abs=1e-5)

    # 4. Asymmetric PPO clipping when ratio < 1 - eps with negative advantage:
    pol_low = torch.tensor([[-1.5]])  # ratio = exp(-0.5) ~= 0.6065 < 0.8
    out_neg_clip = ppo_clipped_rloo_step_loss(
        pol_low, old_single, old_single, single_mask, advantage=-1.0, clip_eps=0.2, kl_beta=0.04
    )
    assert out_neg_clip["clip_frac"] == pytest.approx(1.0)
    # -min(0.6065 * -1, 0.8 * -1) = -(-0.8) = +0.8
    assert out_neg_clip["pg_loss_per_sample"].item() == pytest.approx(0.8, abs=1e-5)
    assert out_neg_clip["step_kl"].item() > 0.0


# ---------------------------------------------------------------------------
# Pass@K difficulty screener, dynamic all-pass exclusion & firewall
# ---------------------------------------------------------------------------


def test_passk_screener_all_pass_exclusion_and_dataset_firewall() -> None:
    assert classify_task_difficulty_band(1.0, 0.0) == "too_easy_gt75"
    assert classify_task_difficulty_band(0.5, 0.25) == "medium_hard_band"
    assert classify_task_difficulty_band(0.0, 0.20) == "subtask_var_only"
    assert classify_task_difficulty_band(0.0, 0.05) == "zero_var_hard"

    rollouts = []
    # t_easy: 4/4 pass -> too_easy_gt75
    for _ in range(4):
        rollouts.append({"task_id": "t_easy", "pass": True, "subtasks_passed": 3, "subtasks_total": 3})
    # t_med: 2/4 pass -> medium_hard_band
    for p, sp in [(True, 3), (True, 3), (False, 1), (False, 1)]:
        rollouts.append({"task_id": "t_med", "pass": p, "subtasks_passed": sp, "subtasks_total": 3})
    # t_sub: 0/4 pass, high subtask variance -> subtask_var_only
    for sp in (0, 2, 1, 2):
        rollouts.append({"task_id": "t_sub", "pass": False, "subtasks_passed": sp, "subtasks_total": 3})
    # t_hard: 0/4 pass, zero variance -> zero_var_hard
    for _ in range(4):
        rollouts.append({"task_id": "t_hard", "pass": False, "subtasks_passed": 1, "subtasks_total": 3})

    screened = summarize_screened_pool(rollouts, target_pool_size=24)
    assert screened["n_screened"] == 4
    assert screened["band_counts"] == {
        "too_easy_gt75": 1,
        "medium_hard_band": 1,
        "subtask_var_only": 1,
        "zero_var_hard": 1,
    }
    assert [t["task_id"] for t in screened["rloo_pool"]] == ["t_med", "t_sub"]

    rem, excl = exclude_all_pass_tasks(
        ["t_med", "t_sub"],
        [
            {"task_id": "t_med", "oracle_terminal_success": True},
            {"task_id": "t_med", "oracle_terminal_success": True},
            {"task_id": "t_sub", "oracle_terminal_success": True},
            {"task_id": "t_sub", "oracle_terminal_success": False},
        ],
    )
    assert excl == ["t_med"]
    assert rem == ["t_sub"]

    # Shared blank start-page SHA with a DIFFERENT goal is permitted and counted,
    # whereas exact (image_sha, goal) overlap raises AssertionError.
    fw_ok = assert_v7_dataset_firewall(
        [{"task_id": "train_1", "component": "comp_a", "instruction": "Train goal", "before_img_sha256": "blank_sha"}],
        forbidden_ids={"dev_1"},
        forbidden_components={"comp_dev"},
        forbidden_goals={"Dev goal"},
        dev_img_goal_pairs={("blank_sha", "Dev goal")},
        dev_img_shas={"blank_sha"},
    )
    assert fw_ok["leakage_checks_passed"] is True
    assert fw_ok["blank_ui_sha_hits"] == 1

    with pytest.raises(AssertionError):
        assert_v7_dataset_firewall(
            [{"task_id": "train_1", "component": "comp_a", "instruction": "Other", "before_img_sha256": "s1"}],
            forbidden_ids={"dev_1"},
            forbidden_components={"comp_dev"},
            forbidden_goals={"Dev goal"},
            dev_img_goal_pairs={("s1", "Other")},
        )


# ---------------------------------------------------------------------------
# V7 result recomputation & CPU CLI help checks
# ---------------------------------------------------------------------------


def test_v7_recompute_against_published_results() -> None:
    report = verify_v7_results(REPO_ROOT / "results")
    assert report["ok"] is True
    assert report["dataset"]["total_rows"] == 7172
    assert report["pass4_screen"]["n_rloo_pool"] == 18
    assert report["ppo_rloo"]["kl_drift_ratio"] > 40.0
    assert report["dev_19_s35"]["runs"]["v7_sft_m3_ep2_dev_s35"]["n_success"] == 15
    assert report["dev_19_s35"]["runs"]["v7_rloo_r0_dev_s35"]["subtasks_passed"] == 46
    assert report["procedural_blind_20_s35"]["runs"]["v7_best_rloo_blind20_s35"]["n_success"] == 5
    assert report["procedural_blind_20_s35"]["runs"]["v7_best_rloo_blind20_s35"]["subtasks_passed"] == 31


@pytest.mark.parametrize(
    "module",
    [
        "rl.train_ppo_rloo",
        "rl.pool_screener",
        "eval.v7_recompute",
    ],
)
def test_v7_cli_entrypoints_help_on_cpu(module: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-B", "-m", module, "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "usage:" in proc.stdout.lower()
