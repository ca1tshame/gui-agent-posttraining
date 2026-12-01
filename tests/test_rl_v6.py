"""Pure-CPU unit tests for V6 RL post-training modules and result recomputation."""

from __future__ import annotations

import pathlib
import subprocess
import sys

import pytest

from eval.v6_recompute import verify_v6_results
from rl.batched_server import (
    BatchedPolicyServerConfig,
    build_generate_kwargs,
    strip_eos,
    subgroup_predict_requests,
)
from rl.dataset_builder import (
    assert_no_forbidden_overlap,
    build_preference_pair,
    canonical_tool_arguments,
    extract_rft_rows_from_episode,
    outcome_tuple,
)
from rl.semantic_dedup import dedup_parsed_candidates, is_dead_background_click, semantic_signature
from rl.train_online_rloo import (
    compute_group_rloo_advantages,
    compute_rloo_reward,
    extract_step_examples,
    k3_kl_per_token,
    step_token_logp_temperature,
)
from rl.train_rft_dpo import length_norm_dpo_loss, sequence_logp
from rl.tree_sampler import (
    select_branch_steps,
    state_hash,
    step_to_exec_cmd,
    verify_replay_alignment,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Semantic deduplication
# ---------------------------------------------------------------------------


def test_semantic_signature_collapses_coordinate_jitter_and_preserves_decisions() -> None:
    audit_calendar = {
        "state": {
            "url": "http://app/todo",
            "target": {"tag": "a", "href": "/calendar", "text": "Calendar"},
            "context": {"text": "Calendar"},
        }
    }
    audit_messages = {
        "state": {
            "url": "http://app/todo",
            "target": {"tag": "a", "href": "/messages", "text": "Messages"},
            "context": {"text": "Messages"},
        }
    }
    c0 = {
        "parse_ok": True,
        "parsed_action": {"action": "left_click", "coordinate": [240, 915]},
        "audit_before": audit_calendar,
    }
    c1 = {
        "parse_ok": True,
        "parsed_action": {"action": "left_click", "coordinate": [244, 918]},
        "audit_before": audit_calendar,
    }
    c2 = {
        "parse_ok": True,
        "parsed_action": {"action": "left_click", "coordinate": [335, 917]},
        "audit_before": audit_messages,
    }
    c_bad = {"parse_ok": False, "parsed_action": None, "audit_before": None}

    assert semantic_signature(c0["parsed_action"], audit_calendar) == semantic_signature(
        c1["parsed_action"], audit_calendar
    )
    assert semantic_signature(c0["parsed_action"], audit_calendar) != semantic_signature(
        c2["parsed_action"], audit_messages
    )

    report = dedup_parsed_candidates([c0, c1, c2, c_bad])
    assert report["total_candidates"] == 4
    assert report["valid_candidates"] == 3
    assert report["invalid_candidates"] == 1
    assert report["unique_semantic_count"] == 2
    assert report["representative_indices"] == [0, 2]
    assert report["group_sizes"] == [2, 1]


def test_semantic_signature_scroll_type_key_terminate_and_background() -> None:
    scroll_audit = {"state": {"url": "http://app/calendar", "scrollers": [{"tag": "div", "id": "main"}]}}
    s_down_1 = semantic_signature({"action": "scroll", "coordinate": [500, 500], "pixels": -250}, scroll_audit)
    s_down_2 = semantic_signature({"action": "scroll", "coordinate": [510, 505], "pixels": -300}, scroll_audit)
    s_up = semantic_signature({"action": "scroll", "coordinate": [500, 500], "pixels": 250}, scroll_audit)
    assert s_down_1 == s_down_2
    assert s_down_1 != s_up

    type_a = {"state": {"url": "http://app/todo", "active": {"tag": "input", "name": "title"}}}
    type_b = {"state": {"url": "http://app/todo", "active": {"tag": "input", "name": "notes"}}}
    assert semantic_signature({"action": "type", "text": "abc"}, type_a) != semantic_signature(
        {"action": "type", "text": "abc"}, type_b
    )
    assert semantic_signature({"action": "key", "keys": ["Enter"]}, type_a) != semantic_signature(
        {"action": "terminate", "status": "success"}, type_a
    )

    assert is_dead_background_click({"action": "left_click"}, {"state": {"target": {"tag": "div"}}})
    assert not is_dead_background_click(
        {"action": "left_click"}, {"state": {"target": {"tag": "button", "text": "Save"}}}
    )
    assert not is_dead_background_click(
        {"action": "left_click"}, {"state": {"target": {"tag": "div", "role": "button"}}}
    )


# ---------------------------------------------------------------------------
# Batched server helpers
# ---------------------------------------------------------------------------


def test_batched_server_generate_kwargs_and_subgrouping() -> None:
    cfg = BatchedPolicyServerConfig(model_path="/tmp/m", prompt_config_json="/tmp/p.json")
    assert cfg.host == "127.0.0.1" and cfg.port == 39950
    assert strip_eos("<tool_call>{}</tool_call><|endoftext|>") == "<tool_call>{}</tool_call>"
    assert strip_eos("<tool_call>{}</tool_call>") == "<tool_call>{}</tool_call>"

    greedy = build_generate_kwargs(temperature=0.0, top_p=0.9, max_new_tokens=64, pad_token_id=0)
    assert greedy["do_sample"] is False
    assert "temperature" not in greedy and "top_k" not in greedy

    nuc = build_generate_kwargs(temperature=0.7, top_p=0.9, max_new_tokens=128, pad_token_id=0)
    assert nuc["do_sample"] is True and nuc["top_p"] == 0.9
    assert "top_k" not in nuc

    # Critical Qwen3-VL generation_config.json fix: top_p>=1.0 forces top_k=0
    pure_temp = build_generate_kwargs(temperature=0.8, top_p=1.0, max_new_tokens=128, pad_token_id=0)
    assert pure_temp["do_sample"] is True and pure_temp["top_p"] == 1.0 and pure_temp["top_k"] == 0

    groups = subgroup_predict_requests(
        [
            {"req": {"temperature": 0.8, "top_p": 1.0}},
            {"req": {"temperature": 0.0, "top_p": 0.9}},
            {"req": {"temperature": 0.8, "top_p": 1.0, "max_new_tokens": 128}},
        ],
        default_max_new_tokens=128,
    )
    assert len(groups[(0.8, 1.0, 128)]) == 2
    assert len(groups[(0.0, 0.9, 128)]) == 1


# ---------------------------------------------------------------------------
# Tree sampler helpers
# ---------------------------------------------------------------------------


def test_tree_sampler_hashing_branch_selection_and_fail_closed_replay() -> None:
    assert state_hash({"todo": {"a": 1}, "_internal": 99}) == state_hash({"todo": {"a": 1}, "_internal": 0})
    assert state_hash({"todo": {"a": 1}}) != state_hash({"todo": {"a": 2}})

    cmd = step_to_exec_cmd({"action": "scroll", "coordinate": [500, 500], "pixels": -200}, "ignored")
    assert "mouse_move(512.0,288.0)" in cmd
    assert "scroll(0,200)" in cmd

    steps = []
    for i in range(8):
        txt = "Submit Form" if i == 4 else "Step"
        steps.append(
            {
                "step_idx": i,
                "parse_ok": True,
                "parsed_action": {"action": "left_click", "coordinate": [100, 100]},
                "visual_delta_96x54": 1.0,
                "audit_before": {"state": {"target": {"text": txt}}},
            }
        )
    picked = select_branch_steps({"steps": steps}, max_branches=3)
    assert len(picked) <= 3 and 1 in picked and 4 in picked
    assert all(abs(picked[i] - picked[j]) >= 3 for i in range(len(picked)) for j in range(i + 1, len(picked)))

    assert verify_replay_alignment(
        replay_ok=True,
        expected_sha="aaa",
        got_sha="aaa",
        expected_state_hash="bbb",
        got_state_hash="bbb",
    )["ok"]
    assert (
        verify_replay_alignment(
            replay_ok=True,
            expected_sha="aaa",
            got_sha="zzz",
            expected_state_hash="bbb",
            got_state_hash="bbb",
        )["status"]
        == "replay_sha_mismatch"
    )
    assert (
        verify_replay_alignment(
            replay_ok=True,
            expected_sha="aaa",
            got_sha="aaa",
            expected_state_hash="bbb",
            got_state_hash="zzz",
        )["status"]
        == "replay_app_state_mismatch"
    )


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------


def test_dataset_builder_rft_and_strict_semantic_dpo_pairs() -> None:
    raw_tc = '<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [10, 20]}}\n</tool_call>'
    assert canonical_tool_arguments(raw_tc, {"action": "fallback"}) == {
        "action": "left_click",
        "coordinate": [10, 20],
    }

    ep = {
        "task_id": "train_demo",
        "component": "comp_demo",
        "goal": "Demo goal",
        "steps": [
            {"replayed": True, "parsed_action": {"action": "left_click", "coordinate": [5, 5]}},
            {
                "replayed": False,
                "parse_ok": True,
                "parsed_action": {"action": "left_click", "coordinate": [10, 20]},
                "raw_output": raw_tc,
                "visual_delta_96x54": 0.01,
                "before_image": "f1.png",
                "before_sha256": "s1",
            },
            # Exact duplicate zero-delta action -> skipped from RFT target rows
            {
                "replayed": False,
                "parse_ok": True,
                "parsed_action": {"action": "left_click", "coordinate": [10, 20]},
                "raw_output": raw_tc,
                "visual_delta_96x54": 0.0,
                "before_image": "f2.png",
                "before_sha256": "s2",
            },
        ],
    }
    rows = extract_rft_rows_from_episode(ep, "tree_collect_branch_rescued", {}, check_image_exists=False)
    assert len(rows) == 1
    assert rows[0]["step_idx"] == 1
    assert rows[0]["visible_history"] == [{"action": "left_click", "coordinate": [5, 5]}]

    assert outcome_tuple(True, 3, 18) > outcome_tuple(True, 3, 22) > outcome_tuple(False, 3, 10)

    c_pass = {
        "pass": True,
        "sub_passed": 3,
        "n_steps": 18,
        "action": {"action": "left_click", "coordinate": [10, 20]},
        "raw": raw_tc,
        "sig": ("left_click", "/calendar"),
    }
    c_same = {**c_pass, "pass": False, "sub_passed": 1}
    assert build_preference_pair(
        tid="t1",
        comp="c1",
        step_idx=1,
        b_img="x.png",
        b_sha="sha",
        b_app_hash="app",
        goal="g",
        vis_hist=[],
        c1=c_pass,
        c2=c_same,
        pair_source="unit",
    ) == (None, "skipped_same_semantic_sig")

    c_fail = {**c_pass, "pass": False, "sub_passed": 1, "sig": ("left_click", "/messages")}
    pair, tag = build_preference_pair(
        tid="t1",
        comp="c1",
        step_idx=1,
        b_img="x.png",
        b_sha="sha",
        b_app_hash="app",
        goal="g",
        vis_hist=[],
        c1=c_fail,
        c2=c_pass,
        pair_source="unit",
    )
    assert tag == "pair_strong_pass_vs_fail" and pair is not None
    assert pair["chosen_outcome"]["pass"] is True and pair["strict_same_input"] is True

    with pytest.raises(AssertionError):
        assert_no_forbidden_overlap([{"task_id": "t_bad", "component": "c_ok"}], {"t_bad"}, set())


# ---------------------------------------------------------------------------
# Length-normalized DPO & shared-prefix residual regression
# ---------------------------------------------------------------------------


def test_length_norm_dpo_identity_and_shared_prefix_residual() -> None:
    torch = pytest.importorskip("torch")

    # Sequence lengths: chosen target length L+ = 2, rejected target length L- = 4, sharing 1 prefix token
    logits_ref = torch.zeros((1, 6, 8), dtype=torch.float32)
    logits_pol = torch.zeros((1, 6, 8), dtype=torch.float32)

    labels_c = torch.tensor([[-100, -100, 1, 2, -100, -100]], dtype=torch.long)  # shift -> 2 tokens (idx 1, 2)
    labels_r = torch.tensor([[-100, -100, 1, 3, 4, 5]], dtype=torch.long)  # shift -> 4 tokens (idx 1..4)

    sum_c_ref, mean_c_ref, n_c = sequence_logp(logits_ref, labels_c)
    sum_r_ref, mean_r_ref, n_r = sequence_logp(logits_ref, labels_r)
    assert n_c.item() == 2.0 and n_r.item() == 4.0

    # At initialization (pi_theta == pi_ref), DPO margin is 0 and DPO loss is log(2).
    out0 = length_norm_dpo_loss(mean_c_ref, mean_r_ref, mean_c_ref, mean_r_ref, beta=2.0, lambda_nll=0.25)
    assert out0["dpo_loss"].item() == pytest.approx(float(torch.log(torch.tensor(2.0))), abs=1e-6)

    # Perturb ONLY the shared prefix token log-prob at position idx=1 (label=1 in both chosen & rejected).
    logits_pol[0, 1, 1] = 2.0
    sum_c_pol, mean_c_pol, _ = sequence_logp(logits_pol, labels_c)
    sum_r_pol, mean_r_pol, _ = sequence_logp(logits_pol, labels_r)

    # Standard summed DPO cancels shared-prefix shifts identically to zero:
    summed_margin = (sum_c_pol - sum_c_ref) - (sum_r_pol - sum_r_ref)
    assert summed_margin.item() == pytest.approx(0.0, abs=1e-6)

    # Length-normalized DPO retains residual (1/L+ - 1/L-) * delta_logp(c) != 0:
    delta_prefix = (sum_c_pol - sum_c_ref).item()  # exact shift on shared prefix token
    expected_residual = (1.0 / 2.0 - 1.0 / 4.0) * delta_prefix
    norm_margin = ((mean_c_pol - mean_c_ref) - (mean_r_pol - mean_r_ref)).item()
    assert abs(norm_margin) > 0.1
    assert norm_margin == pytest.approx(expected_residual, abs=1e-5)


# ---------------------------------------------------------------------------
# Online RLOO reward, advantage & K3 KL
# ---------------------------------------------------------------------------


def test_online_rloo_reward_advantages_and_k3_kl() -> None:
    torch = pytest.importorskip("torch")

    r_pass_fast = compute_rloo_reward(
        {"oracle_terminal_success": True, "subtask_eval": {"subtasks_passed": 3, "subtasks_total": 3}, "n_steps": 15},
        max_steps=30,
    )
    r_pass_slow = compute_rloo_reward(
        {"oracle_terminal_success": True, "subtask_eval": {"subtasks_passed": 3, "subtasks_total": 3}, "n_steps": 30},
        max_steps=30,
    )
    r_fail = compute_rloo_reward(
        {"oracle_terminal_success": False, "subtask_eval": {"subtasks_passed": 2, "subtasks_total": 3}, "n_steps": 15},
        max_steps=30,
    )
    assert r_pass_fast == pytest.approx(1.025)
    assert r_pass_slow == pytest.approx(1.0)
    assert r_fail == pytest.approx(0.5 * (2.0 / 3.0))

    assert compute_group_rloo_advantages([1.0, 1.0, 1.0, 1.0]) is None
    advs = compute_group_rloo_advantages([1.0, 0.5, 0.5, 0.0])
    assert advs is not None and len(advs) == 4
    assert sum(advs) == pytest.approx(0.0, abs=1e-6)
    assert advs[0] > 0 > advs[3]

    ep_rows = extract_step_examples(
        {
            "task_id": "t1",
            "goal": "G",
            "steps": [
                {
                    "parse_ok": True,
                    "parsed_action": {"action": "key", "keys": ["Enter"]},
                    "raw_output": '<tool_call>{"name": "computer_use", "arguments": {"action": "key", "keys": ["Enter"]}}</tool_call>',
                    "before_image": "img.png",
                }
            ],
        },
        check_image_exists=False,
    )
    assert len(ep_rows) == 1 and ep_rows[0]["tool_call_v2"] == {"action": "key", "keys": ["Enter"]}

    logits = torch.tensor([[[1.0, -1.0, 0.5, 0.0], [0.2, 2.0, -0.5, 0.1]]], dtype=torch.float32)
    labels = torch.tensor([[-100, 1]], dtype=torch.long)
    lp_t1, mask, ntok = step_token_logp_temperature(logits, labels, temperature=1.0)
    lp_t2, _, _ = step_token_logp_temperature(logits, labels, temperature=2.0)
    assert ntok.item() == 1.0
    assert lp_t1[0, 0].item() != lp_t2[0, 0].item()

    assert k3_kl_per_token(lp_t1, lp_t1, mask).sum().item() == pytest.approx(0.0, abs=1e-7)
    kl_diff = k3_kl_per_token(lp_t2, lp_t1, mask)
    assert (kl_diff >= 0.0).all()


# ---------------------------------------------------------------------------
# V6 result recomputation & CLI help checks
# ---------------------------------------------------------------------------


def test_v6_recompute_against_published_results() -> None:
    report = verify_v6_results(REPO_ROOT / "results")
    assert report["ok"] is True
    assert report["tree_accounting"]["semantic_prune_rate"] == 0.6914
    assert report["dev_19"]["runs"]["dev_v6_rft_ep2"]["n_success"] == 12
    assert report["dev_19"]["runs"]["dev_v6_rloo_r1"]["subtasks_passed"] == 42
    assert report["fresh_holdout_14"]["runs"]["v6_fresh_holdout_best_v6"]["n_success"] == 5
    assert report["fresh_holdout_14"]["paired"]["fresh_holdout_best_v6_vs_m3_ep2"]["exact_mcnemar_two_sided_p"] == 1.0


@pytest.mark.parametrize(
    "module",
    [
        "rl.batched_server",
        "rl.tree_sampler",
        "rl.dataset_builder",
        "rl.train_rft_dpo",
        "rl.train_online_rloo",
        "eval.v6_recompute",
    ],
)
def test_v6_cli_entrypoints_help_on_cpu(module: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-B", "-m", module, "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "usage:" in proc.stdout.lower()
