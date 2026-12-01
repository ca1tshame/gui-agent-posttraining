"""V6 Online Dense-Subtask RLOO trainer with temperature-scaled log-probs and K3 KL.

Preserves the historical V6 implementation (group-batched sequential updates on a
single-base dual-LoRA setup with frozen reference adapter token log-probabilities
cached in CPU RAM; see ``docs/LIMITATIONS.md`` for empirical notes on Round 0
easy-pool efficiency skew and semi-on-policy multi-step updates).
"""

from __future__ import annotations

import argparse
import collections
from dataclasses import dataclass
import json
import math
import pathlib
import random
import shutil
import time
from typing import Any, Mapping, Sequence

from fastpe import apply_fastpe
from policy.collator import Qwen3VLPolicyCollator
from policy.train_policy_sft import sha256_dir
from rl.dataset_builder import canonical_tool_arguments


@dataclass(frozen=True)
class OnlineRLOOConfig:
    """Configuration for V6 two-phase single-base dual-LoRA Online RLOO updates."""

    rollouts_dir: str
    model_path: str
    prompt_config_json: str
    policy_adapter: str
    ref_adapter: str
    out_adapter: str
    temperature: float = 0.8
    max_steps: int = 30
    kl_beta: float = 0.03
    lr: float = 1.5e-5
    groups_per_step: int = 2
    micro_batch_size: int = 2
    pixels: int = 131072
    seed: int = 20261126
    fast_patch_embed: bool = True


def compute_rloo_reward(ep: Mapping[str, Any], max_steps: int = 30) -> float:
    """Compute V6 task-completion dominant dense-subtask reward (efficiency gated on pass)."""
    passed = 1.0 if ep.get("oracle_terminal_success") else 0.0
    sub_e = ep.get("subtask_eval") or {}
    sub_tot = max(1, int(sub_e.get("subtasks_total") or 1))
    sub_rate = float(sub_e.get("subtasks_passed") or 0) / sub_tot
    n_steps = int(ep.get("n_steps") or max_steps)
    eff_bonus = 0.05 * passed * max(0.0, 1.0 - (n_steps / max(1, max_steps)))
    return 0.50 * passed + 0.50 * sub_rate + eff_bonus


def compute_group_rloo_advantages(
    rewards: Sequence[float],
    *,
    min_spread: float = 1e-6,
    adv_clip: float = 1.5,
) -> list[float] | None:
    """Compute leave-one-out group advantages, returning ``None`` when reward variance vanishes."""
    g = len(rewards)
    if g < 2:
        return None
    if (max(rewards) - min(rewards)) < min_spread:
        return None
    tot = sum(rewards)
    advs: list[float] = []
    for r in rewards:
        adv = r - ((tot - r) / (g - 1))
        adv = max(-float(adv_clip), min(float(adv_clip), adv))
        advs.append(float(adv))
    return advs


def extract_step_examples(
    ep: Mapping[str, Any],
    *,
    check_image_exists: bool = True,
) -> list[dict[str, Any]]:
    """Convert valid generated trajectory steps into ``Qwen3VLPolicyCollator`` training rows."""
    rows: list[dict[str, Any]] = []
    hist: list[dict[str, Any]] = []
    tid = str(ep["task_id"])
    goal = str(ep["goal"])
    for st in ep.get("steps") or []:
        if not st.get("parse_ok") or not st.get("parsed_action"):
            continue
        act = dict(st["parsed_action"])
        raw = str(st.get("raw_output") or "")
        start, end = raw.find("<tool_call>"), raw.find("</tool_call>")
        if start < 0 or end <= start:
            continue
        args_dict = canonical_tool_arguments(raw, act)
        b_img = str(st.get("before_image") or "")
        image_ok = bool(b_img) and (not check_image_exists or pathlib.Path(b_img).exists())
        if image_ok:
            rows.append(
                {
                    "task_id": tid,
                    "before_image": b_img,
                    "instruction": goal,
                    "visible_history": [dict(x) for x in hist[-4:]],
                    "tool_call_v2": args_dict,
                }
            )
        hist.append(act)
    return rows


def step_token_logp_temperature(
    logits: Any,
    labels: Any,
    temperature: float,
) -> tuple[Any, Any, Any]:
    """Compute per-token log-probabilities under temperature-scaled behavior softmax."""
    import torch.nn.functional as F

    shift_logits = logits[:, :-1, :].float() / float(temperature)
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    safe_labels = shift_labels.clamp(min=0)
    log_probs = F.log_softmax(shift_logits, dim=-1)
    tok_logp = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1) * mask.float()
    return tok_logp, mask, mask.sum(dim=-1).clamp(min=1).float()


def k3_kl_per_token(ref_tok_logp: Any, pol_tok_logp: Any, mask: Any) -> Any:
    """Compute Schulman K3 non-negative KL estimator per valid token."""
    import torch

    log_ratio = (ref_tok_logp - pol_tok_logp) * mask.float()
    return (torch.exp(log_ratio.clamp(max=10.0)) - log_ratio - 1.0) * mask.float()


def _model_tok_logp_T(model: Any, batch: dict[str, Any], temperature: float) -> tuple[Any, Any, Any]:
    model_inputs = {k: v for k, v in batch.items() if k != "labels"}
    logits = model(**model_inputs, use_cache=False).logits
    return step_token_logp_temperature(logits, batch["labels"], temperature)


def run_online_rloo_update(cfg: OnlineRLOOConfig) -> dict[str, Any]:
    """Execute one round of two-phase single-base dual-LoRA RLOO updates."""
    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    rdir = pathlib.Path(cfg.rollouts_dir) / "episodes"
    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for p in sorted(rdir.glob("*.json")):
        ep = json.loads(p.read_text(encoding="utf-8"))
        if "oracle_terminal_success" in ep and "subtask_eval" in ep:
            by_task[str(ep["task_id"])].append(ep)

    all_rewards: list[float] = []
    all_pass: list[float] = []
    all_sub_rates: list[float] = []
    active_groups: list[list[dict[str, Any]]] = []
    skipped_zero_var = 0
    for tid, grp in sorted(by_task.items()):
        if len(grp) < 2:
            continue
        rewards = [compute_rloo_reward(ep, max_steps=cfg.max_steps) for ep in grp]
        all_rewards.extend(rewards)
        for ep in grp:
            all_pass.append(1.0 if ep.get("oracle_terminal_success") else 0.0)
            se = ep.get("subtask_eval") or {}
            all_sub_rates.append(
                float(se.get("subtasks_passed") or 0) / max(1, int(se.get("subtasks_total") or 1))
            )
        advs = compute_group_rloo_advantages(rewards)
        if advs is None:
            skipped_zero_var += 1
            continue
        grp_trajs: list[dict[str, Any]] = []
        for ep, r, adv in zip(grp, rewards, advs):
            ex_rows = extract_step_examples(ep)
            if ex_rows:
                grp_trajs.append(
                    {
                        "task_id": tid,
                        "reward": round(r, 4),
                        "advantage": float(adv),
                        "examples": ex_rows,
                    }
                )
        if len(grp_trajs) >= 2:
            active_groups.append(grp_trajs)

    active_trajs = [tr for grp in active_groups for tr in grp]
    out_dir = pathlib.Path(cfg.out_adapter)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not active_trajs:
        shutil.copytree(cfg.policy_adapter, out_dir, dirs_exist_ok=True)
        return {
            "status": "SKIPPED_ALL_ZERO_VAR",
            "total_task_groups": len(by_task),
            "skipped_zero_var_groups": skipped_zero_var,
        }

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)

    prompt_cfg = json.loads(pathlib.Path(cfg.prompt_config_json).read_text(encoding="utf-8"))
    proc = AutoProcessor.from_pretrained(
        cfg.model_path, local_files_only=True, min_pixels=cfg.pixels, max_pixels=cfg.pixels
    )
    collate = Qwen3VLPolicyCollator(proc, prompt_cfg["prompt"])

    base = Qwen3VLForConditionalGeneration.from_pretrained(
        cfg.model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    if cfg.fast_patch_embed:
        apply_fastpe(base, mode="gemm")
    model = PeftModel.from_pretrained(base, cfg.policy_adapter, adapter_name="policy", is_trainable=True)
    model.load_adapter(cfg.ref_adapter, adapter_name="ref", is_trainable=False)

    # Phase 1: Cache frozen reference token log-probabilities in CPU RAM.
    model.set_adapter("ref")
    model.eval()
    with torch.inference_mode():
        for tr in active_trajs:
            ex = tr["examples"]
            tr_refs = []
            for s in range(0, len(ex), cfg.micro_batch_size):
                b = {k: v.to("cuda") for k, v in collate(ex[s : s + cfg.micro_batch_size]).items()}
                rlp, rmask, _ = _model_tok_logp_T(model, b, cfg.temperature)
                tr_refs.append((rlp.detach().cpu(), rmask.detach().cpu()))
            tr["ref_chunks"] = tr_refs

    # Phase 2: Group-batched RLOO updates on the active policy adapter.
    model.set_adapter("policy")
    for n, p in model.named_parameters():
        p.requires_grad_(("lora_" in n and ".policy." in n) or ("lora_" in n and "ref" not in n))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params or any(p.requires_grad for n, p in model.named_parameters() if "visual" in n):
        raise RuntimeError("Unexpected trainable parameter configuration during RLOO update")

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    model.train()

    opt = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=0.01, fused=True)
    opt.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()

    random.shuffle(active_groups)
    tot_micros = sum(math.ceil(len(tr["examples"]) / cfg.micro_batch_size) for tr in active_trajs)
    tot_pg_loss = 0.0
    tot_kl = 0.0
    max_kl = 0.0
    grad_norms: list[float] = []
    t0 = time.time()

    gps = max(1, int(cfg.groups_per_step))
    for gs in range(0, len(active_groups), gps):
        batch_groups = active_groups[gs : gs + gps]
        batch_trajs = [tr for grp in batch_groups for tr in grp]
        opt.zero_grad(set_to_none=True)
        for tr in batch_trajs:
            ex = tr["examples"]
            tr_refs = tr["ref_chunks"]
            adv = float(tr["advantage"])
            n_traj_steps = len(ex)
            for mb_idx, s in enumerate(range(0, n_traj_steps, cfg.micro_batch_size)):
                chunk = ex[s : s + cfg.micro_batch_size]
                b = {k: v.to("cuda") for k, v in collate(chunk).items()}
                rlp_cpu, _ = tr_refs[mb_idx]
                rlp = rlp_cpu.to("cuda")

                plp, pmask, n_tok = _model_tok_logp_T(model, b, cfg.temperature)
                step_mean_logp = plp.sum(dim=-1) / n_tok
                k3_per_tok = k3_kl_per_token(rlp, plp, pmask)
                step_kl = k3_per_tok.sum(dim=-1) / n_tok

                per_sample_loss = (-adv * step_mean_logp + cfg.kl_beta * step_kl) * (
                    len(chunk) / float(n_traj_steps)
                )
                loss = per_sample_loss.mean() / float(len(batch_trajs))
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite RLOO loss")
                loss.backward()
                tot_pg_loss += float((-adv * step_mean_logp).mean().detach().item()) / float(tot_micros)
                tot_kl += float(step_kl.mean().detach().item()) / float(tot_micros)
                max_kl = max(max_kl, float(step_kl.max().detach().item()))

        gn = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
        if not math.isfinite(gn):
            raise RuntimeError(f"Non-finite RLOO grad_norm: {gn}")
        grad_norms.append(gn)
        opt.step()
        opt.zero_grad(set_to_none=True)

    model.save_pretrained(out_dir, safe_serialization=True, selected_adapters=["policy"])
    pol_sub = out_dir / "policy"
    if pol_sub.exists() and (pol_sub / "adapter_config.json").exists():
        for f in pol_sub.iterdir():
            dst = out_dir / f.name
            if dst.exists() and dst.is_file():
                dst.unlink()
            shutil.move(str(f), str(dst))
        pol_sub.rmdir()

    report = {
        "status": "RLOO_UPDATED",
        "total_task_groups": len(by_task),
        "skipped_zero_var_groups": skipped_zero_var,
        "active_groups": len(active_groups),
        "active_trajectories": len(active_trajs),
        "groups_per_step": gps,
        "n_opt_steps": len(grad_norms),
        "mean_reward": round(sum(all_rewards) / max(1, len(all_rewards)), 4),
        "pass_rate_rollouts": round(sum(all_pass) / max(1, len(all_pass)), 4),
        "mean_subtask_rate_rollouts": round(sum(all_sub_rates) / max(1, len(all_sub_rates)), 4),
        "mean_pg_loss": round(tot_pg_loss, 5),
        "mean_kl": round(tot_kl, 5),
        "max_kl": round(max_kl, 5),
        "grad_norm": round(sum(grad_norms) / max(1, len(grad_norms)), 4),
        "max_grad_norm": round(max(grad_norms) if grad_norms else 0.0, 4),
        "out_adapter_sha256": sha256_dir(out_dir),
        "gpu_seconds": round(time.time() - t0, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
    }
    (pathlib.Path(cfg.rollouts_dir) / "rloo_update_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Online RLOO step-level gradient accumulation update.")
    parser.add_argument("--rollouts-dir", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--prompt-config", required=True)
    parser.add_argument("--policy-adapter", required=True)
    parser.add_argument("--ref-adapter", required=True)
    parser.add_argument("--out-adapter", required=True)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--kl-beta", type=float, default=0.03)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--groups-per-step", type=int, default=2)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--pixels", type=int, default=131072)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--no-fast-patch-embed", action="store_true")
    args = parser.parse_args(argv)

    cfg = OnlineRLOOConfig(
        rollouts_dir=args.rollouts_dir,
        model_path=args.model_path,
        prompt_config_json=args.prompt_config,
        policy_adapter=args.policy_adapter,
        ref_adapter=args.ref_adapter,
        out_adapter=args.out_adapter,
        temperature=args.temperature,
        max_steps=args.max_steps,
        kl_beta=args.kl_beta,
        lr=args.lr,
        groups_per_step=args.groups_per_step,
        micro_batch_size=args.micro_batch_size,
        pixels=args.pixels,
        seed=args.seed,
        fast_patch_embed=not args.no_fast_patch_embed,
    )
    report = run_online_rloo_update(cfg)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
