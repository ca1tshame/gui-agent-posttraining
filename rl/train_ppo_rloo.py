"""V7 PPO-clipped Online Dense-Subtask RLOO trainer with behavior logp cache & K3 KL.

Extends V6's two-phase single-base dual-LoRA RLOO pipeline with:
1. Temperature-consistent behavior-policy log-probability caching (``old_tok_logp``)
   and PPO-style asymmetric ratio clipping (``clip_eps = 0.2``) across multi-epoch
   updates, guarded by a first-step on-policy ``|ratio - 1| < 1e-2`` assertion.
2. Explicit filtering of all-passing pure-efficiency-variance task groups alongside
   zero-variance groups, preventing efficiency bonuses from distorting policy steps.
3. Schulman K3 KL regularization against the frozen SFT reference adapter and
   epoch-boundary resumable checkpoints.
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
from rl.train_online_rloo import (
    compute_group_rloo_advantages,
    extract_step_examples,
    k3_kl_per_token,
    step_token_logp_temperature,
)


@dataclass(frozen=True)
class PPORLOOConfig:
    """Configuration for V7 PPO-clipped single-base dual-LoRA Online RLOO updates."""

    rollouts_dir: str
    model_path: str
    prompt_config_json: str
    policy_adapter: str
    ref_adapter: str
    out_adapter: str
    temperature: float = 0.8
    max_steps: int = 35
    clip_eps: float = 0.2
    kl_beta: float = 0.04
    lr: float = 1.5e-5
    groups_per_step: int = 3
    ppo_epochs: int = 2
    micro_batch_size: int = 4
    pixels: int = 131072
    max_wall_seconds: int = 1200
    seed: int = 20261202
    fast_patch_embed: bool = True


def compute_v7_rloo_reward(ep: Mapping[str, Any], max_steps: int = 35) -> float:
    """Compute V7 dense-subtask reward with bounded pass-gated efficiency bonus."""
    passed = 1.0 if ep.get("oracle_terminal_success") else 0.0
    sub_e = ep.get("subtask_eval") or {}
    sub_tot = max(1, int(sub_e.get("subtasks_total") or 1))
    sub_rate = float(sub_e.get("subtasks_passed") or 0) / sub_tot
    n_steps = int(ep.get("n_steps") or max_steps)
    eff_bonus = 0.02 * passed * max(0.0, 1.0 - (n_steps / max(1, max_steps)))
    return 0.65 * passed + 0.35 * sub_rate + eff_bonus


def is_all_pass_pure_efficiency_group(episodes: Sequence[Mapping[str, Any]]) -> bool:
    """Return True when every rollout in a group passes all subtasks and terminal check.

    In such groups any reward variance stems solely from the terminal step-count bonus,
    which is excluded in V7 to avoid rushing into cycle traps on solved tasks.
    """
    if not episodes:
        return False
    for ep in episodes:
        if not ep.get("oracle_terminal_success"):
            return False
        sub_e = ep.get("subtask_eval") or {}
        sub_passed = int(sub_e.get("subtasks_passed") or 0)
        sub_total = max(1, int(sub_e.get("subtasks_total") or 1))
        if sub_passed < sub_total:
            return False
    return True


def filter_and_score_rloo_groups(
    by_task: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    max_steps: int = 35,
    min_spread: float = 1e-6,
    adv_clip: float = 1.5,
    check_image_exists: bool = True,
) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
    """Score episode groups, skip zero-variance and all-pass groups, and build trajectories."""
    all_rewards: list[float] = []
    all_pass: list[float] = []
    all_sub_rates: list[float] = []
    active_groups: list[list[dict[str, Any]]] = []
    skipped_zero_var = 0
    skipped_all_pass_eff = 0

    for tid, grp in sorted(by_task.items()):
        if len(grp) < 2:
            continue
        rewards = [compute_v7_rloo_reward(ep, max_steps=max_steps) for ep in grp]
        all_rewards.extend(rewards)
        for ep in grp:
            all_pass.append(1.0 if ep.get("oracle_terminal_success") else 0.0)
            se = ep.get("subtask_eval") or {}
            sp = int(se.get("subtasks_passed") or 0)
            st = max(1, int(se.get("subtasks_total") or 1))
            all_sub_rates.append(float(sp) / st)

        advs = compute_group_rloo_advantages(rewards, min_spread=min_spread, adv_clip=adv_clip)
        if advs is None:
            skipped_zero_var += 1
            continue
        if is_all_pass_pure_efficiency_group(grp):
            skipped_all_pass_eff += 1
            continue

        grp_trajs: list[dict[str, Any]] = []
        for ep, r, adv in zip(grp, rewards, advs):
            ex_rows = extract_step_examples(ep, check_image_exists=check_image_exists)
            if ex_rows:
                grp_trajs.append(
                    {
                        "task_id": str(tid),
                        "reward": round(r, 4),
                        "advantage": float(adv),
                        "examples": ex_rows,
                    }
                )
        if len(grp_trajs) >= 2:
            active_groups.append(grp_trajs)

    stats = {
        "total_task_groups": len(by_task),
        "skipped_zero_var_groups": skipped_zero_var,
        "skipped_all_pass_eff_groups": skipped_all_pass_eff,
        "active_groups": len(active_groups),
        "active_trajectories": sum(len(g) for g in active_groups),
        "mean_reward": round(sum(all_rewards) / max(1, len(all_rewards)), 4),
        "pass_rate_rollouts": round(sum(all_pass) / max(1, len(all_pass)), 4),
        "mean_subtask_rate_rollouts": round(sum(all_sub_rates) / max(1, len(all_sub_rates)), 4),
    }
    return active_groups, stats


def ppo_clipped_rloo_step_loss(
    pol_tok_logp: Any,
    old_tok_logp: Any,
    ref_tok_logp: Any,
    mask: Any,
    advantage: float,
    *,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
    first_step_check: bool = False,
    max_first_step_dev: float = 1e-2,
) -> dict[str, Any]:
    """Compute token-level PPO clipped surrogate loss and K3 KL penalty for a step microbatch."""
    import torch

    mask_f = mask.float()
    n_tok = mask_f.sum(dim=-1).clamp(min=1.0)
    log_ratio_ppo = ((pol_tok_logp - old_tok_logp) * mask_f).clamp(-5.0, 5.0)
    ratio = torch.exp(log_ratio_ppo)

    valid_toks = max(1.0, float(mask_f.sum().item()))
    mean_dev = float(((ratio - 1.0).abs() * mask_f).sum().item() / valid_toks)
    if first_step_check and mean_dev >= max_first_step_dev:
        raise AssertionError(f"First-step PPO ratio deviation too high: {mean_dev}")

    adv = float(advantage)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - float(clip_eps), 1.0 + float(clip_eps)) * adv
    pg_loss_per_sample = -(torch.minimum(surr1, surr2) * mask_f).sum(dim=-1) / n_tok

    k3_per_tok = k3_kl_per_token(ref_tok_logp, pol_tok_logp, mask)
    step_kl = k3_per_tok.sum(dim=-1) / n_tok
    total_per_sample = pg_loss_per_sample + float(kl_beta) * step_kl

    clipped = (((ratio < 1.0 - float(clip_eps)) | (ratio > 1.0 + float(clip_eps))) & mask.bool())
    clip_frac = float(clipped.float().sum().item() / valid_toks)
    return {
        "pg_loss_per_sample": pg_loss_per_sample,
        "step_kl": step_kl,
        "total_per_sample": total_per_sample,
        "mean_ratio": float((ratio * mask_f).sum().detach().item() / valid_toks),
        "max_ratio": float((ratio * mask_f).max().detach().item()),
        "clip_frac": clip_frac,
        "mean_first_step_dev": mean_dev,
    }


def _model_tok_logp_T(model: Any, batch: dict[str, Any], temperature: float) -> tuple[Any, Any, Any]:
    model_inputs = {k: v for k, v in batch.items() if k != "labels"}
    logits = model(**model_inputs, use_cache=False).logits
    return step_token_logp_temperature(logits, batch["labels"], temperature)


def _save_flat_policy_adapter(model: Any, dst_dir: pathlib.Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(dst_dir, safe_serialization=True, selected_adapters=["policy"])
    pol_sub = dst_dir / "policy"
    if pol_sub.exists() and (pol_sub / "adapter_config.json").exists():
        for f in pol_sub.iterdir():
            target_f = dst_dir / f.name
            if target_f.exists() and target_f.is_file():
                target_f.unlink()
            shutil.move(str(f), str(target_f))
        pol_sub.rmdir()


def run_ppo_rloo_update(cfg: PPORLOOConfig) -> dict[str, Any]:
    """Execute one round of two-phase single-base dual-LoRA PPO-clipped Online RLOO."""
    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    rep_path = pathlib.Path(cfg.rollouts_dir) / "rloo_update_report.json"
    out_dir = pathlib.Path(cfg.out_adapter)
    if rep_path.exists() and (out_dir / "adapter_config.json").exists():
        return json.loads(rep_path.read_text(encoding="utf-8"))

    rdir = pathlib.Path(cfg.rollouts_dir) / "episodes"
    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for p in sorted(rdir.glob("*.json")):
        ep = json.loads(p.read_text(encoding="utf-8"))
        if "oracle_terminal_success" in ep and "subtask_eval" in ep:
            by_task[str(ep["task_id"])].append(ep)

    active_groups, grp_stats = filter_and_score_rloo_groups(by_task, max_steps=cfg.max_steps)
    active_trajs = [tr for grp in active_groups for tr in grp]
    out_dir.mkdir(parents=True, exist_ok=True)

    if not active_trajs:
        shutil.copytree(cfg.policy_adapter, out_dir, dirs_exist_ok=True)
        rep = {
            "status": "SKIPPED_NO_ACTIVE_GROUPS",
            **grp_stats,
            "out_adapter_sha256": sha256_dir(out_dir),
        }
        rep_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return rep

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)

    prompt_cfg = json.loads(pathlib.Path(cfg.prompt_config_json).read_text(encoding="utf-8"))
    proc = AutoProcessor.from_pretrained(
        cfg.model_path, local_files_only=True, min_pixels=cfg.pixels, max_pixels=cfg.pixels
    )
    collate = Qwen3VLPolicyCollator(proc, prompt_cfg["prompt"])

    ckpt_dir = pathlib.Path(cfg.rollouts_dir) / "rloo_resume_ckpt"
    state_path = ckpt_dir / "state.pt"
    resuming = state_path.exists() and (ckpt_dir / "policy_adapter" / "adapter_config.json").exists()
    resume_state = torch.load(state_path, map_location="cpu", weights_only=False) if resuming else None

    base = Qwen3VLForConditionalGeneration.from_pretrained(
        cfg.model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    if cfg.fast_patch_embed:
        apply_fastpe(base, mode="gemm")
    policy_src = str(ckpt_dir / "policy_adapter") if resuming else cfg.policy_adapter
    model = PeftModel.from_pretrained(base, policy_src, adapter_name="policy", is_trainable=True)
    if not resuming:
        model.load_adapter(cfg.ref_adapter, adapter_name="ref", is_trainable=False)

    chunk_t0 = time.time()
    for tr_idx, tr in enumerate(active_trajs):
        tr["tr_idx"] = tr_idx
        ex = tr["examples"]
        tr["batches"] = [
            (len(ex[s : s + cfg.micro_batch_size]), collate(ex[s : s + cfg.micro_batch_size]))
            for s in range(0, len(ex), cfg.micro_batch_size)
        ]

    if resuming:
        for tr in active_trajs:
            idx = tr["tr_idx"]
            tr["ref_chunks"] = resume_state["ref_chunks"][idx]
            tr["old_chunks"] = resume_state["old_chunks"][idx]
    else:
        model.set_adapter("ref")
        model.eval()
        with torch.inference_mode():
            for tr in active_trajs:
                tr["ref_chunks"] = [
                    _model_tok_logp_T(model, {k: v.to("cuda") for k, v in cpu_b.items()}, cfg.temperature)[0]
                    .detach()
                    .cpu()
                    for _, cpu_b in tr["batches"]
                ]

        same_policy_ref = pathlib.Path(cfg.policy_adapter).resolve() == pathlib.Path(cfg.ref_adapter).resolve()
        if same_policy_ref:
            for tr in active_trajs:
                tr["old_chunks"] = tr["ref_chunks"]
        else:
            model.set_adapter("policy")
            model.eval()
            with torch.inference_mode():
                for tr in active_trajs:
                    tr["old_chunks"] = [
                        _model_tok_logp_T(model, {k: v.to("cuda") for k, v in cpu_b.items()}, cfg.temperature)[0]
                        .detach()
                        .cpu()
                        for _, cpu_b in tr["batches"]
                    ]

    model.set_adapter("policy")
    for n, p in model.named_parameters():
        p.requires_grad_(("lora_" in n and ".policy." in n) or ("lora_" in n and "ref" not in n))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params or any(p.requires_grad for n, p in model.named_parameters() if "visual" in n):
        raise RuntimeError("Unexpected trainable parameter configuration during PPO-RLOO update")

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    model.train()

    opt = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=0.01, fused=True)
    opt.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()

    ppo_epochs = max(1, int(cfg.ppo_epochs))
    tot_micros = ppo_epochs * sum(math.ceil(len(tr["examples"]) / cfg.micro_batch_size) for tr in active_trajs)
    gps = max(1, int(cfg.groups_per_step))

    if resuming:
        opt.load_state_dict(resume_state["opt"])
        start_ppo_ep = int(resume_state["next_ppo_ep"])
        tot_pg_loss = float(resume_state["tot_pg_loss"])
        tot_kl = float(resume_state["tot_kl"])
        max_kl = float(resume_state["max_kl"])
        tot_ratio = float(resume_state["tot_ratio"])
        max_ratio = float(resume_state["max_ratio"])
        tot_clip_frac = float(resume_state["tot_clip_frac"])
        grad_norms = list(resume_state["grad_norms"])
        first_step_ratio_checked = bool(resume_state["first_step_ratio_checked"])
        prior_gpu_seconds = float(resume_state["prior_gpu_seconds"])
        prior_peak_vram_gb = float(resume_state["prior_peak_vram_gb"])
    else:
        start_ppo_ep = 0
        tot_pg_loss, tot_kl, max_kl = 0.0, 0.0, 0.0
        tot_ratio, max_ratio, tot_clip_frac = 0.0, 0.0, 0.0
        grad_norms = []
        first_step_ratio_checked = False
        prior_gpu_seconds = 0.0
        prior_peak_vram_gb = 0.0

    def _save_resume(next_ep: int) -> None:
        tmp_dir = pathlib.Path(cfg.rollouts_dir) / "rloo_resume_ckpt_tmp"
        prev_dir = pathlib.Path(cfg.rollouts_dir) / "rloo_resume_ckpt_prev"
        for d in (tmp_dir, prev_dir):
            if d.exists():
                shutil.rmtree(d)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        _save_flat_policy_adapter(model, tmp_dir / "policy_adapter")
        cur_peak = round(max(prior_peak_vram_gb, torch.cuda.max_memory_allocated() / (1024**3)), 3)
        st = {
            "next_ppo_ep": next_ep,
            "opt": opt.state_dict(),
            "ref_chunks": {tr["tr_idx"]: tr["ref_chunks"] for tr in active_trajs},
            "old_chunks": {tr["tr_idx"]: tr["old_chunks"] for tr in active_trajs},
            "tot_pg_loss": tot_pg_loss,
            "tot_kl": tot_kl,
            "max_kl": max_kl,
            "tot_ratio": tot_ratio,
            "max_ratio": max_ratio,
            "tot_clip_frac": tot_clip_frac,
            "grad_norms": grad_norms,
            "first_step_ratio_checked": first_step_ratio_checked,
            "prior_gpu_seconds": round(prior_gpu_seconds + (time.time() - chunk_t0), 2),
            "prior_peak_vram_gb": cur_peak,
        }
        torch.save(st, tmp_dir / "state.pt")
        if ckpt_dir.exists():
            ckpt_dir.rename(prev_dir)
        tmp_dir.rename(ckpt_dir)
        if prev_dir.exists():
            shutil.rmtree(prev_dir)

    for ppo_ep in range(start_ppo_ep, ppo_epochs):
        random.Random(cfg.seed + ppo_ep).shuffle(active_groups)
        for gs in range(0, len(active_groups), gps):
            batch_groups = active_groups[gs : gs + gps]
            batch_trajs = [tr for grp in batch_groups for tr in grp]
            opt.zero_grad(set_to_none=True)
            for tr in batch_trajs:
                ex = tr["examples"]
                tr_refs, tr_olds = tr["ref_chunks"], tr["old_chunks"]
                adv = float(tr["advantage"])
                n_traj_steps = len(ex)
                for mb_idx, (chunk_len, cpu_b) in enumerate(tr["batches"]):
                    b = {k: v.to("cuda") for k, v in cpu_b.items()}
                    rlp = tr_refs[mb_idx].to("cuda")
                    olp = tr_olds[mb_idx].to("cuda")
                    plp, pmask, _ = _model_tok_logp_T(model, b, cfg.temperature)

                    step_out = ppo_clipped_rloo_step_loss(
                        plp,
                        olp,
                        rlp,
                        pmask,
                        adv,
                        clip_eps=cfg.clip_eps,
                        kl_beta=cfg.kl_beta,
                        first_step_check=not first_step_ratio_checked,
                    )
                    first_step_ratio_checked = True
                    loss = (step_out["total_per_sample"] * (chunk_len / float(n_traj_steps))).mean() / float(
                        len(batch_trajs)
                    )
                    if not torch.isfinite(loss):
                        raise RuntimeError("Non-finite PPO-RLOO loss")
                    loss.backward()

                    tot_pg_loss += float(step_out["pg_loss_per_sample"].mean().detach().item()) / float(tot_micros)
                    tot_kl += float(step_out["step_kl"].mean().detach().item()) / float(tot_micros)
                    max_kl = max(max_kl, float(step_out["step_kl"].max().detach().item()))
                    tot_ratio += step_out["mean_ratio"] / float(tot_micros)
                    max_ratio = max(max_ratio, step_out["max_ratio"])
                    tot_clip_frac += step_out["clip_frac"] / float(tot_micros)

            gn = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
            if not math.isfinite(gn):
                raise RuntimeError(f"Non-finite PPO-RLOO grad_norm: {gn}")
            grad_norms.append(gn)
            opt.step()
            opt.zero_grad(set_to_none=True)

        if (ppo_ep + 1) < ppo_epochs and (time.time() - chunk_t0) >= cfg.max_wall_seconds:
            _save_resume(ppo_ep + 1)
            return {"status": "PAUSED_FOR_RESUME", "next_ppo_ep": ppo_ep + 1}

    _save_flat_policy_adapter(model, out_dir)
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)

    report = {
        "status": "RLOO_PPO_UPDATED",
        "clip_eps": float(cfg.clip_eps),
        "ppo_epochs": ppo_epochs,
        **grp_stats,
        "groups_per_step": gps,
        "n_opt_steps": len(grad_norms),
        "mean_pg_loss": round(tot_pg_loss, 5),
        "mean_ratio": round(tot_ratio, 5),
        "max_ratio": round(max_ratio, 5),
        "clip_frac": round(tot_clip_frac, 5),
        "mean_kl": round(tot_kl, 5),
        "max_kl": round(max_kl, 5),
        "grad_norm": round(sum(grad_norms) / max(1, len(grad_norms)), 4),
        "max_grad_norm": round(max(grad_norms) if grad_norms else 0.0, 4),
        "out_adapter_sha256": sha256_dir(out_dir),
        "gpu_seconds": round(prior_gpu_seconds + (time.time() - chunk_t0), 2),
        "peak_vram_gb": round(max(prior_peak_vram_gb, torch.cuda.max_memory_allocated() / (1024**3)), 3),
    }
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="V7 PPO-clipped Online RLOO trainer.")
    parser.add_argument("--rollouts-dir", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--prompt-config", required=True)
    parser.add_argument("--policy-adapter", required=True)
    parser.add_argument("--ref-adapter", required=True)
    parser.add_argument("--out-adapter", required=True)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-steps", type=int, default=35)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--groups-per-step", type=int, default=3)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--pixels", type=int, default=131072)
    parser.add_argument("--max-wall-seconds", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--no-fast-patch-embed", action="store_true")
    args = parser.parse_args(argv)

    cfg = PPORLOOConfig(
        rollouts_dir=args.rollouts_dir,
        model_path=args.model_path,
        prompt_config_json=args.prompt_config,
        policy_adapter=args.policy_adapter,
        ref_adapter=args.ref_adapter,
        out_adapter=args.out_adapter,
        temperature=args.temperature,
        max_steps=args.max_steps,
        clip_eps=args.clip_eps,
        kl_beta=args.kl_beta,
        lr=args.lr,
        groups_per_step=args.groups_per_step,
        ppo_epochs=args.ppo_epochs,
        micro_batch_size=args.micro_batch_size,
        pixels=args.pixels,
        max_wall_seconds=args.max_wall_seconds,
        seed=args.seed,
        fast_patch_embed=not args.no_fast_patch_embed,
    )
    report = run_ppo_rloo_update(cfg)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
