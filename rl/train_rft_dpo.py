"""V6 LoRA Post-Training: Rejection Fine-Tuning (RFT) and Length-Normalized Tree-DPO.

Preserves the historical V6 implementation evaluated in ``results/v6_rl_summary.json``
(including token-count length-normalized DPO log-probabilities + chosen NLL +
interleaved RFT regularization; see ``docs/LIMITATIONS.md`` for post-hoc analysis of
the shared-prefix residual under length normalization).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import pathlib
import random
import shutil
import time
from typing import Any, Sequence

from fastpe import apply_fastpe
from policy.collator import Qwen3VLPolicyCollator
from policy.train_policy_sft import sha256_dir


@dataclass(frozen=True)
class V6LoraTrainConfig:
    """Configuration for V6 RFT or Length-Normalized Tree-DPO LoRA training."""

    mode: str
    run_name: str
    model_path: str
    init_adapter: str
    prompt_config_json: str
    rft_jsonl: str
    output_dir: str
    dpo_jsonl: str = ""
    dev_jsonl: str = ""
    epochs: int = 2
    micro_batch_size: int = 4
    grad_accum: int = 4
    lr: float = 2e-5
    beta: float = 2.0
    lambda_nll: float = 0.25
    sft_reg_weight: float = 0.25
    pixels: int = 131072
    seed: int = 20261126
    fast_patch_embed: bool = True


def sequence_logp(
    logits: Any,
    labels: Any,
) -> tuple[Any, Any, Any]:
    """Compute per-sample summed logp, token-count-normalized mean logp, and valid token counts."""
    import torch.nn.functional as F

    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    safe_labels = shift_labels.clamp(min=0)
    log_probs = F.log_softmax(shift_logits, dim=-1)
    tok_logp = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1) * mask.float()
    sum_logp = tok_logp.sum(dim=-1)
    n_tok = mask.sum(dim=-1).clamp(min=1).float()
    mean_logp = sum_logp / n_tok
    return sum_logp, mean_logp, n_tok


def length_norm_dpo_loss(
    chosen_mean_logp: Any,
    rejected_mean_logp: Any,
    ref_chosen_mean_logp: Any,
    ref_rejected_mean_logp: Any,
    *,
    beta: float = 2.0,
    lambda_nll: float = 0.25,
) -> dict[str, Any]:
    """Compute the V6 length-normalized DPO loss with RPO-style chosen NLL regularization."""
    import torch.nn.functional as F

    logits_diff = float(beta) * (
        (chosen_mean_logp - ref_chosen_mean_logp)
        - (rejected_mean_logp - ref_rejected_mean_logp)
    )
    dpo_loss = -F.logsigmoid(logits_diff).mean()
    chosen_nll = -chosen_mean_logp.mean()
    total = dpo_loss + float(lambda_nll) * chosen_nll
    return {
        "loss": total,
        "dpo_loss": dpo_loss,
        "chosen_nll": chosen_nll,
        "logits_diff": logits_diff,
        "pref_acc": (logits_diff > 0).float().mean(),
    }


def _model_seq_logp(model: Any, batch: dict[str, Any]) -> tuple[Any, Any, Any]:
    model_inputs = {k: v for k, v in batch.items() if k != "labels"}
    logits = model(**model_inputs, use_cache=False).logits
    return sequence_logp(logits, batch["labels"])


def run_v6_lora_training(cfg: V6LoraTrainConfig) -> dict[str, Any]:
    """Execute V6 RFT or Length-Normalized Tree-DPO LoRA training starting from a SFT/RFT adapter."""
    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, get_cosine_schedule_with_warmup

    if cfg.mode not in ("rft", "tree_dpo"):
        raise ValueError(f"Unsupported mode: {cfg.mode}")

    run_dir = pathlib.Path(cfg.output_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)

    prompt_cfg = json.loads(pathlib.Path(cfg.prompt_config_json).read_text(encoding="utf-8"))
    proc = AutoProcessor.from_pretrained(
        cfg.model_path, local_files_only=True, min_pixels=cfg.pixels, max_pixels=cfg.pixels
    )
    collate = Qwen3VLPolicyCollator(proc, prompt_cfg["prompt"])

    rft_rows = [
        json.loads(x) for x in pathlib.Path(cfg.rft_jsonl).read_text(encoding="utf-8").splitlines() if x.strip()
    ]
    dpo_rows = (
        [
            json.loads(x)
            for x in pathlib.Path(cfg.dpo_jsonl).read_text(encoding="utf-8").splitlines()
            if x.strip()
        ]
        if cfg.mode == "tree_dpo" and cfg.dpo_jsonl
        else []
    )
    dev_rows = (
        [
            json.loads(x)
            for x in pathlib.Path(cfg.dev_jsonl).read_text(encoding="utf-8").splitlines()
            if x.strip()
        ]
        if cfg.dev_jsonl
        else []
    )

    base = Qwen3VLForConditionalGeneration.from_pretrained(
        cfg.model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    if cfg.fast_patch_embed:
        apply_fastpe(base, mode="gemm")
    model = PeftModel.from_pretrained(base, cfg.init_adapter, adapter_name="default", is_trainable=True)

    # Precompute frozen reference mean_logp before parameter updates (zero extra VRAM during training).
    ref_chosen_mean: list[float] = []
    ref_rejected_mean: list[float] = []
    if cfg.mode == "tree_dpo":
        if not dpo_rows:
            raise RuntimeError("dpo_rows is empty for tree_dpo mode")
        model.eval()
        with torch.inference_mode():
            for i in range(0, len(dpo_rows), cfg.micro_batch_size):
                chunk = dpo_rows[i : i + cfg.micro_batch_size]
                c_examples = [{**r, "tool_call_v2": r["chosen_tool_call_v2"]} for r in chunk]
                r_examples = [{**r, "tool_call_v2": r["rejected_tool_call_v2"]} for r in chunk]
                bc = {k: v.to("cuda") for k, v in collate(c_examples).items()}
                br = {k: v.to("cuda") for k, v in collate(r_examples).items()}
                _, cm, _ = _model_seq_logp(model, bc)
                _, rm, _ = _model_seq_logp(model, br)
                ref_chosen_mean.extend(cm.detach().cpu().tolist())
                ref_rejected_mean.extend(rm.detach().cpu().tolist())

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    model.train()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params or any(p.requires_grad for n, p in model.named_parameters() if "visual" in n):
        raise RuntimeError("Unexpected trainable parameter configuration (vision tower must remain frozen)")

    n_items = len(rft_rows) if cfg.mode == "rft" else len(dpo_rows)
    micros_per_epoch = math.ceil(n_items / cfg.micro_batch_size)
    steps_per_epoch = max(1, math.ceil(micros_per_epoch / cfg.grad_accum))
    total_steps = steps_per_epoch * cfg.epochs

    opt = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=0.01, fused=True)
    sched = get_cosine_schedule_with_warmup(
        opt, num_warmup_steps=max(2, total_steps // 10), num_training_steps=total_steps
    )

    @torch.inference_mode()
    def _eval_dev_nll() -> float | None:
        if not dev_rows:
            return None
        model.eval()
        tot_loss_tok, tot_tok = 0.0, 0
        for s in range(0, len(dev_rows), 8):
            b = collate(dev_rows[s : s + 8])
            nt = int((b["labels"] != -100).sum().item())
            out = model(**{k: v.to("cuda") for k, v in b.items()}, use_cache=False)
            tot_loss_tok += float(out.loss.item()) * nt
            tot_tok += nt
        model.train()
        return round(tot_loss_tok / max(1, tot_tok), 5)

    torch.cuda.reset_peak_memory_stats()
    init_dev_nll = _eval_dev_nll()
    t0 = time.time()
    global_step = 0
    dev_evals: list[dict[str, Any]] = []
    if init_dev_nll is not None:
        dev_evals.append({"epoch": 0, "step": 0, "dev_nll_loss": init_dev_nll})
    epoch_adapters: dict[str, dict[str, str]] = {}

    with (run_dir / "train_log.jsonl").open("w", encoding="utf-8") as logf:
        for epoch in range(cfg.epochs):
            rng = random.Random(cfg.seed + epoch)
            order = list(range(n_items))
            rng.shuffle(order)
            micros = [order[i : i + cfg.micro_batch_size] for i in range(0, len(order), cfg.micro_batch_size)]

            rft_order = list(range(len(rft_rows)))
            rng.shuffle(rft_order)
            rft_cursor = 0

            for g_start in range(0, len(micros), cfg.grad_accum):
                group = micros[g_start : g_start + cfg.grad_accum]
                opt.zero_grad(set_to_none=True)
                g_loss = 0.0
                metrics_acc = {"dpo_loss": 0.0, "chosen_nll": 0.0, "sft_loss": 0.0, "pref_acc": 0.0, "margin": 0.0}
                for mb in group:
                    if cfg.mode == "rft":
                        b = collate([rft_rows[idx] for idx in mb])
                        out = model(**{k: v.to("cuda") for k, v in b.items()}, use_cache=False)
                        (out.loss / len(group)).backward()
                        val = float(out.loss.detach().item())
                        g_loss += val / len(group)
                        metrics_acc["sft_loss"] += val / len(group)
                    else:
                        chunk = [dpo_rows[idx] for idx in mb]
                        rc_ref = torch.tensor(
                            [ref_chosen_mean[idx] for idx in mb], device="cuda", dtype=torch.float32
                        )
                        rr_ref = torch.tensor(
                            [ref_rejected_mean[idx] for idx in mb], device="cuda", dtype=torch.float32
                        )
                        c_ex = [{**r, "tool_call_v2": r["chosen_tool_call_v2"]} for r in chunk]
                        r_ex = [{**r, "tool_call_v2": r["rejected_tool_call_v2"]} for r in chunk]
                        bc = {k: v.to("cuda") for k, v in collate(c_ex).items()}
                        br = {k: v.to("cuda") for k, v in collate(r_ex).items()}

                        _, cm_pol, _ = _model_seq_logp(model, bc)
                        _, rm_pol, _ = _model_seq_logp(model, br)
                        dpo_out = length_norm_dpo_loss(
                            cm_pol,
                            rm_pol,
                            rc_ref,
                            rr_ref,
                            beta=cfg.beta,
                            lambda_nll=cfg.lambda_nll,
                        )
                        mb_loss = dpo_out["loss"]

                        sft_val = 0.0
                        if rft_rows and cfg.sft_reg_weight > 0.0:
                            r_idx = [rft_order[(rft_cursor + j) % len(rft_order)] for j in range(len(mb))]
                            rft_cursor = (rft_cursor + len(mb)) % len(rft_order)
                            b_sft = {k: v.to("cuda") for k, v in collate([rft_rows[j] for j in r_idx]).items()}
                            sft_l = model(**b_sft, use_cache=False).loss
                            mb_loss = mb_loss + cfg.sft_reg_weight * sft_l
                            sft_val = float(sft_l.detach().item())

                        (mb_loss / len(group)).backward()
                        g_loss += float(mb_loss.detach().item()) / len(group)
                        metrics_acc["dpo_loss"] += float(dpo_out["dpo_loss"].detach().item()) / len(group)
                        metrics_acc["chosen_nll"] += float(dpo_out["chosen_nll"].detach().item()) / len(group)
                        metrics_acc["sft_loss"] += sft_val / len(group)
                        metrics_acc["pref_acc"] += float(dpo_out["pref_acc"].detach().item()) / len(group)
                        metrics_acc["margin"] += float(dpo_out["logits_diff"].mean().detach().item()) / len(group)

                gn = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
                if not math.isfinite(gn):
                    raise RuntimeError(f"Non-finite grad_norm at step={global_step}")
                opt.step()
                sched.step()
                global_step += 1
                rec = {
                    "step": global_step,
                    "total_steps": total_steps,
                    "epoch": epoch + 1,
                    "loss": round(g_loss, 5),
                    "grad_norm": round(gn, 4),
                    **{k: round(v, 4) for k, v in metrics_acc.items()},
                }
                logf.write(json.dumps(rec) + "\n")
                logf.flush()

            dev_nll = _eval_dev_nll()
            if dev_nll is not None:
                dev_evals.append({"epoch": epoch + 1, "step": global_step, "dev_nll_loss": dev_nll})
            ep_dir = run_dir / f"adapter_epoch_{epoch + 1}"
            if ep_dir.exists():
                shutil.rmtree(ep_dir)
            model.save_pretrained(ep_dir, safe_serialization=True)
            epoch_adapters[f"epoch_{epoch + 1}"] = {"path": str(ep_dir), "sha256": sha256_dir(ep_dir)}

    final_dir = run_dir / "final_adapter"
    if final_dir.exists():
        shutil.rmtree(final_dir)
    shutil.copytree(run_dir / f"adapter_epoch_{cfg.epochs}", final_dir)
    manifest = {
        "run_name": cfg.run_name,
        "mode": cfg.mode,
        "optimizer_steps": global_step,
        "dev_evals": dev_evals,
        "epoch_adapters": epoch_adapters,
        "final_adapter_path": str(final_dir),
        "final_adapter_sha256": sha256_dir(final_dir),
        "gpu_seconds": round(time.time() - t0, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
    }
    (run_dir / "train_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train V6 RFT or Length-Normalized Tree-DPO LoRA.")
    parser.add_argument("--mode", choices=("rft", "tree_dpo"), required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--init-adapter", required=True)
    parser.add_argument("--prompt-config", required=True)
    parser.add_argument("--rft-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dpo-jsonl", default="")
    parser.add_argument("--dev-jsonl", default="")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--lambda-nll", type=float, default=0.25)
    parser.add_argument("--sft-reg-weight", type=float, default=0.25)
    parser.add_argument("--pixels", type=int, default=131072)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--no-fast-patch-embed", action="store_true")
    args = parser.parse_args(argv)

    cfg = V6LoraTrainConfig(
        mode=args.mode,
        run_name=args.run_name,
        model_path=args.model_path,
        init_adapter=args.init_adapter,
        prompt_config_json=args.prompt_config,
        rft_jsonl=args.rft_jsonl,
        output_dir=args.output_dir,
        dpo_jsonl=args.dpo_jsonl,
        dev_jsonl=args.dev_jsonl,
        epochs=args.epochs,
        micro_batch_size=args.micro_batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        beta=args.beta,
        lambda_nll=args.lambda_nll,
        sft_reg_weight=args.sft_reg_weight,
        pixels=args.pixels,
        seed=args.seed,
        fast_patch_embed=not args.no_fast_patch_embed,
    )
    manifest = run_v6_lora_training(cfg)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
