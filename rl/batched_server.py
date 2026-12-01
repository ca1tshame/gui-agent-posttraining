"""Dynamic micro-batched Qwen3-VL HTTP policy server for V6 concurrent rollouts & tree branching.

Supports:
- ``POST /predict``           Dynamic micro-batching across concurrent browser workers (left-padded)
- ``POST /sample_candidates`` Single-image batched candidate sampling (``num_return_sequences=N``)
- ``GET  /health``            Liveness & config check
- ``GET  /stats``             Real-time batching efficiency and GPU memory statistics
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import pathlib
import queue
import threading
import time
from typing import Any, Sequence

from fastpe import apply_fastpe
from policy.collator import Qwen3VLPolicyCollator
from protocols.qwen_computer_use_v2 import TOOL_SCHEMA


@dataclass(frozen=True)
class BatchedPolicyServerConfig:
    """Runtime configuration for dynamic micro-batched Qwen3-VL policy serving."""

    model_path: str
    prompt_config_json: str
    policy_adapter: str = ""
    host: str = "127.0.0.1"
    port: int = 39950
    max_new_tokens: int = 128
    max_batch_size: int = 4
    batch_wait_ms: int = 60
    pixels: int = 131072
    fast_patch_embed: bool = True


def strip_eos(text: str) -> str:
    """Remove trailing ``<|endoftext|>`` sentinel if emitted by tokenizer decode."""
    if text.endswith("<|endoftext|>"):
        return text[: -len("<|endoftext|>")]
    return text


def build_generate_kwargs(
    *,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    pad_token_id: int | None,
) -> dict[str, Any]:
    """Construct ``model.generate`` kwargs, explicitly resetting ``top_k=0`` when ``top_p>=1.0``."""
    temp = float(temperature or 0.0)
    do_sample = temp > 0.0
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        "use_cache": True,
        "do_sample": do_sample,
        "pad_token_id": pad_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temp
        tp = float(top_p)
        gen_kwargs["top_p"] = tp
        # Override Qwen3-VL generation_config.json default top_k=20 under pure temperature sampling.
        if tp >= 1.0:
            gen_kwargs["top_k"] = 0
    return gen_kwargs


def subgroup_predict_requests(
    jobs: Sequence[Any],
    default_max_new_tokens: int = 128,
) -> dict[tuple[float, float, int], list[Any]]:
    """Group queued predict requests by exact ``(temperature, top_p, max_new_tokens)`` tuple."""
    subgroups: dict[tuple[float, float, int], list[Any]] = {}
    for job in jobs:
        req = job["req"] if isinstance(job, dict) and "req" in job else getattr(job, "req", job)
        temp = round(float(req.get("temperature", 0.0) or 0.0), 4)
        top_p_raw = req.get("top_p", 0.9)
        top_p = round(float(top_p_raw if top_p_raw is not None else 0.9), 4)
        max_new = int(req.get("max_new_tokens", default_max_new_tokens))
        subgroups.setdefault((temp, top_p, max_new), []).append(job)
    return subgroups


@dataclass
class _PredictJob:
    req: dict[str, Any]
    fut: Future[dict[str, Any]]


def serve_batched_policy(cfg: BatchedPolicyServerConfig) -> None:
    """Start dynamic micro-batched Qwen3-VL HTTP server on ``(cfg.host, cfg.port)``."""
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    prompt_cfg = json.loads(pathlib.Path(cfg.prompt_config_json).read_text(encoding="utf-8"))
    if int(prompt_cfg.get("pixels", cfg.pixels)) != cfg.pixels:
        raise ValueError(
            f"Prompt config pixels={prompt_cfg.get('pixels')} does not match cfg.pixels={cfg.pixels}"
        )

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

    pol_path = cfg.policy_adapter.strip() or None
    if pol_path:
        model: Any = PeftModel.from_pretrained(base, pol_path, adapter_name="policy", is_trainable=False)
        model.set_adapter("policy")
    else:
        model = base
    model.eval()
    torch.cuda.reset_peak_memory_stats()

    stats_lock = threading.Lock()
    stats: dict[str, Any] = {
        "predict_requests": 0,
        "predict_batches": 0,
        "predict_batch_sizes": [],
        "predict_total_s": 0.0,
        "candidate_requests": 0,
        "candidate_total_s": 0.0,
    }
    gpu_lock = threading.Lock()
    job_q: queue.Queue[_PredictJob] = queue.Queue()

    def _build_pre_and_img(req: dict[str, Any]):
        sample = {
            "before_image": str(req["image_path"]),
            "instruction": req["instruction"],
            "visible_history": list(req.get("visible_history") or [])[-4:],
            "visible_feedback": str(req.get("visible_feedback") or ""),
        }
        im, msg = collate.build_messages(sample)
        pre = proc.apply_chat_template(msg, tools=[TOOL_SCHEMA], tokenize=False, add_generation_prompt=True)
        return pre, im

    def _run_predict_batch(jobs: list[_PredictJob]) -> None:
        subgroups = subgroup_predict_requests(jobs, default_max_new_tokens=cfg.max_new_tokens)
        for (temp, top_p, max_new), grp in subgroups.items():
            t0 = time.perf_counter()
            try:
                ims, pres = [], []
                for job in grp:
                    pre, im = _build_pre_and_img(job.req)
                    pres.append(pre)
                    ims.append(im)
                proc.tokenizer.padding_side = "left"
                inputs = proc(text=pres, images=ims, padding=True, return_tensors="pt")
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
                padded_len = int(inputs["input_ids"].shape[1])
                gen_kwargs = build_generate_kwargs(
                    temperature=temp,
                    top_p=top_p,
                    max_new_tokens=max_new,
                    pad_token_id=proc.tokenizer.pad_token_id,
                )

                with gpu_lock, torch.inference_mode():
                    out_ids = model.generate(**inputs, **gen_kwargs)
                lat = time.perf_counter() - t0

                pad_id = proc.tokenizer.pad_token_id
                for idx, job in enumerate(grp):
                    gen_ids = out_ids[idx, padded_len:]
                    non_pad = gen_ids[gen_ids != pad_id] if pad_id is not None else gen_ids
                    raw = strip_eos(proc.tokenizer.decode(non_pad, skip_special_tokens=False))
                    prompt_toks = int(inputs["attention_mask"][idx].sum().item())
                    job.fut.set_result(
                        {
                            "raw": raw,
                            "latency_s": round(lat, 4),
                            "batch_size": len(grp),
                            "prompt_tokens": prompt_toks,
                            "gen_tokens": int(non_pad.shape[0]),
                        }
                    )

                with stats_lock:
                    stats["predict_requests"] += len(grp)
                    stats["predict_batches"] += 1
                    stats["predict_batch_sizes"].append(len(grp))
                    stats["predict_total_s"] += lat
            except Exception as exc:
                for job in grp:
                    if not job.fut.done():
                        job.fut.set_exception(exc)

    def _batch_worker() -> None:
        wait_s = max(0.001, cfg.batch_wait_ms / 1000.0)
        while True:
            first = job_q.get()
            batch = [first]
            deadline = time.monotonic() + wait_s
            while len(batch) < cfg.max_batch_size:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                try:
                    batch.append(job_q.get(timeout=rem))
                except queue.Empty:
                    break
            _run_predict_batch(batch)

    threading.Thread(target=_batch_worker, daemon=True).start()

    def sample_candidates_one(req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        n_cand = max(1, int(req.get("n_candidates", 6)))
        temp = float(req.get("temperature", 0.9) or 0.9)
        top_p_raw = req.get("top_p", 0.95)
        top_p = float(top_p_raw if top_p_raw is not None else 0.95)
        max_new = int(req.get("max_new_tokens", cfg.max_new_tokens))
        pre, im = _build_pre_and_img(req)
        inputs = proc(text=[pre], images=[im], padding=False, return_tensors="pt")
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
        prompt_len = int(inputs["input_ids"].shape[1])
        gen_kwargs = build_generate_kwargs(
            temperature=temp,
            top_p=top_p,
            max_new_tokens=max_new,
            pad_token_id=proc.tokenizer.pad_token_id,
        )
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = temp
        gen_kwargs["num_return_sequences"] = n_cand
        with gpu_lock, torch.inference_mode():
            out_ids = model.generate(**inputs, **gen_kwargs)
        lat = time.perf_counter() - t0
        pad_id = proc.tokenizer.pad_token_id
        cands = []
        for idx in range(n_cand):
            gen_ids = out_ids[idx, prompt_len:]
            if pad_id is not None:
                gen_ids = gen_ids[gen_ids != pad_id]
            cands.append(strip_eos(proc.tokenizer.decode(gen_ids, skip_special_tokens=False)))
        with stats_lock:
            stats["candidate_requests"] += 1
            stats["candidate_total_s"] += lat
        return {
            "candidates": cands,
            "n_candidates": n_cand,
            "temperature": temp,
            "top_p": top_p,
            "latency_s": round(lat, 4),
        }

    print(
        json.dumps(
            {
                "status": "READY",
                "host": cfg.host,
                "port": cfg.port,
                "policy_adapter": pol_path,
                "patch_embed_linear": bool(cfg.fast_patch_embed),
                "max_batch_size": cfg.max_batch_size,
                "batch_wait_ms": cfg.batch_wait_ms,
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
            }
        ),
        flush=True,
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps(
                    {
                        "ok": True,
                        "has_policy_adapter": bool(pol_path),
                        "patch_embed_linear": bool(cfg.fast_patch_embed),
                        "max_batch_size": cfg.max_batch_size,
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/stats":
                with stats_lock:
                    bs = stats["predict_batch_sizes"]
                    n_req = stats["predict_requests"]
                    n_bat = stats["predict_batches"]
                    snap = {
                        "predict_requests": n_req,
                        "predict_batches": n_bat,
                        "mean_batch_size": round(n_req / max(1, n_bat), 3),
                        "max_observed_batch_size": max(bs) if bs else 0,
                        "mean_batch_latency_s": round(stats["predict_total_s"] / max(1, n_bat), 4),
                        "candidate_requests": stats["candidate_requests"],
                        "mean_candidate_latency_s": round(
                            stats["candidate_total_s"] / max(1, stats["candidate_requests"]), 4
                        ),
                        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
                        "alloc_vram_gb": round(torch.cuda.memory_allocated() / (1024**3), 3),
                    }
                body = json.dumps(snap).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            if self.path not in ("/predict", "/sample_candidates"):
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/predict":
                fut: Future[dict[str, Any]] = Future()
                job_q.put(_PredictJob(req=req, fut=fut))
                res = fut.result(timeout=300)
            else:
                res = sample_candidates_one(req)
            body = json.dumps(res, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    ThreadingHTTPServer((cfg.host, cfg.port), Handler).serve_forever()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Dynamic micro-batched Qwen3-VL HTTP policy server (/predict & /sample_candidates)."
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--prompt-config", required=True)
    parser.add_argument("--policy-adapter", default="")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=39950)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-batch-size", type=int, default=4)
    parser.add_argument("--batch-wait-ms", type=int, default=60)
    parser.add_argument("--pixels", type=int, default=131072)
    parser.add_argument("--no-fast-patch-embed", action="store_true")
    args = parser.parse_args(argv)

    cfg = BatchedPolicyServerConfig(
        model_path=args.model_path,
        prompt_config_json=args.prompt_config,
        policy_adapter=args.policy_adapter,
        host=args.host,
        port=args.port,
        max_new_tokens=args.max_new_tokens,
        max_batch_size=args.max_batch_size,
        batch_wait_ms=args.batch_wait_ms,
        pixels=args.pixels,
        fast_patch_embed=not args.no_fast_patch_embed,
    )
    serve_batched_policy(cfg)


if __name__ == "__main__":
    main()
