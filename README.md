<div align="center">

# GUI Agent Post-Training

**Qwen3-VL Policy Learning (SFT, RFT & Online RLOO), Process Verification & Efficient Inference**

[**English**](README.md) · [**简体中文**](README_CN.md)

<p>
  <a href="https://github.com/ca1tshame/gui-agent-posttraining/actions/workflows/ci.yml"><img src="https://github.com/ca1tshame/gui-agent-posttraining/actions/workflows/ci.yml/badge.svg" alt="CI Status" /></a>
  <img src="https://img.shields.io/badge/Backbone-Qwen3--VL--8B-blue" alt="Qwen3-VL-8B" />
  <img src="https://img.shields.io/badge/Dev--19_RFT-12%2F19_(63.2%25)-2563eb" alt="OpenApps Dev-19 12/19" />
  <img src="https://img.shields.io/badge/OpenApps_Heldout-7%2F12_(p%3D0.016)-indigo" alt="OpenApps Heldout 7/12" />
  <img src="https://img.shields.io/badge/fastPE-5.75x_Train_%7C_50.8x_Infer-teal" alt="fastPE Speedup" />
  <img src="https://img.shields.io/badge/License-Apache--2.0-lightgrey" alt="Apache-2.0" />
</p>

<p>
  <a href="#visual-overview">Overview</a> •
  <a href="#key-highlights">Highlights</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#selected-results">Results</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="#documentation">Documentation</a>
</p>

</div>

---

An end-to-end post-training, transition verification, and operator-acceleration codebase built around **`Qwen3-VL-8B-Instruct`** for closed-loop desktop GUI agents *(previously developed under `GUI-Transition-Verifier`)*.

> **Companion Project:** [**MiniMind-O Action**](https://github.com/ca1tshame/minimind-o-action) — explores the complementary lightweight side with a **63.9M from-scratch language backbone** (`3.61B` tokens) + frozen SigLIP2 (`5/6-Tile Focus Crop`).

---

## Visual Overview

<p align="center">
  <img src="assets/benchmark_overview.png" alt="Summary of Policy SFT, Safety & Verifier Adaptation, and fastPE Speedups" width="96%" />
</p>

> *Figure above summarizes verified metrics from [`results/`](results/) (under separate evaluation configurations; not a live rollout recording). Live OpenApps rollout GIFs can be assembled directly from cluster episode traces via [`tools/record_openapps_gif.py`](tools/record_openapps_gif.py).*

---

## Key Highlights

* **Closed-Loop Policy SFT & Semantic Tree-Branching RFT (`rl/`, `policy/`)**: Curates `4,534` leakage-isolated trajectories for LM-only LoRA SFT (`M3`: `0/19 → 10/19 [52.63%]` Dev, `0/12 → 7/12 [58.33%, p=0.016]` Heldout-12). In V6 (`v0.3.0`), concurrent SQLite-isolated rollouts (`17.87–18.32 GiB` peak VRAM) + action-type-aware DOM semantic deduplication prune **`69.14%` (`112/162`)** single-semantic branch probes and rescue **`18/64`** rollouts; **Rejection Fine-Tuning (`V6-RFT Ep2`)** lifts Dev-19 to **`12/19 (63.16%)`** (`2W/0L`, `0` invalid, `0` repeat) and one-shot blind `Fresh-Holdout-14` from `4/14 →` **`5/14 (35.71%)`**.
* **Single-GPU Online RLOO & Negative-Result Transparency (`rl/`)**: Runs two-phase single-base dual-LoRA Online RLOO (`K3` KL, `20.04 GiB` peak VRAM on `Qwen3-VL-8B`), reaching **`42/55` (`76.36%`)** subtasks and **`4.42%`** fewer Dev steps (`407 → 389`, `7` optimizer steps), while **honestly preserving negative results**: small-sample length-normalized `Tree-DPO` (`27` pairs) regressed (`7/19` standalone, `10–11/19` post-RFT), motivating our root-cause analysis of length-normalized shared-prefix residuals.
* **Safety Verification & Process Reward Modeling (`policy/`, `training/`, `prm/`)**: Fixes `batch=1` class-weight cancellation and introduces cross-term-free `Adapter Soup`, lifting 5-class RSWT Macro-F1 from `47.09% →` **`68.77%`** (`0/265` benign false alarms); trains a 4-class PRM (`81.04%` Macro-F1) and adapts transition verification to OpenApps (`0.14%` valid-step false alarm).
* **Single-Base Dual-LoRA Routing & Fail-Closed Control**: Serves co-resident adapters on one frozen `Qwen3-VL-8B` backbone paired with a 7-state non-idempotent guard (`24/24` controlled multi-step tasks).
* **`fastPE` Operator & Cascade Acceleration (`fastpe/`)**: Rewrites non-overlapping 3D patch `nn.Conv3d` as algebraic-equivalent `F.linear`, delivering **`5.75×`** training microbatch speedup and **`50.8×`** P50 safety inference speedup (`24.12×` under an Alert-Safe Cascade with zero missed hijack alerts).

---

## Architecture

```mermaid
flowchart LR
    A["Data Curation &amp; Leak Guard"] --> B["Qwen3-VL Policy LoRA SFT (M3)"]
    B --> C["Concurrent Micro-Batched Rollout"]
    C --> D["Semantic Tree-Branching &amp; RFT / DPO"]
    B --> E["Dual-LoRA Online RLOO &amp; Verifier"]
    D --> E
    E --> F["Evaluation &amp; Statistical Audit"]

    G["Vision Patch Projection<br/>Conv3d → F.linear (fastPE)"] -.->|"5.75x Train / 50.8x Infer"| B
    G -.->|"2.6s Batched Server"| C
```

---

## Selected Results

| Benchmark / Capability | Baseline | Ours | Scope &amp; Key Qualifier |
| --- | --- | --- | --- |
| **OpenApps Dev (`n=19`)** | `10/19` (`M3 SFT`, `37/55` sub) | **`12/19` (`63.16%`, `V6-RFT Ep2`)** | `40/55` subtasks, `2W/0L` vs `M3` (`p=0.5`); `RLOO R1` peaks at `42/55` subtasks (`11/19`, `389` steps); `M0`: `0/19` |
| **OpenApps Heldout-12 (`n=12`)** | `0/12` (`0.00%`, `M0`) | **`7/12` (`58.33%`, `M3 SFT`)** | One-shot V5 frozen run (`0` test tuning), `p=0.016` vs `M0` |
| **OpenApps Fresh-Holdout-14 (`n=14`)** | `4/14` (`28.57%`, `M3 SFT`) | **`5/14` (`35.71%`, `V6-RFT Ep2`)** | One-shot V6 blind run (`seed=919`), `1W/0L` (`p=1.0`, `n=14`, non-significant); per-task vectors withheld |
| **Semantic Tree-Branching (`n=162` probes)** | Naive jitter forks (`73.3%` ±2–7px) | **`69.14%` pruned (`112/162`)** | `50` multi-semantic forks (`18/64` rescued); joint `RFT+replay` drives gain (`Tree-DPO` regressed; see [Limitations](docs/LIMITATIONS.md)) |
| **RSWT 5-Class Safety (`n=966`)** | `47.09%` Macro-F1 | **`68.77%` Macro-F1** | `Adapter Soup`; `0/265` benign false alarms |
| **OpenApps Transition Verifier (`n=936`)** | `66%–90%` valid-step FP | **`0.14%` valid-step FP** | Valid-progress steps only; low Class-C recall (`7.5%`) &amp; neutral online Arm C (see [Limitations](docs/LIMITATIONS.md)) |
| **`fastPE` (`Conv3d → F.linear`)** | `32.91s` train / `7,524.8 ms` P50 | **`5.75×` train / `50.8×` P50** | Separate policy-train (`grad_cos_sim=0.9768`) and RSWT-infer configs; Alert-Safe Cascade `24.12×` |

---

## Quickstart

CPU unit tests and statistical recomputation run out-of-the-box in ~5 seconds (no GPU or checkpoints required):

```bash
git clone https://github.com/ca1tshame/gui-agent-posttraining.git
cd gui-agent-posttraining
python -m venv .venv
# Windows: .venv\Scripts\activate   |   POSIX: source .venv/bin/activate
pip install -r requirements.txt

python -B tools/audit_repo.py                  # Repo hygiene & leakage-safety audit
python -B -m pytest -p no:cacheprovider -v     # CPU unit & regression tests
python -B -m eval.v5_recompute                 # Recompute V5 Wilson CIs, McNemar p & F1 from results/
python -B -m eval.v6_recompute                 # Recompute V6 RL, tree-branching & Fresh-Holdout-14 metrics
```

> GPU training, Dual-LoRA serving, and live OpenApps evaluation require local `Qwen/Qwen3-VL-8B-Instruct` weights (`pip install ".[all]"`) and an external Playwright + BrowserGym + OpenApps setup; full commands are documented in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

---

## Documentation

- [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md): Full V5/V6 ablations (SFT, Semantic Tree-Branching RFT/DPO, Online RLOO), Fresh-Holdout-14 blind comparison, Dev-936 confusion matrices, `fastPE` parity benchmarks, and GPU launch commands.
- [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md): Root-cause audits of length-normalized DPO shared-prefix residuals, Online RLOO easy-pool efficiency skew, RFT joint-training boundaries, `batch=1` class-weight cancellation, online Verifier neutrality, and small-sample Wilson CIs.
- [`results/`](results/): Anonymized benchmark JSON summaries verified by [`eval/v5_recompute.py`](eval/v5_recompute.py) and [`eval/v6_recompute.py`](eval/v6_recompute.py).

**License:** Apache-2.0 ([`LICENSE`](LICENSE)). Model weights and screenshots are not redistributed; OpenApps experiments are subject to CC BY-NC 4.0.
