<div align="center">

# GUI Agent Post-Training

**Qwen3-VL Policy Learning (SFT, RFT & PPO-Clipped Online RLOO), Process Verification & Efficient Inference**

[**English**](README.md) · [**简体中文**](README_CN.md)

<p>
  <a href="https://github.com/ca1tshame/gui-agent-posttraining/actions/workflows/ci.yml"><img src="https://github.com/ca1tshame/gui-agent-posttraining/actions/workflows/ci.yml/badge.svg" alt="CI Status" /></a>
  <img src="https://img.shields.io/badge/Backbone-Qwen3--VL--8B-blue" alt="Qwen3-VL-8B" />
  <img src="https://img.shields.io/badge/Dev--19_V7@35-15%2F19_(78.9%25)-2563eb" alt="OpenApps Dev-19 V7@35 15/19" />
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

**Compass: learning on one laptop** · [What changed and what failed](docs/local_compass.md) · [Run the comparisons](eval/local_routing.py) · [Minimized records](results/compass/) · [Cross-app evaluation](eval/commute.py)

On 48 fresh public research requests, a larger local history plus the same preview mechanism raised verified deliveries from **23 to 37**. A simple CPU baseline delivered **36** and was faster. Nine of 46 writes were wrong under deliberately blind approval: real users must check the source. [Measurements and limits](docs/local_compass.md#fresh-cross-app-requests).

On 130 new four-title choices in Chrome, the earlier 2B policy opened 87 correct records, the updated 2B policy 92, and GUI-Owl 4B 100. A follow-up router using history reached 104 on the **same cases**, with lower median but higher tail latency than 4B. The gains from distillation alone were inconclusive. See the separate tests of source retrieval, manual navigation and verified cross-app delivery below.

**Local research workflows (RTX 4070 Laptop, 8 GB)** · [Study and limitations](docs/local_research.md) · [Offline ranking code](researchdesk/) · [Recompute and verify](eval/local_research.py)

On 570 papers without a unique folder-name match, updating the classifier improved correct choices from 271 to 294. Nearest-neighbor retrieval also got 294. In a [follow-up](docs/local_research.md#when-two-retrieval-methods-disagree) on 128 difficult choices, retrieval beat the classifier 63 to 46. New visual adapters did not improve on the incumbent. Conference tracks stand in for preferences, not personal outcomes.

**[Literature screening](docs/local_screening.md)** · Try `python -m researchdesk.screen --demo` with the `desk` extra. In 12 new reviews, adding abstracts improved macro recall from 58.41% to 65.56% at a 10% reading budget. On items missed by strong rules, the classifier did not outperform rule fusion.

**[Across reading sessions](docs/local_screening.md#does-this-transfer-to-newer-publications)** · Reuse only confirmed examples with `--previous`. On newer titles, refitting reached 17.77% mean precision vs 17.50% for rule fusion. Off their shortlists there was no reliable gain.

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

* **Closed-Loop Policy SFT & Semantic Tree-Branching RFT (`rl/`, `policy/`)**: Curates `4,534` leakage-isolated trajectories for LM-only LoRA SFT (`M3`: `0/19 → 10/19 [52.63%]` Dev, `0/12 → 7/12 [58.33%, p=0.016]` Heldout-12). In V6 (`v0.3.0`), concurrent SQLite-isolated rollouts (`17.87–18.32 GiB` peak VRAM) + action-type-aware DOM semantic deduplication prune **`69.14%` (`112/162`)** single-semantic branch probes and rescue **`18/64`** rollouts; **Rejection Fine-Tuning (`V6-RFT Ep2`)** lifts Dev-19 to **`12/19 (63.16%)`** at `25` steps (`14/19 [73.68%]` at `35` steps) and one-shot blind `Fresh-Holdout-14` from `4/14 →` **`5/14 (35.71%)`**.
* **Skill-Gap SFT, `Pass@4` Difficulty Screening & PPO-Clipped Online RLOO (`rl/`, `v0.4.0`)**: Assembles `7,172` multi-level firewall-verified rows (`1,154` V6 Pass 1+2 self-gen positives + `2,944` Train-only skill-gap expert traces + `3,074` clean `M3` replay), training freshly from `M3 Ep2` to **`15/19 (78.95%)`** (`46/55 [83.64%]` subtasks, `dev_native_deletion` subtasks `31.25% → 62.50%`) on Dev-19 `@35`, outperforming continuing from `V6-RFT Ep2` (`11/19`, `4` cycle fuses). Pre-screening `36` Train tasks via `Pass@4` retains **`18` high-variance tasks**, where two-phase single-base dual-LoRA **PPO-Clipped Online RLOO (`ε=0.2`, `K3` KL `β=0.04`, all-pass group skip)** matches `15/19` Dev-19 with `0` repeats and **recovers `+10.0 pp` (`2W/0L`) / `+16.39 pp` subtasks (`21/61 → 31/61 [50.82%]`)** over `V7-SFT` on decoupled `v7_procedural_blind_20` (`n=20`), while transparently documenting Round 1's `45.7×` KL drift (`0.00901 → 0.41157`) and V6 small-sample `Tree-DPO` regression.
* **Safety Verification & Process Reward Modeling (`policy/`, `training/`, `prm/`)**: Fixes `batch=1` class-weight cancellation and introduces cross-term-free `Adapter Soup`, lifting 5-class RSWT Macro-F1 from `47.09% →` **`68.77%`** (`0/265` benign false alarms); trains a 4-class PRM (`81.04%` Macro-F1) and adapts transition verification to OpenApps (`0.14%` valid-step false alarm).
* **Single-Base Dual-LoRA Routing & Fail-Closed Control**: Serves co-resident adapters on one frozen `Qwen3-VL-8B` backbone paired with a 7-state non-idempotent guard (`24/24` controlled multi-step tasks).
* **`fastPE` Operator & Cascade Acceleration (`fastpe/`)**: Rewrites non-overlapping 3D patch `nn.Conv3d` as algebraic-equivalent `F.linear`, delivering **`5.75×`** training microbatch speedup and **`50.8×`** P50 safety inference speedup (`24.12×` under an Alert-Safe Cascade with zero missed hijack alerts).

---

## Architecture

```mermaid
flowchart LR
    A["Data Curation &amp; Leak Firewall"] --> B["Qwen3-VL Policy LoRA SFT (M3 / V7)"]
    B --> C["Concurrent Micro-Batched Rollout"]
    C --> D["Semantic Tree-Branching &amp; Pass@4 Screening"]
    D --> E["PPO-Clipped Online RLOO (Dual-LoRA) &amp; Verifier"]
    B --> E
    E --> F["Evaluation &amp; Statistical Audit"]

    G["Vision Patch Projection<br/>Conv3d → F.linear (fastPE)"] -.->|"5.75x Train / 50.8x Infer"| B
    G -.->|"2.6s Batched Server"| C
```

---

## Selected Results

| Benchmark / Capability | Baseline | Ours | Scope &amp; Key Qualifier |
| --- | --- | --- | --- |
| **OpenApps Dev (`n=19, @25`)** | `10/19` (`M3 SFT`, `37/55` sub) | **`12/19` (`63.16%`, `V6-RFT Ep2`)** | `40/55` subtasks, `2W/0L` vs `M3` (`p=0.5`); V6 `RLOO R1` reaches `42/55` subtasks (`11/19`, `389` steps); `M0`: `0/19` |
| **OpenApps Dev (`n=19, @35`)** | `14/19` (`V6-RFT Ep2`, `41/55` sub) | **`15/19` (`78.95%`, `V7 PPO-RLOO R0`)** | `46/55` (`83.64%`) subtasks, `0` repeats, `1W/0L` vs `V6-RFT` (`p=1.0`, non-sig.); `dev_native_deletion` subtasks `31.25% → 62.50%` (dev anchor) |
| **OpenApps Heldout-12 (`n=12, @25`)** | `0/12` (`0.00%`, `M0`) | **`7/12` (`58.33%`, `M3 SFT`)** | One-shot V5 frozen run (`0` test tuning), `p=0.016` vs `M0` |
| **OpenApps Fresh-Holdout-14 (`n=14, @25`)** | `4/14` (`28.57%`, `M3 SFT`) | **`5/14` (`35.71%`, `V6-RFT Ep2`)** | One-shot V6 blind run (`seed=919`), `1W/0L` (`p=1.0`, `n=14`, non-significant); per-task vectors withheld |
| **Procedural Blind-20 (`n=20, @35`)** | `5/20` (`V6-RFT`, `28/61`) / `3/20` (`V7-SFT`, `21/61`) | **`5/20` (`25.00%`, `V7 PPO-RLOO R0`)** | Highest subtasks **`31/61` (`50.82%`)**; `+10.0 pp` (`2W/0L`, `p=0.5`) vs `V7-SFT`; decoupled procedural OOD (`seed=923`, non-sig.) |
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
python -B -m eval.v7_recompute                 # Recompute V7 SFT, Pass@4 screen, PPO-RLOO & Blind-20 metrics
```

> GPU training, Dual-LoRA serving, and live OpenApps evaluation require local `Qwen/Qwen3-VL-8B-Instruct` weights (`pip install ".[all]"`) and an external Playwright + BrowserGym + OpenApps setup; full commands are documented in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

---

## Documentation

- [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md): Full V5/V6/V7 ablations (SFT, Semantic Tree-Branching RFT/DPO, `Pass@4` Screening & PPO-Clipped Online RLOO), Fresh-Holdout-14 & Blind-20 comparisons, Dev-936 confusion matrices, `fastPE` parity benchmarks, and GPU launch commands.
- [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md): Root-cause audits of cumulative-epoch SFT overfitting, V7-SFT OOD trade-offs, PPO-RLOO Round 1 KL drift, length-normalized DPO shared-prefix residuals, `batch=1` class-weight cancellation, online Verifier neutrality, and small-sample Wilson CIs.
- [`results/`](results/): Anonymized benchmark JSON summaries verified by [`eval/v5_recompute.py`](eval/v5_recompute.py), [`eval/v6_recompute.py`](eval/v6_recompute.py), and [`eval/v7_recompute.py`](eval/v7_recompute.py).

**License:** Apache-2.0 ([`LICENSE`](LICENSE)). Model weights and screenshots are not redistributed; OpenApps experiments are subject to CC BY-NC 4.0.
