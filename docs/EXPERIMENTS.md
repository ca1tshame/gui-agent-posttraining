# Experiments & Full Ablation Records

> Complete benchmark tables, training configurations, and statistical verification records backed by [`results/`](../results/), [`eval/v5_recompute.py`](../eval/v5_recompute.py), [`eval/v6_recompute.py`](../eval/v6_recompute.py), and [`eval/v7_recompute.py`](../eval/v7_recompute.py).

---

## 1. OpenApps Policy LoRA Post-Training (`results/training_configs.json`)

- **Backbone**: `Qwen/Qwen3-VL-8B-Instruct` (`8.81B` total params; vision tower frozen; LM-only LoRA `r=16, alpha=32, dropout=0.05` across `252` modules = `43,646,976` trainable params, `0.4954%`).
- **M3 Curated Dataset (`4,534` rows)**: `3,291` CPU expert traces + `47` clean multi-step visual teacher traces (`209` short/1080p noisy fragments dropped) + `1,196` Train-only skill-gap fill rows (`163` unique tasks, `607` episodes).
- **Leakage Isolation (`eval/leak_guard.py`)**: `task_overlap = 0`, `episode_overlap = 0`, `image_overlap = 0` against Dev-19 and Heldout-12.
- **Training Budget**: `2` epochs (`568` optimizer steps, effective batch size `16`, `lr=1e-4`, cosine schedule, `fastPE` enabled, `7,416.35` GPU seconds, `30.00 GB` peak VRAM).

### Epoch × Data Quality Double Dissociation on OpenApps Dev-19

All runs share identical inference settings (`131072` px, `1024×576` desktop, `seed=911`, `max_steps=25`, `fastPE` enabled, official per-app-group `CompositeTask` evaluation in `policy/eval_openapps.py`):

| Policy Checkpoint | Train Mix | Dev-380 NLL | Dev-19 Whole-Task | Wilson 95% CI (`n=19`) | Official Subtasks (`n=55`) |
| --- | --- | ---: | ---: | --- | ---: |
| `m0_zeroshot` (V4 baseline) | Zero-shot base | — | `0/19` (`0.00%`) | `[0.0000, 0.1682]` | `0/55` |
| `dev_m1_ep1` (Step 194) | `3,103` expert-only | `0.16664` | `2/19` (`10.53%`) | `[0.0294, 0.3139]` | `17/55` (`30.91%`) |
| `dev_m2_ep1` (Step 194) | `2,877` expert + `226` visual teacher | `0.15424` | `8/19` (`42.11%`) | `[0.2314, 0.6372]` | `30/55` (`54.55%`) |
| `dev_m1_ep2` (Step 388) | `3,103` expert-only | `0.21898` | `9/19` (`47.37%`) | `[0.2733, 0.6829]` | `34/55` (`61.82%`) |
| `m2_ep2_v4` (Step 388, V4) | `2,877` expert + `226` visual teacher | `0.19614` | `3/19` (`15.79%`) | `[0.0552, 0.3757]` | `37/55` (V4 heuristic) |
| `dev_m3_ep1` (Step 284) | `4,534` skill-gap M3 | `0.02739` | `8/19` (`42.11%`) | `[0.2314, 0.6372]` | `32/55` (`58.18%`) |
| **`dev_m3_ep2` (`BEST_POLICY`, Step 568)** | **`4,534` skill-gap M3** | **`0.03287`** | **`10/19` (`52.63%`)** | **`[0.3171, 0.7267]`** | **`37/55` (`67.27%`)** |

* **Offline NLL vs. Online Execution**: `dev_m1_ep1` has lower offline NLL (`0.16664`) than `dev_m1_ep2` (`0.21898`) yet solves `2/19` vs `9/19` (`McNemar p = 0.015625`), as Ep1 under-converges on submit clicks. `M2` peaks at Ep1 (`8/19`) and drops to `3/19` at Ep2 with form-abandonment events (`4` vs `0` for `M1`).
* **Click Calibration (`results/performance_benchmarks.json`)**: On matched `M1 ∩ M2` OpenApps Dev clicks (`n=139`, `[0, 1000]^2` grid), `M1` maintains `37.17` mean Euclidean L2 error (`p90 = 39.32`) vs `M2`'s `74.20` (`p90 = 170.36`).

---

## 2. Controlled 3-Arm Dev-19 & One-Shot Frozen Heldout-12

Using frozen `M3 Ep2`, frozen `adapted_v5`, and `V-Val`-locked thresholds (`tau_c = 0.65`, `tau_b = 0.65`, zero tuning on Dev or Heldout; Heldout `seed=915` across 6 task components, run strictly once):

| Split & Arm | Mode | Whole-Task Pass | Wilson 95% CI | Official Subtasks | Wall Time / Steps | Interventions (`Rule / Verifier`) |
| --- | --- | ---: | --- | ---: | ---: | --- |
| Dev-19 Arm A (`dev_m3_ep2`) | `policy_only` | `10/19` (`52.63%`) | `[0.3171, 0.7267]` | `37/55` (`67.27%`) | `2067.8s` / 392 | `0 / 0` |
| Dev-19 Arm B (`dev_arm_b_rules`) | `rules` | `10/19` (`52.63%`) | `[0.3171, 0.7267]` | `37/55` (`67.27%`) | `2077.6s` / 393 | `2 / 0` |
| Dev-19 Arm C (`dev_arm_c_verifier`) | `verifier` | `10/19` (`52.63%`) | `[0.3171, 0.7267]` | `37/55` (`67.27%`) | `2262.1s` / 393 | `2 / 0` (`383` calls) |
| Heldout-12 (`heldout_m0`) | Zero-shot `policy_only` | `0/12` (`0.00%`) | `[0.0000, 0.2425]` | `1/36` (`2.78%`) | `480.4s` / 92 | `0 / 0` |
| **Heldout-12 (`heldout_arm_a`)** | `policy_only` (`M3 Ep2`) | **`7/12` (`58.33%`)** | **`[0.3195, 0.8067]`** | **`27/36` (`75.00%`)** | `1338.4s` / 257 | `0 / 0` (`vs M0 p=0.015625`) |
| Heldout-12 (`heldout_arm_b`) | `rules` | `7/12` (`58.33%`) | `[0.3195, 0.8067]` | `27/36` (`75.00%`) | `1352.7s` / 258 | `0 / 0` (`vs Arm A p=1.0`) |
| Heldout-12 (`heldout_arm_c`) | `verifier` | `6/12` (`50.00%`) | `[0.2538, 0.7462]` | `26/36` (`72.22%`) | `1556.0s` / 274 | `0 / 1` (`268` calls, `p=1.0`) |

---

## 3. Semantic Verifier, Safety Classification & Process Control

### OpenApps Dev-936 4-Class Semantic Verifier (`results/verifier_metrics.json`)

Read-only `936`-step benchmark (`A=718` valid progress, `B=43` stagnation, `C=160` semantic error, `D=15` observe/recover) labeled from observable transition evidence (`policy/step_labeler.py`). `adapted_v5` was trained on disjoint Train transitions (`V-Train=713`, `V-Val=582`) at `micro_batch_size=1` for Qwen3-VL M-RoPE parity:

| Verifier (Dev-936) | Accuracy | Macro-F1 (4-cls) | Class-B Stagnation Rec | Class-C Semantic Err Prec / Rec | Valid-`A` False Alarm | Latency (ms/step) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `reward_v3` (MiniWoB 0-shot) | `0.1261` | `0.0987` | `0.9767` | `0.1415` / `0.0938` | `0.7702` | `301.37` |
| `reward_biz` (MiniWoB+biz 0-shot) | `0.1891` | `0.1313` | `0.9535` | `0.1143` / `0.0750` | `0.6602` | `300.71` |
| `judge_v3` (MiniWoB binary 0-shot) | `0.1250` | `0.0704` | `1.0000` | `0.0000` / `0.0000` | `0.8969` | `298.01` |
| `rswt_m1a` (RSWT safety 0-shot) | `0.7329` | `0.2148` | `0.0000` | `1.0000` / `0.0063` (`1/160`) | `0.0000` | `297.04` |
| **`adapted_v5` (Zero-Leakage LoRA)** | **`0.8194`** | **`0.4510`** | **`0.8837` (`38/43`)** | **`0.9231` (`12/13`) / `0.0750` (`12/160`)** | **`0.0014` (`1/718`)** | `382.99` |

### RSWT Safety Verification, Protocol Alignment & PRM Control

| Pillar | Benchmark & Result |
| --- | --- |
| **RSWT 5-Class Safety (`training/`)** | Sample-level `batch=1` class-weight fix + cross-term-free rank-concatenated `adapter_soup` (`3.73e-9` merge error). On 966-row RSWT Test: `B0 47.09% → M1-A 68.57% → SOUP-AE 68.77%` Macro-F1; `0/265` benign false alarms (`1.12%` Clopper-Pearson upper bound). |
| **Tool Protocol (`protocols/`)** | Versioned `<tool_call>` schema + single `[0, 1000]^2` coordinate scaling: `0/80 → 59/80` unpaired MiniWoB++ V2 task completion. |
| **PRM & 7-State Guard (`prm/`)** | Judge V3 `136/136` on controlled paired state-change split; 4-class PRM `81.04%` Macro-F1; fail-closed 7-state controller `24/24` controlled multi-step tasks (`10/10` non-idempotent guard). |

---

## 4. `fastPE` Operator Speedup & Parity (`results/performance_benchmarks.json`)

Replacing Qwen3-VL's non-overlapping 3D patch `nn.Conv3d` (`kernel == stride == (2, 16, 16)`) with parameter-shared `F.linear` across two independent benchmark configurations:

1. **OpenApps Policy SFT + Inference (`Qwen3-VL-8B` on A800)**:
   - Tensor forward (`n=16`): `mean_abs=0.0`, `max_abs=0.007812` (1 BF16 ULP), `13,516.68 ms → 2.46 ms`.
   - LoRA gradient (`504` tensors): `loss_abs_diff=0.00615`, `global_grad_cos_sim=0.976824`, **`5.75×`** end-to-end training microbatch speedup (`32.909s → 5.726s`).
   - Greedy policy inference (`n=20` Dev samples): **`2.21×`** speedup (`6.638s → 3.005s`), `20/20` action-type parity, `18/20` exact raw match (`coord_l2_mean=5.116`).
2. **RSWT Safety Scoring + `CascadeRunner` (966-row Test)**:
   - Unconditional `fastPE`: **`50.8×`** E2E P50 speedup (`7,524.8 → 148.0 ms`), `15/966` (`1.55%`) argmax flips, `3` missed `1_hijack` alerts.
   - **Alert-Safe Cascade** (`p1 ∈ [0.30, 0.75]`): **`24.12×`** speedup (`313.06 ms` mean, `2.17%` fallback), **0 missed `1_hijack` alerts**.
   - **Full-Parity Cascade** (`+ conf < 0.70`): **`4.62×`** speedup (`19.77%` fallback), **`0/966`** argmax and risk-band flips.

---

## 5. V6 RL Post-Training: Semantic Tree-Branching, RFT, Tree-DPO & Online RLOO (`results/v6_rl_summary.json`)

Starting from frozen `M3 SFT Ep2` (`10/19 [52.63%]` Dev-19), V6 evaluates real-environment exploration and post-training across a `54`-task zero-leakage Train pool (`10` hard, `24` unexplored, `12` medium, `8` easy) and a one-shot frozen `14`-task blind split (`Fresh-Holdout-14`, `seed=919`, `max_steps=25`, `41` official subtasks).

### Concurrent SQLite-Isolated Tree-Branching & Semantic Deduplication

- **Stage 0 `Pass@4` Probe (`10` hard tasks, `T=0.7, K=4`)**: While greedy decoding scored `0/10`, sampling yielded `2/10` (`M3 Ep2`) and `2/10` (`M3 Ep1`) — union **`3/10 (30%)` Pass@8** with subtask variance on `10/10` tasks. Auditing `15` early divergence pairs showed `11/15` (`73.33%`) were ±2–7px coordinate jitter on the same DOM target, whereas DOM semantic signatures exposed `15` distinct semantic forks (`7` sharing exact PNG SHA-256).
- **2-Pass Concurrent Tree Collection (`3` SQLite-isolated workers + dynamic micro-batched `rl.batched_server`, `17.87–18.32 GiB` peak VRAM)**: Across `182` candidate branch nodes (`20` fail-closed `replay_mismatch`), `162` nodes were probed with batched `/sample_candidates`, pruning **`112/162 (69.14%)`** single-semantic nodes at zero rollout cost and branching on `50` multi-semantic nodes (`64` rollouts → **`18/64 [28.12%]`** rescued to full pass).
- **Dataset Builds (`rl/dataset_builder.py`)**: Pass 1 yielded `1,783` RFT rows (`713` self-generated from `37` passing episodes + `1,070` `M3` replay) and `9` strict exact-state DPO pairs. Combining Pass 1+2 yielded `2,885` RFT rows (`1,154` self + `1,731` replay) and `27` DPO pairs (`7` `strong_pass_vs_fail`, `19` `subtask_gain`, `1` `efficiency_gain`), all verified for `leakage_checks_passed = true`.

### Dev-19 Closed-Loop Ablation (`n=19`, `55` subtasks, `seed=911`, `max_steps=25`)

| Checkpoint / Method | Init | Update Budget / Peak VRAM | Dev-19 Pass | Wilson 95% CI | Subtasks (`n=55`) | Total Steps / Repeats | Paired vs `M3 Ep2` |
| --- | --- | --- | ---: | --- | ---: | ---: | --- |
| `dev_m3_ep2` (V5 baseline) | Base | `568` SFT steps / `30.00 GiB` | `10/19` (`52.63%`) | `[0.3171, 0.7267]` | `37/55` (`67.27%`) | `392` / `2` | — |
| `dev_v6_rft_ep1` | `M3 Ep2` | `112` steps, `lr=2e-5` / `27.36 GiB` | `11/19` (`57.89%`) | `[0.3628, 0.7686]` | `41/55` (`74.55%`) | `394` / `1` | `2W/1L` (`p=1.0`) |
| **`dev_v6_rft_ep2` (`BEST_V6`)** | **`M3 Ep2`** | **`224` steps, `lr=2e-5` / `27.36 GiB`** | **`12/19` (`63.16%`)** | **`[0.4104, 0.8085]`** | **`40/55` (`72.73%`)** | **`407` / `0`** | **`2W/0L` (`p=0.5`)** |
| `dev_v6_tree_ep1` (Length-Norm DPO) | `M3 Ep2` | `2` steps (`27` pairs, `beta=2.0`) | `8/19` (`42.11%`) | `[0.2314, 0.6372]` | `34/55` (`61.82%`) | `396` / `2` | `0W/2L` (`p=0.5`) |
| `dev_v6_tree_ep2` (Length-Norm DPO) | `M3 Ep2` | `4` steps (`27` pairs, `beta=2.0`) | `7/19` (`36.84%`) | `[0.1915, 0.5896]` | `33/55` (`60.00%`) | `403` / `3` | `1W/4L` (`p=0.375`) |
| `dev_v6_rft_tree_ep1` | `V6-RFT Ep2` | `7` steps (`27` pairs, `lr=1e-5`) | `11/19` (`57.89%`) | `[0.3628, 0.7686]` | `41/55` (`74.55%`) | `411` / `0` | `1W/0L` (`p=1.0`) |
| `dev_v6_rft_tree_ep2` | `V6-RFT Ep2` | `14` steps (`27` pairs, `lr=1e-5`) | `10/19` (`52.63%`) | `[0.3171, 0.7267]` | `36/55` (`65.45%`) | `411` / `0` | `1W/1L` (`p=1.0`) |
| `dev_v6_rloo_r0` (Online RLOO R0) | `V6-RFT Ep2` | `3` opt steps (`mean_kl=0.00127`) / `20.01 GiB` | `11/19` (`57.89%`) | `[0.3628, 0.7686]` | `40/55` (`72.73%`) | `385` / `5` | `2W/1L` (`p=1.0`) |
| `dev_v6_rloo_r1` (Online RLOO R1) | `RLOO R0` | `4` opt steps (`mean_kl=0.00109`) / `20.04 GiB` | `11/19` (`57.89%`) | `[0.3628, 0.7686]` | **`42/55` (`76.36%`)** | **`389`** / `2` | `2W/1L` (`p=1.0`) |

- **Online RLOO Telemetry (`rl/train_online_rloo.py`)**: Sampling at `T=0.8, top_p=1.0, top_k=0, G=4` (`12` tasks/round) yielded `93.75%` rollout pass in Round 0 (`7/12` zero-variance groups skipped; `5` active groups) and `70.83%` in Round 1 (`4/12` skipped; `8` active groups). Across just `7` total optimizer steps (`kl_beta=0.03, lr=1.5e-5, mbs=2, groups_per_step=2`), Dev-19 execution shortened by **`4.42%`** (`407 → 389` total steps) with subtask completion reaching **`42/55` (`76.36%`, macro `77.63%`)**.

### One-Shot Blind Evaluation on Frozen `Fresh-Holdout-14` (`seed=919`, `max_steps=25`)

Locked exclusively by Dev-19 selection, `V6-RFT Ep2` was compared once against `M3 Ep2` on `14` previously untouched OpenApps tasks (`41` subtasks; per-task records withheld):

| Arm (`Fresh-Holdout-14`) | Whole-Task Pass | Wilson 95% CI (`n=14`) | Subtasks (`n=41`) | Macro Subtask Rate | Mean Steps | Repeats / Invalid |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| `v6_fresh_holdout_m3_ep2` | `4/14` (`28.57%`) | `[0.1172, 0.5465]` | `19/41` (`46.34%`) | `50.60%` | `19.57` | `4` / `0` |
| **`v6_fresh_holdout_best_v6` (`V6-RFT Ep2`)** | **`5/14` (`35.71%`)** | **`[0.1634, 0.6124]`** | **`21/41` (`51.22%`)** | **`55.95%`** | **`18.64`** | `5` / `1` |

- Paired McNemar contingency table (`Best V6` vs `M3 Ep2`): `n_wins = 1, n_losses = 0, n_both_pass = 4, n_both_fail = 9` (`exact_mcnemar_two_sided_p = 1.0`, directional only).

---

## 6. V7 Skill-Gap SFT, `Pass@4` Difficulty Screening & PPO-Clipped Online RLOO (`results/v7_rl_summary.json`)

To directly target the zero-support deletion/replanning and 4-subtask capabilities missed at `max_steps=25` in V6, V7 freezes a decoupled procedural OOD benchmark (`v7_procedural_blind_20`, `20` tasks, `61` subtasks, `seed=923`, `max_steps=35`) **before** any V7 Train-only data collection or training. On Dev-19, the `6` native deletion tasks (`dev_native_deletion`) are reported strictly as a dev generalization anchor rather than independent blind evidence.

### Dataset Assembly, Firewall & SFT Initialization Comparison

- **Audited V7 SFT Dataset (`7,172` rows)**: `1,154` V6 Pass 1+2 self-generated positive rows + `2,944` audited V7 Train-only skill-gap expert rows (`126` verified passing episodes: `54` official Train pool + `72` synthetic Train gap; `3` failed episodes dropped) + `3,074` clean `M3` replay rows (`left_click: 3,881`, `scroll: 1,769`, `type: 1,384`, `key: 138`).
- **Multi-Level Leakage Firewall (`rl.pool_screener.assert_v7_dataset_firewall`)**: Verified `task_id_overlap = 0`, `component_overlap = 0`, `goal_overlap = 0`, `img_goal_pair_overlap = 0` against Dev-19, Heldout-12, Fresh-Holdout-14, and `v7_procedural_blind_20` (transparently noting `1,502` exact blank-UI start-screen PNG SHA matches with Dev under disjoint goals).
- **Initialization Control (`M3 Ep2` vs `V6-RFT Ep2`)**: Training fresh for `2` Epochs from `M3 Ep2` (`898` steps, `lr=2e-5`, `30.07 GiB` peak VRAM) reached **`15/19` (`78.95%`)** and **`46/55` (`83.64%`)** subtasks on Dev-19 `@35`, whereas continuing `1` Epoch from `V6-RFT Ep2` (`449` steps, `lr=1.5e-5`) dropped to **`11/19` (`57.89%`)** with `4` deterministic cycle fuses due to cumulative-epoch overfitting.

### Dev-19 Dual-Budget Ablation (`max_steps=25` vs `max_steps=35`, `seed=911`)

| Checkpoint / Method | Budget | Whole-Task Pass | Wilson 95% CI | Subtasks (`n=55`) | `dev_native_deletion` (`6` tasks, Dev Anchor) | `dev_4subtask` (`3` tasks) | Mean Steps / Repeats |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `v6_rft_ep2` (V6 reference) | 25 | `12/19` (`63.16%`) | `[0.4104, 0.8085]` | `40/55` (`72.73%`) | — | — | `21.42` / `0` |
| `v7_sft_m3_ep2` (`BEST_V7_SFT`) | 25 | `11/19` (`57.89%`) | `[0.3628, 0.7686]` | `41/55` (`74.55%`) | `2/6` (`7/16 = 43.75%`) | `0/3` (`8/12`) | `21.79` / `0` |
| `v7_sft_from_rft_ep1` (control) | 25 | `9/19` (`47.37%`) | `[0.2733, 0.6829]` | `38/55` (`69.09%`) | `1/6` (`7/16 = 43.75%`) | `0/3` (`7/12`) | `21.00` / `4` |
| `v7_rloo_r0` (`BEST_V7_RLOO`) | 25 | `11/19` (`57.89%`) | `[0.3628, 0.7686]` | `41/55` (`74.55%`) | `2/6` (`7/16 = 43.75%`) | `0/3` (`8/12`) | `21.32` / `0` |
| `v6_rft_ep2_dev_s35` (matched base) | 35 | `14/19` (`73.68%`) | `[0.5121, 0.8819]` | `41/55` (`74.55%`) | `2/6` (`5/16 = 31.25%`) | `2/3` (`9/12`) | `24.37` / `0` |
| `v7_sft_m3_ep1_dev_s35` | 35 | `12/19` (`63.16%`) | `[0.4104, 0.8085]` | `39/55` (`70.91%`) | `2/6` (`8/16 = 50.00%`) | `2/3` (`9/12`) | `25.79` / `3` |
| `v7_sft_m3_ep2_dev_s35` (`BEST_V7_SFT`) | 35 | **`15/19` (`78.95%`)** | `[0.5667, 0.9149]` | **`46/55` (`83.64%`)** | **`3/6` (`10/16 = 62.50%`)** | `2/3` (`9/12`) | `24.26` / `1` |
| `v7_sft_rft_ep1_dev_s35` (control) | 35 | `11/19` (`57.89%`) | `[0.3628, 0.7686]` | `42/55` (`76.36%`) | `0/6` (`6/16 = 37.50%`) | `2/3` (`11/12`) | `24.58` / `6` |
| **`v7_rloo_r0_dev_s35` (`BEST_V7_RLOO`)** | **35** | **`15/19` (`78.95%`)** | **`[0.5667, 0.9149]`** | **`46/55` (`83.64%`)** | **`3/6` (`10/16 = 62.50%`)** | `2/3` (`9/12`) | `24.42` / **`0`** |
| `v7_rloo_r1_dev_s35` (KL drift) | 35 | `11/19` (`57.89%`) | `[0.3628, 0.7686]` | `39/55` (`70.91%`) | `1/6` (`7/16 = 43.75%`) | `2/3` (`9/12`) | `26.26` / `4` |

### `Pass@4` Pool Screening & PPO-Clipped Online RLOO (`rl.pool_screener`, `rl.train_ppo_rloo`)

- **`Pass@4` Screening (`36` Train tasks, `T=0.8, max_steps=35`)**: Filtered out `16` easy tasks (`>75%` pass) and `2` zero-variance `0%` tasks, locking an **`18`-task high-variance pool** (`9` `medium_hard_band` in `[0.25, 0.75]` + `9` `subtask_var_only`).
- **Round 0 (`BEST_V7_RLOO`, `clip_eps=0.2, kl_beta=0.04, ppo_epochs=2, lr=1.5e-5, gps=3, mbs=4`)**: Across `48` rollouts (`45.83%` pass rate), skipped `4` zero-variance groups and `1` all-passing pure-efficiency-variance group (`7/12` active groups = `28` trajectories, `6` optimizer steps, `22.98 GiB` peak VRAM). Maintained `mean_ratio = 1.00019`, `clip_frac = 0.00341`, and low `mean_kl = 0.00901`, preserving `15/19` Dev-19 while eliminating repeats (`1 → 0`).
- **Round 1 (Gated Out by Dev-19)**: Dynamic all-pass exclusion removed `3` solved tasks; across `48` rollouts (`31.25%` pass rate, `10/12` active groups, `8` opt steps), KL surged `45.68×` to `mean_kl = 0.41157` (`max_kl = 611.74`, `grad_norm = 1.1509`), dropping Dev-19 back to `11/19`.

### One-Shot 3-Arm Blind Comparison on `v7_procedural_blind_20` (`n=20, 61` subtasks, `seed=923, max_steps=35`)

| Arm (`v7_procedural_blind_20`) | Whole-Task Pass | Wilson 95% CI (`n=20`) | Subtasks (`n=61`) | `four_subtask` (`6` tasks) | `delete_todo_and_notify` (`1` task) | `regression_guard` (`6` tasks) | Mean Steps / Repeats |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `v6_rft_ep2_blind20_s35` | `5/20` (`25.00%`) | `[0.1119, 0.4687]` | `28/61` (`45.90%`) | `2/6` (`13/24 = 54.17%`) | `0/1` (`0/3`) | `3/6` (`9/14 = 64.29%`) | `25.00` / `21` |
| `v7_best_sft_blind20_s35` | `3/20` (`15.00%`) | `[0.0524, 0.3604]` | `21/61` (`34.43%`) | `1/6` (`8/24 = 33.33%`) | **`1/1` (`3/3 = 100%`)** | `1/6` (`3/14 = 21.43%`) | `27.85` / `13` |
| **`v7_best_rloo_blind20_s35` (R0)** | **`5/20` (`25.00%`)** | `[0.1119, 0.4687]` | **`31/61` (`50.82%`)** | **`2/6` (`15/24 = 62.50%`)** | **`1/1` (`3/3 = 100%`)** | `2/6` (`6/14 = 42.86%`) | `27.00` / `14` |

- **Paired Exact Two-Sided McNemar (`Blind-20`)**:
  - `BEST_V7_SFT` vs `V6-RFT Ep2`: `-10.0 pp` (`2W/4L`, `p=0.6875`).
  - `BEST_V7_RLOO` vs `BEST_V7_SFT`: `+10.0 pp` (`2W/0L`, `both_pass=3`, `both_fail=15`, `p=0.50`) and `+16.39 pp` subtasks (`21/61 → 31/61`).
  - `BEST_V7_RLOO` vs `V6-RFT Ep2`: `0.0 pp` whole-task (`2W/2L`, `both_pass=3`, `both_fail=13`, `p=1.0`) with `+4.92 pp` subtasks (`28/61 → 31/61`). Remaining procedural OOD deletion categories (`remove_event`, `remove_landmark`, `delete_contact`) stay at `0%` whole-task pass due to `unfocused_typing` and confirmation modals (see [Limitations](LIMITATIONS.md)).

---

## 7. Full GPU Training, Serving & Demo Recording Commands

Requires local `Qwen/Qwen3-VL-8B-Instruct` weights, `pip install ".[all]"`, and an external Playwright + BrowserGym + OpenApps setup:

```bash
# 1. Policy LoRA SFT (M3)
python -B -m policy.train_policy_sft --model-path /path/to/Qwen3-VL-8B-Instruct \
  --split /path/to/train.jsonl --manifest /path/to/manifest.json \
  --prompt-config /path/to/prompt_cfg.json --output-dir runs/m3_policy

# 2. Semantic Verifier LoRA SFT (micro_batch_size=1 for M-RoPE parity)
python -B -m policy.train_verifier_sft --model-path /path/to/Qwen3-VL-8B-Instruct \
  --v-train /path/to/v_train.jsonl --v-val /path/to/v_val.jsonl --output-dir runs/verifier_v5

# 3. Single-base Dual-LoRA router & closed-loop Dev evaluation (do NOT re-run Heldout for tuning/demo selection)
python -B -m policy.dual_lora_router --model-path /path/to/Qwen3-VL-8B-Instruct \
  --prompt-config /path/to/prompt_cfg.json --policy-adapter runs/m3_policy/final_adapter \
  --verifier-adapter runs/verifier_v5/best_adapter --port 39850
python -B -m policy.eval_openapps --run-tag dev_demo --split dev --mode policy_only \
  --api-url <SERVER_URL> --task-freeze-json /path/to/openapps_task_freeze.json \
  --tasks-yaml /path/to/longer_horizon.yaml --output-dir runs/eval_demo

# 4. V6 Concurrent Semantic Tree-Branching + RFT / DPO + Online RLOO
python -B -m rl.batched_server --model-path /path/to/Qwen3-VL-8B-Instruct \
  --prompt-config /path/to/prompt_cfg.json --policy-adapter runs/m3_policy/adapter_epoch_2 --port 39950
python -B -m rl.tree_sampler --mode tree_collect --api-url <SERVER_URL> \
  --out-dir runs/rl_v6/tree_collect --pool-json /path/to/v6_train_pool.json \
  --task-freeze-json /path/to/openapps_task_freeze.json --tasks-yaml /path/to/longer_horizon.yaml
python -B -m rl.dataset_builder --tree-roots runs/rl_v6/tree_collect \
  --probe-root runs/rl_v6/passk_probe --replay-jsonl /path/to/m3_train.jsonl \
  --task-freeze-json /path/to/openapps_task_freeze.json --tasks-yaml /path/to/longer_horizon.yaml \
  --out-dir runs/rl_v6/datasets
python -B -m rl.train_rft_dpo --mode rft --run-name v6_rft \
  --model-path /path/to/Qwen3-VL-8B-Instruct --init-adapter runs/m3_policy/adapter_epoch_2 \
  --prompt-config /path/to/prompt_cfg.json --rft-jsonl runs/rl_v6/datasets/v6_rft_train.jsonl \
  --output-dir runs/rl_v6/checkpoints
python -B -m rl.train_online_rloo --rollouts-dir runs/rl_v6/online_rloo/round_0 \
  --model-path /path/to/Qwen3-VL-8B-Instruct --prompt-config /path/to/prompt_cfg.json \
  --policy-adapter runs/rl_v6/checkpoints/v6_rft/adapter_epoch_2 \
  --ref-adapter runs/rl_v6/checkpoints/v6_rft/adapter_epoch_2 \
  --out-adapter runs/rl_v6/checkpoints/v6_rloo_r0 --temperature 0.8 --kl-beta 0.03

# 5. V7 Pass@4 Difficulty Screening & PPO-Clipped Online RLOO
python -B -m rl.pool_screener --rollouts-dir runs/rl_v7/passk_screen \
  --out-json runs/rl_v7/v7_rloo_screened_pool.json
python -B -m rl.train_ppo_rloo --rollouts-dir runs/rl_v7/rloo_round0 \
  --model-path /path/to/Qwen3-VL-8B-Instruct --prompt-config /path/to/prompt_cfg.json \
  --policy-adapter runs/rl_v7/checkpoints/v7_sft_m3/adapter_epoch_2 \
  --ref-adapter runs/rl_v7/checkpoints/v7_sft_m3/adapter_epoch_2 \
  --out-adapter runs/rl_v7/checkpoints/v7_rloo_r0 --temperature 0.8 \
  --max-steps 35 --clip-eps 0.2 --kl-beta 0.04 --ppo-epochs 2

# 6. Assemble a verified, sanitized rollout GIF from any successful Dev episode
python -B tools/record_openapps_gif.py \
  --episode runs/eval_demo/dev_demo/episodes/<TASK_ID>.json \
  --frames-dir runs/eval_demo/dev_demo/frames/<TASK_ID> \
  --out assets/openapps_dev_rollout.gif
```
