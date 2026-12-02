# Known Limitations, Negative Results & Root-Cause Audits

This document preserves negative experiments, statistical bounds, and numerical edge cases discovered during development and post-hoc verification.

---

## 1. Why Online Verifier Feedback (`Arm C`) Did Not Improve End-to-End Success

- **Observed Result**: On Dev-19, `Arm C (+ adapted_v5)` tied pure policy `Arm A` at `10/19` (`383` verifier calls, `0` interventions, `+0.76s/step` latency). On one-shot Heldout-12, `Arm A/B` achieved `7/12` (`58.33%`) while `Arm C` scored `6/12` (`50.00%`, `McNemar p=1.0`, `268` calls, `1` intervention). On the single diverged task, the Verifier intervened **0 times** across all 25 steps (step-6 dock click variance under dual-LoRA execution rather than an erroneous intervention).
- **Low Semantic-Error Recall**: While `adapted_v5` cuts Dev-936 valid-progress false alarms from `66%–90%` to `0.14%` (`1/718`) and detects Class-B stagnation at `88.37%` (`38/43`), **Class-C semantic-error recall is only `7.50%` (`12/160`)**, leaving conservative `V-Val` thresholds (`tau_c=0.65, tau_b=0.65`) rarely triggered against a strong `M3` policy (`0` invalid actions).
- **Root-Cause Code Audit (`batch=1` Class-Weight Cancellation)**: Post-hoc audit of `policy/train_verifier_sft.py` revealed that calling `F.cross_entropy(logits, tgt, weight=cls_weights)` at `micro_batch_size=1` (chosen to preserve Qwen3-VL M-RoPE parity across paired screenshots) **mathematically cancels class weights** in PyTorch's default `reduction="mean"` (`w_y * nll / w_y = nll`), even with gradient accumulation. While `training/losses.py` implements and verifies the sample-level weighting fix on 5-class RSWT (`47.09% → 68.77%`), re-training the 4-class OpenApps Verifier with that fix remains an open ablation.

---

## 2. Small-Sample Evaluation Bounds

- OpenApps Dev (`n=19`) and one-shot frozen Heldout (`n=12`, `6` task components) carry wide 95% Wilson confidence intervals (`> ±20 pp`: `[31.71%, 72.67%]` on Dev `M3`, `[31.95%, 80.67%]` on Heldout `Arm A`).
- These sample sizes support statistically significant gains over zero-shot `M0` (`p=0.00195` on Dev, `p=0.01563` on Heldout) rather than fine-grained `±1`-task comparisons or claims of universal GUI benchmark dominance.
- **Fresh-Holdout-14 (`n=14`)**: `V6-RFT Ep2` vs `M3 Ep2` (`5/14 [35.71%]` vs `4/14 [28.57%]`, `1W/0L`, `p=1.0`, Wilson CI `[16.34%, 61.24%]`) and Dev-19 `V6-RFT Ep2` vs `M3 Ep2` (`12/19` vs `10/19`, `2W/0L`, `p=0.5`) are directionally consistent improvements rather than statistically significant hypothesis rejections.
- For Heldout-12 and Fresh-Holdout-14, per-task vectors and per-task subtask counts are withheld to avoid combinatorial re-identification, while aggregate totals and paired 2×2 contingency tables allow exact recomputation in `eval/v5_recompute.py` and `eval/v6_recompute.py`.

---

## 3. V6 Post-Training Negative Results & Mechanism Audits

### A. Why Length-Normalized `Tree-DPO` Regressed (`27` pairs, `7/19` standalone / `10–11/19` post-RFT)

- **Observed Regression**: Training 4–14 optimizer steps with token-count-normalized DPO (`rl/train_rft_dpo.py`, `beta=2.0`, `lambda_nll=0.25`, `sft_reg_weight=0.25`) degraded `M3 Ep2` from `10/19 → 7/19` (`dev_v6_tree_ep2`) and degraded `V6-RFT Ep2` from `12/19 → 10/19` (`dev_v6_rft_tree_ep2`).
- **Verified Code/Math Mechanism (Shared-Prefix Residual)**: Standard sequence-summed DPO cancels any shared prefix `c` (`a^+ = c ⊕ u^+`, `a^- = c ⊕ u^-`) cleanly between chosen and rejected log-ratios. Under token-count length normalization (`mean_logp = sum_logp / L`), when `L_+ != L_-` (for instance `left_click` vs multi-token `type`/`scroll`), the shared `<tool_call>` JSON wrapper leaves a non-zero residual:
  `(1 / L_+ - 1 / L_-) * (log pi_theta(c | x) - log pi_ref(c | x))`
  (verified in `tests/test_rl_v6.py`, `test_length_norm_dpo_identity_and_shared_prefix_residual`).
- **Confounding Factors (Unablated Attribution)**: Because V6 combined small preference sample size (`27` pairs), relatively aggressive `beta=2.0`, and length normalization without an isolated ablation stripping shared prefix tokens or testing summed DPO, we cannot yet isolate how much of the `10/19 → 7/19` regression came from the prefix residual vs. small-sample variance / `beta` scale.

### B. Online RLOO Easy-Pool Skew & Semi-On-Policy Updates

- **Round-0 Pool Skew**: Round 0 sampled 12 tasks that achieved **`93.75%` rollout pass rate** (`7/12` zero-variance groups skipped). On all-passing task groups differing only by step count, RLOO's `0.05` efficiency bonus became the primary non-zero variance signal, accelerating `9/11` passing Dev tasks (`407 → 385/389` total steps) while introducing `deterministic_cycle_fuse` regressions on one previously passing task (`11/19` net whole-task, `42/55` highest subtask score).
- **Semi-On-Policy Execution**: Grouping `48` rollouts into `3–4` sequential Adam updates (`groups_per_step=2`) makes steps `2..K` slightly off-policy without PPO importance-ratio clipping in V6. Both difficulty-band pre-screening (`25%–75%` pass rate) and importance clipping remain natural follow-ups.

### C. V6 RFT Joint-Training Bound & Zero-Support Skill Ceiling

- **Missing Replay-Only Control**: `V6-RFT` trained on `1,783` rows (`713` self-generated passing trajectories + `1,070` `M3` expert replay). Without an equal-budget pure-replay baseline from `M3 Ep2`, the observed `+2` Dev / `+1` Fresh-Holdout gain validates the **joint RFT + replay** recipe rather than isolating self-generated data's causal share.
- **Unbroken Capability Ceiling**: Neither V6 RFT nor RLOO solved `Fresh-Holdout-14` tasks requiring unseen deletion/replanning skills or 4-subtask completion within `25` steps (`0/9` on deletion/replanning & 4-subtask tasks vs `5/5` on standard 2-subtask tasks), indicating targeted data/skill expansion and longer step budgets are needed alongside RL.

---

## 4. V7 Post-Training Limitations & KL/Generalization Trade-Offs

- **Cumulative-Epoch SFT Overfitting**: Continuing SFT for even `1` Epoch from `V6-RFT Ep2` (`lr=1.5e-5`) reduced Dev-19 `@35` from `14/19 → 11/19` (`4` deterministic cycle fuses, `0/6` on `dev_native_deletion`), whereas training `2` Epochs fresh from `M3 Ep2` achieved `15/19` (`46/55` subtasks). Repeated sequential SFT stages compound deterministic loop overfitting.
- **V7-SFT OOD Regression & Residual `0%` Deletion Categories**: While `V7-SFT (M3 Ep2)` doubled `dev_native_deletion` subtasks on Dev-19 (`31.25% → 62.50%`) and solved `delete_todo_and_notify` on `v7_procedural_blind_20`, it regressed on `regression_guard` (`3/6 → 1/6`) and `four_subtask` (`2/6 → 1/6`) with `9` `unfocused_typing` failures. `PPO-RLOO Round 0` recovered `2W/0L` over `V7-SFT` (`3/20 → 5/20`, highest subtasks `31/61 [50.82%]`), yet `remove_event`, `remove_landmark`, and `delete_contact` remained `0%` whole-task pass due to unfocused text inputs and cross-page confirmation dialogs.
- **PPO-RLOO Round 1 `45.7×` KL Drift**: With fixed `kl_beta=0.04, lr=1.5e-5, ppo_epochs=2`, Round 1 updated on `10` active groups (`40` harder trajectories after dynamic all-pass exclusion) and suffered a KL jump from `mean_kl = 0.00901 → 0.41157` (`max_kl = 611.74`, `grad_norm = 1.1509`), dropping Dev-19 from `15/19 → 11/19`. Multi-round online PPO-RLOO requires adaptive KL guards / LR decay rather than static multi-epoch hyperparameters.
- **Procedural OOD Benchmark Scope & Statistical Power**: `v7_procedural_blind_20` is a frozen synthetic/procedural OOD split decoupled before V7 training, not the official `longer_horizon.yaml` suite; `dev_native_deletion` (`n=6`) on Dev-19 is a dev generalization anchor only. Across both `Dev-19` (`n=19`) and `Blind-20` (`n=20`), Wilson CIs exceed `±20 pp` and all V7 paired McNemar `p`-values are `>= 0.50` (directional, non-significant).

---

## 5. BF16 Numerical Drift in `FastPatchEmbed`

- `FastPatchEmbed` (`Conv3d → F.linear`) is algebraically exact in FP64 (`<1e-12` error), but BF16 GEMM reduction-order differences introduce small forward drift (`max_abs=0.007812`, `1` BF16 ULP; `grad_cos_sim=0.976824`).
- Empirically, this causes `15/966` (`1.55%`) argmax flips (`3` missed `1_hijack` alerts) under unconditional `fastPE` on RSWT, and `18/20` exact raw match (`20/20` action-type parity) on greedy policy inference.
- `fastpe/cascade.py` resolves this via empirical `Alert-Safe` (`24.12×`, `0` missed alerts) and `Full-Parity` (`4.62×`, `0/966` flips) fallback gates.

---

## 6. Calibration, Gradient Conflict & Leakage Audit Findings

- **Data Leakage (`eval/leak_guard.py`)**: Near-duplicate screening via `dHash+gray32` identified and filtered `62.51%` near-duplicate transitions in legacy `frozen_v1` splits.
- **Layer Gradient Conflict (`diagnostics/gradient_conflict.py`)**: Probing `144` LoRA modules revealed `-0.8018` Class-4 gradient opposition at layer 28 (alongside `11/12` local visual ambiguity on Class-4 Dev triples).
- **Calibration Monotonicity (`diagnostics/selective_abstention.py`)**: Temperature Scaling applied to multi-class probabilities flipped `15/22` cross-sample `p1` ROC-AUC ranking pairs on RSWT, whereas binary Platt scaling preserved strict rank monotonicity.
- **Modality Ablation**: Removing action text on RSWT (`E4`) lowered Macro-F1 by only `-0.7 pp`; MiniWoB++ `0/80 → 59/80` represents unpaired V1/V2 zero-shot alignment runs.

---

## 7. Licensing & Withheld Assets

- Source code in this repository is licensed under **Apache-2.0** ([`LICENSE`](../LICENSE)).
- No model checkpoints, screenshots, private paths, or third-party benchmark suites are redistributed. Experiments on **OpenApps** rely on its upstream repository (**CC BY-NC 4.0**), and `Qwen3-VL-8B-Instruct` remains governed by its upstream license.
