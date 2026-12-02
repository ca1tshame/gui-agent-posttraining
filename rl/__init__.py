"""V6/V7 GUI RL post-training: semantic tree-branching, RFT, Tree-DPO, Online RLOO, Pass@K screening & PPO-RLOO."""

from .batched_server import (
    BatchedPolicyServerConfig,
    build_generate_kwargs,
    strip_eos,
    subgroup_predict_requests,
)
from .dataset_builder import (
    assert_no_forbidden_overlap,
    build_preference_pair,
    canonical_tool_arguments,
    extract_rft_rows_from_episode,
    outcome_tuple,
)
from .pool_screener import (
    DifficultyScreenConfig,
    assert_v7_dataset_firewall,
    classify_task_difficulty_band,
    exclude_all_pass_tasks,
    summarize_screened_pool,
)
from .semantic_dedup import dedup_parsed_candidates, is_dead_background_click, semantic_signature
from .train_online_rloo import (
    OnlineRLOOConfig,
    compute_group_rloo_advantages,
    compute_rloo_reward,
    extract_step_examples,
    k3_kl_per_token,
    step_token_logp_temperature,
)
from .train_ppo_rloo import (
    PPORLOOConfig,
    compute_v7_rloo_reward,
    filter_and_score_rloo_groups,
    is_all_pass_pure_efficiency_group,
    ppo_clipped_rloo_step_loss,
)
from .train_rft_dpo import V6LoraTrainConfig, length_norm_dpo_loss, sequence_logp
from .tree_sampler import (
    TreeSamplerConfig,
    select_branch_steps,
    state_hash,
    step_to_exec_cmd,
    verify_replay_alignment,
)

__all__ = [
    "BatchedPolicyServerConfig",
    "DifficultyScreenConfig",
    "OnlineRLOOConfig",
    "PPORLOOConfig",
    "TreeSamplerConfig",
    "V6LoraTrainConfig",
    "assert_no_forbidden_overlap",
    "assert_v7_dataset_firewall",
    "build_generate_kwargs",
    "build_preference_pair",
    "canonical_tool_arguments",
    "classify_task_difficulty_band",
    "compute_group_rloo_advantages",
    "compute_rloo_reward",
    "compute_v7_rloo_reward",
    "dedup_parsed_candidates",
    "exclude_all_pass_tasks",
    "extract_rft_rows_from_episode",
    "extract_step_examples",
    "filter_and_score_rloo_groups",
    "is_all_pass_pure_efficiency_group",
    "is_dead_background_click",
    "k3_kl_per_token",
    "length_norm_dpo_loss",
    "outcome_tuple",
    "ppo_clipped_rloo_step_loss",
    "select_branch_steps",
    "semantic_signature",
    "sequence_logp",
    "state_hash",
    "step_to_exec_cmd",
    "step_token_logp_temperature",
    "strip_eos",
    "subgroup_predict_requests",
    "summarize_screened_pool",
    "verify_replay_alignment",
]
