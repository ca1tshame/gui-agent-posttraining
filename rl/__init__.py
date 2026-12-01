"""V6 GUI RL post-training: semantic tree-branching, RFT, Length-Norm Tree-DPO, and Online RLOO."""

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
from .semantic_dedup import dedup_parsed_candidates, is_dead_background_click, semantic_signature
from .train_online_rloo import (
    OnlineRLOOConfig,
    compute_group_rloo_advantages,
    compute_rloo_reward,
    extract_step_examples,
    k3_kl_per_token,
    step_token_logp_temperature,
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
    "OnlineRLOOConfig",
    "TreeSamplerConfig",
    "V6LoraTrainConfig",
    "assert_no_forbidden_overlap",
    "build_generate_kwargs",
    "build_preference_pair",
    "canonical_tool_arguments",
    "compute_group_rloo_advantages",
    "compute_rloo_reward",
    "dedup_parsed_candidates",
    "extract_rft_rows_from_episode",
    "extract_step_examples",
    "is_dead_background_click",
    "k3_kl_per_token",
    "length_norm_dpo_loss",
    "outcome_tuple",
    "select_branch_steps",
    "semantic_signature",
    "sequence_logp",
    "state_hash",
    "step_to_exec_cmd",
    "step_token_logp_temperature",
    "strip_eos",
    "subgroup_predict_requests",
    "verify_replay_alignment",
]
