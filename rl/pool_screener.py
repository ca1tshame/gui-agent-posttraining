"""V7 Pass@K difficulty-band screening, dynamic all-pass exclusion, and dataset firewall."""

from __future__ import annotations

import argparse
import collections
from dataclasses import dataclass
import json
import math
import pathlib
from typing import Any, Iterable, Mapping, Sequence


@dataclass(frozen=True)
class DifficultyScreenConfig:
    """Thresholds governing V7 Pass@K medium-hard pool construction."""

    k: int = 4
    max_steps: int = 35
    temperature: float = 0.8
    low_threshold: float = 0.25
    easy_threshold: float = 0.75
    min_subtask_std: float = 0.12
    target_pool_size: int = 24


def classify_task_difficulty_band(
    pass_rate: float,
    subtask_rate_std: float,
    *,
    low_threshold: float = 0.25,
    easy_threshold: float = 0.75,
    min_subtask_std: float = 0.12,
) -> str:
    """Assign a task to its Pass@K difficulty band for Online RLOO sampling."""
    if low_threshold <= pass_rate <= easy_threshold:
        return "medium_hard_band"
    if pass_rate > easy_threshold:
        return "too_easy_gt75"
    if subtask_rate_std >= min_subtask_std:
        return "subtask_var_only"
    return "zero_var_hard"


def summarize_screened_pool(
    rollout_rows: Sequence[Mapping[str, Any]],
    *,
    low_threshold: float = 0.25,
    easy_threshold: float = 0.75,
    min_subtask_std: float = 0.12,
    target_pool_size: int = 24,
) -> dict[str, Any]:
    """Aggregate Pass@K rollout outcomes and select high-variance tasks for RLOO."""
    by_tid: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for row in rollout_rows:
        by_tid[str(row["task_id"])].append(row)

    task_stats: list[dict[str, Any]] = []
    for tid, grp in sorted(by_tid.items()):
        pr = sum(1 for x in grp if x.get("pass")) / len(grp)
        sub_rates = [
            float(x.get("subtasks_passed") or 0) / max(1, int(x.get("subtasks_total") or 1))
            for x in grp
        ]
        mean_sr = sum(sub_rates) / len(sub_rates)
        std_sr = math.sqrt(sum((s - mean_sr) ** 2 for s in sub_rates) / len(sub_rates))
        band = classify_task_difficulty_band(
            pr,
            std_sr,
            low_threshold=low_threshold,
            easy_threshold=easy_threshold,
            min_subtask_std=min_subtask_std,
        )
        task_stats.append(
            {
                "task_id": tid,
                "component": str(grp[0].get("component", tid)),
                "pass_count": sum(1 for x in grp if x.get("pass")),
                "k": len(grp),
                "pass_rate": round(pr, 4),
                "mean_subtask_rate": round(mean_sr, 4),
                "subtask_rate_std": round(std_sr, 4),
                "band": band,
            }
        )

    med_hard = [t for t in task_stats if t["band"] == "medium_hard_band"]
    sub_var = sorted(
        [t for t in task_stats if t["band"] == "subtask_var_only"],
        key=lambda x: (-float(x["subtask_rate_std"]), str(x["task_id"])),
    )
    extra_slots = max(0, int(target_pool_size) - len(med_hard))
    rloo_pool = med_hard + sub_var[:extra_slots]

    return {
        "n_screened": len(task_stats),
        "band_counts": dict(collections.Counter(t["band"] for t in task_stats)),
        "n_rloo_pool": len(rloo_pool),
        "rloo_pool": rloo_pool,
        "all_screened": task_stats,
    }


def exclude_all_pass_tasks(
    pool_task_ids: Sequence[str],
    prior_round_episodes: Sequence[Mapping[str, Any]],
) -> tuple[list[str], list[str]]:
    """Exclude tasks that passed every rollout in the prior round from subsequent RLOO rounds."""
    by_tid: dict[str, list[bool]] = collections.defaultdict(list)
    for ep in prior_round_episodes:
        if "oracle_terminal_success" in ep and "task_id" in ep:
            by_tid[str(ep["task_id"])].append(bool(ep["oracle_terminal_success"]))

    excluded = sorted(tid for tid, flags in by_tid.items() if flags and all(flags))
    excluded_set = set(excluded)
    remaining = [tid for tid in pool_task_ids if tid not in excluded_set]
    return remaining, excluded


def assert_v7_dataset_firewall(
    rows: Iterable[Mapping[str, Any]],
    *,
    forbidden_ids: set[str],
    forbidden_components: set[str],
    forbidden_goals: set[str],
    dev_img_goal_pairs: set[tuple[str | None, str]],
    dev_img_shas: set[str] | None = None,
) -> dict[str, Any]:
    """Verify multi-level zero-leakage guarantees across task IDs, components, goals, and frames.

    Exact blank-UI screenshot SHAs shared across unrelated OpenApps start pages are tracked
    separately via ``blank_ui_sha_hits`` while enforcing zero ``(image_sha, goal)`` overlap.
    """
    comb_ids: set[str] = set()
    comb_pids: set[str] = set()
    comb_goals: set[str] = set()
    comb_img_goals: set[tuple[str | None, str]] = set()
    blank_ui_sha_hits = 0

    for r in rows:
        tid = str(r.get("task_id") or "")
        pid = str(r.get("parent_task_id") or r.get("component") or tid)
        goal = str(r.get("instruction") or r.get("goal") or "")
        img_sha = r.get("before_img_sha256") or r.get("before_sha256")
        if tid:
            comb_ids.add(tid)
        if pid:
            comb_pids.add(pid)
        if goal:
            comb_goals.add(goal)
        comb_img_goals.add((str(img_sha) if img_sha is not None else None, goal))
        if dev_img_shas and img_sha in dev_img_shas:
            blank_ui_sha_hits += 1

    overlap_checks = {
        "task_id_overlap": len((comb_ids | comb_pids) & forbidden_ids),
        "component_overlap": len((comb_ids | comb_pids) & forbidden_components),
        "goal_overlap": len(comb_goals & forbidden_goals),
        "img_goal_pair_overlap": len(comb_img_goals & dev_img_goal_pairs),
    }
    if any(v != 0 for v in overlap_checks.values()):
        raise AssertionError(f"Forbidden dataset leakage detected: {overlap_checks}")

    return {
        "overlap_checks": overlap_checks,
        "blank_ui_sha_hits": blank_ui_sha_hits,
        "leakage_checks_passed": True,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Summarize offline Pass@K rollouts into medium-hard difficulty bands."
    )
    parser.add_argument("--rollouts-dir", required=True, help="Directory with episodes/*.json files.")
    parser.add_argument("--out-json", required=True, help="Output path for screened pool summary JSON.")
    parser.add_argument("--low-threshold", type=float, default=0.25)
    parser.add_argument("--easy-threshold", type=float, default=0.75)
    parser.add_argument("--min-subtask-std", type=float, default=0.12)
    parser.add_argument("--target-pool-size", type=int, default=24)
    args = parser.parse_args(argv)

    rdir = pathlib.Path(args.rollouts_dir)
    ep_dir = rdir / "episodes" if (rdir / "episodes").is_dir() else rdir
    rows: list[dict[str, Any]] = []
    for p in sorted(ep_dir.glob("*.json")):
        ep = json.loads(p.read_text(encoding="utf-8"))
        if "oracle_terminal_success" in ep and "subtask_eval" in ep:
            se = ep["subtask_eval"]
            rows.append(
                {
                    "task_id": ep["task_id"],
                    "component": ep.get("component", ep["task_id"]),
                    "pass": bool(ep["oracle_terminal_success"]),
                    "subtasks_passed": int(se.get("subtasks_passed") or 0),
                    "subtasks_total": max(1, int(se.get("subtasks_total") or 1)),
                }
            )

    summary = summarize_screened_pool(
        rows,
        low_threshold=args.low_threshold,
        easy_threshold=args.easy_threshold,
        min_subtask_std=args.min_subtask_std,
        target_pool_size=args.target_pool_size,
    )
    out_path = pathlib.Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "n_screened": summary["n_screened"],
                "band_counts": summary["band_counts"],
                "n_rloo_pool": summary["n_rloo_pool"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
