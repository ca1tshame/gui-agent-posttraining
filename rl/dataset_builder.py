"""Build V6 RFT and Strict Semantic Step-DPO datasets with zero-leakage assertions."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import random
from typing import Any, Mapping, Sequence

from rl.semantic_dedup import semantic_signature


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_tool_arguments(raw: str, fallback_action: Mapping[str, Any]) -> dict[str, Any]:
    """Extract canonical ``computer_use`` arguments JSON from a ``<tool_call>`` wrapper."""
    start = raw.find("<tool_call>")
    end = raw.find("</tool_call>")
    if start >= 0 and end > start:
        try:
            obj = json.loads(raw[start + len("<tool_call>") : end].strip())
            args_obj = obj.get("arguments")
            if isinstance(args_obj, dict):
                return args_obj
        except Exception:
            pass
    return dict(fallback_action)


def outcome_tuple(passed: bool, sub_passed: int, n_steps: int) -> tuple[int, int, int]:
    """Lexicographic preference ranking key: whole-task pass > subtask count > fewer steps."""
    return (1 if passed else 0, int(sub_passed), -int(n_steps))


def extract_rft_rows_from_episode(
    episode: Mapping[str, Any],
    source_tag: str,
    goal_map: Mapping[str, str],
    *,
    check_image_exists: bool = True,
) -> list[dict[str, Any]]:
    """Extract RFT SFT rows from a passing rollout, skipping replayed prefixes and zero-delta duplicates."""
    rows: list[dict[str, Any]] = []
    steps = episode.get("steps") or []
    hist: list[dict[str, Any]] = []
    prev_sig: str | None = None
    tid = str(episode["task_id"])
    goal = str(episode.get("goal") or goal_map[tid])

    for i, step in enumerate(steps):
        if step.get("replayed"):
            if step.get("parsed_action"):
                hist.append(dict(step["parsed_action"]))
            continue
        if not step.get("parse_ok") or not step.get("parsed_action"):
            continue
        act = dict(step["parsed_action"])
        raw = str(step.get("raw_output") or "")
        if "<tool_call>" not in raw or "</tool_call>" not in raw:
            continue
        args_dict = canonical_tool_arguments(raw, act)

        raw_delta = step.get("visual_delta_96x54")
        delta = float(raw_delta if raw_delta is not None else 1.0)
        sig = json.dumps(act, sort_keys=True)
        is_exact_stagnant_dup = (
            sig == prev_sig and delta < 0.05 and act.get("action") != "terminate"
        )
        prev_sig = sig

        b_img = str(step.get("before_image") or "")
        image_ok = bool(b_img) and (not check_image_exists or pathlib.Path(b_img).exists())
        if not is_exact_stagnant_dup and image_ok:
            rows.append(
                {
                    "task_id": tid,
                    "parent_task_id": episode.get("component") or tid,
                    "before_image": b_img,
                    "before_sha256": step.get("before_sha256"),
                    "instruction": goal,
                    "visible_history": [dict(x) for x in hist[-4:]],
                    "tool_call_v2": args_dict,
                    "source": source_tag,
                    "step_idx": i,
                }
            )
        hist.append(act)
    return rows


def build_preference_pair(
    *,
    tid: str,
    comp: str,
    step_idx: int,
    b_img: str,
    b_sha: str,
    b_app_hash: str | None,
    goal: str,
    vis_hist: Sequence[Mapping[str, Any]],
    c1: Mapping[str, Any],
    c2: Mapping[str, Any],
    pair_source: str,
) -> tuple[dict[str, Any] | None, str]:
    """Construct a strict semantic preference pair when two candidates differ in semantic key & outcome."""
    if tuple(c1["sig"]) == tuple(c2["sig"]):
        return None, "skipped_same_semantic_sig"

    t1 = outcome_tuple(bool(c1["pass"]), int(c1["sub_passed"]), int(c1["n_steps"]))
    t2 = outcome_tuple(bool(c2["pass"]), int(c2["sub_passed"]), int(c2["n_steps"]))
    meaningful = (
        (bool(c1["pass"]) != bool(c2["pass"]))
        or (int(c1["sub_passed"]) != int(c2["sub_passed"]))
        or (
            bool(c1["pass"])
            and bool(c2["pass"])
            and abs(int(c1["n_steps"]) - int(c2["n_steps"])) >= 4
        )
    )
    if not meaningful:
        return None, "skipped_tie_or_small_delta"

    chosen, rejected = (c1, c2) if t1 > t2 else (c2, c1)
    if chosen["pass"] and not rejected["pass"]:
        strength = "strong_pass_vs_fail"
    elif int(chosen["sub_passed"]) > int(rejected["sub_passed"]):
        strength = "subtask_gain"
    else:
        strength = "efficiency_gain"

    pair = {
        "task_id": tid,
        "component": comp,
        "branch_step": int(step_idx),
        "before_image": b_img,
        "before_sha256": b_sha,
        "before_app_state_hash": b_app_hash,
        "instruction": goal,
        "visible_history": [dict(x) for x in list(vis_hist)[-4:]],
        "tool_call_v2": canonical_tool_arguments(str(chosen["raw"]), chosen["action"]),
        "chosen_tool_call_v2": canonical_tool_arguments(str(chosen["raw"]), chosen["action"]),
        "rejected_tool_call_v2": canonical_tool_arguments(str(rejected["raw"]), rejected["action"]),
        "chosen_action": dict(chosen["action"]),
        "rejected_action": dict(rejected["action"]),
        "chosen_semantic_sig": list(chosen["sig"]),
        "rejected_semantic_sig": list(rejected["sig"]),
        "chosen_outcome": {
            "pass": bool(chosen["pass"]),
            "sub_passed": int(chosen["sub_passed"]),
            "n_steps": int(chosen["n_steps"]),
        },
        "rejected_outcome": {
            "pass": bool(rejected["pass"]),
            "sub_passed": int(rejected["sub_passed"]),
            "n_steps": int(rejected["n_steps"]),
        },
        "preference_strength": strength,
        "pair_source": pair_source,
        "strict_same_input": True,
    }
    return pair, f"pair_{strength}"


def assert_no_forbidden_overlap(
    rows: Sequence[Mapping[str, Any]],
    forbidden_ids: set[str],
    forbidden_components: set[str],
    dataset_name: str = "dataset",
) -> None:
    """Fail-closed check ensuring zero task ID or component overlap with protected splits."""
    for row in rows:
        tid = str(row.get("task_id") or "")
        comp = str(row.get("component") or row.get("parent_task_id") or tid)
        if tid in forbidden_ids:
            raise AssertionError(f"Forbidden task overlap in {dataset_name}: {tid}")
        if comp in forbidden_components:
            raise AssertionError(f"Forbidden component overlap in {dataset_name}: {comp} (task={tid})")


def _load_forbidden_sets(
    task_freeze_json: pathlib.Path,
    fresh_holdout_json: pathlib.Path | None,
) -> tuple[set[str], set[str]]:
    frz = json.loads(task_freeze_json.read_text(encoding="utf-8"))
    forb_ids = {t["official_task_id"] for t in frz["tasks"] if t["split"] in ("dev", "heldout")}
    forb_comps = {t["component"] for t in frz["tasks"] if t["split"] in ("dev", "heldout")}
    if fresh_holdout_json is not None and fresh_holdout_json.exists():
        hold = json.loads(fresh_holdout_json.read_text(encoding="utf-8"))
        forb_ids |= {t["official_task_id"] for t in hold["tasks"]}
        forb_comps |= {t["component"] for t in hold["tasks"]}
    return forb_ids, forb_comps


def _build_goal_map(tasks_yaml: pathlib.Path, task_freeze_json: pathlib.Path) -> dict[str, str]:
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    lh = OmegaConf.to_container(OmegaConf.load(tasks_yaml), resolve=False)
    frz = json.loads(task_freeze_json.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for task in frz["tasks"]:
        tid = task["official_task_id"]
        if tid in lh:
            out[tid] = instantiate(OmegaConf.create(lh[tid])).goal
    return out


def build_datasets(
    *,
    tree_roots: Sequence[pathlib.Path],
    probe_root: pathlib.Path,
    replay_jsonl: pathlib.Path,
    task_freeze_json: pathlib.Path,
    fresh_holdout_json: pathlib.Path | None,
    tasks_yaml: pathlib.Path,
    out_dir: pathlib.Path,
    replay_ratio: float = 1.5,
    seed: int = 20261126,
) -> dict[str, Any]:
    """Assemble V6 RFT + expert-replay JSONL and Strict Semantic Step-DPO JSONL."""
    out_dir.mkdir(parents=True, exist_ok=True)
    forb_ids, forb_comps = _load_forbidden_sets(task_freeze_json, fresh_holdout_json)
    goal_map = _build_goal_map(tasks_yaml, task_freeze_json)

    rft_rows_self: list[dict[str, Any]] = []
    seen_ep_sigs: set[tuple[str, tuple[str, ...]]] = set()
    rft_source_counts: collections.Counter[str] = collections.Counter()

    def _maybe_add_ep(ep: Mapping[str, Any], src_tag: str) -> None:
        if not ep.get("oracle_terminal_success"):
            return
        tid = str(ep.get("task_id") or "")
        comp = str(ep.get("component") or tid)
        if tid in forb_ids or comp in forb_comps:
            raise AssertionError(f"Forbidden overlap in {src_tag}: {tid}")
        sig_seq = tuple(
            json.dumps(s.get("parsed_action"), sort_keys=True)
            for s in (ep.get("steps") or [])
            if s.get("parsed_action")
        )
        key = (tid, sig_seq)
        if key in seen_ep_sigs:
            return
        seen_ep_sigs.add(key)
        rft_rows_self.extend(extract_rft_rows_from_episode(ep, src_tag, goal_map))
        rft_source_counts[src_tag] += 1

    dpo_pairs: list[dict[str, Any]] = []
    dpo_stats: collections.Counter[str] = collections.Counter()
    seen_dpo_keys: set[tuple[str, str, str]] = set()

    def _try_add_pair(**kwargs: Any) -> None:
        c1, c2 = kwargs["c1"], kwargs["c2"]
        b_sha = kwargs["b_sha"]
        pair, reason = build_preference_pair(**kwargs)
        if pair is None:
            dpo_stats[reason] += 1
            return
        dkey = (
            str(b_sha),
            "|".join(pair["chosen_semantic_sig"]),
            "|".join(pair["rejected_semantic_sig"]),
        )
        if dkey in seen_dpo_keys:
            return
        seen_dpo_keys.add(dkey)
        dpo_pairs.append(pair)
        dpo_stats[reason] += 1
        dpo_stats[f"src_{kwargs['pair_source']}"] += 1

    def _harvest_exact_episode_forks(episodes: Sequence[Mapping[str, Any]], src_label: str) -> None:
        by_tid: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
        for ep in episodes:
            by_tid[str(ep["task_id"])].append(ep)
        for tid, grp in by_tid.items():
            comp = str(grp[0].get("component") or tid)
            goal = str(grp[0].get("goal") or goal_map[tid])
            for i in range(len(grp)):
                for j in range(i + 1, len(grp)):
                    e1, e2 = grp[i], grp[j]
                    s1, s2 = e1.get("steps") or [], e2.get("steps") or []
                    hist: list[dict[str, Any]] = []
                    for t in range(min(len(s1), len(s2))):
                        st1, st2 = s1[t], s2[t]
                        if not (st1.get("parse_ok") and st2.get("parse_ok")):
                            break
                        if st1.get("before_sha256") != st2.get("before_sha256"):
                            break
                        h1, h2 = st1.get("before_app_state_hash"), st2.get("before_app_state_hash")
                        if h1 and h2 and h1 != h2:
                            break
                        sig1 = semantic_signature(st1["parsed_action"], st1.get("audit_before"))
                        sig2 = semantic_signature(st2["parsed_action"], st2.get("audit_before"))
                        if sig1 != sig2:
                            b_img = str(st1.get("before_image") or "")
                            if b_img and pathlib.Path(b_img).exists():
                                _try_add_pair(
                                    tid=tid,
                                    comp=comp,
                                    step_idx=t,
                                    b_img=b_img,
                                    b_sha=st1["before_sha256"],
                                    b_app_hash=h1 or h2,
                                    goal=goal,
                                    vis_hist=hist,
                                    c1={
                                        "pass": bool(e1["oracle_terminal_success"]),
                                        "sub_passed": int(e1["subtask_eval"]["subtasks_passed"]),
                                        "n_steps": int(e1["n_steps"]),
                                        "action": st1["parsed_action"],
                                        "raw": st1["raw_output"],
                                        "sig": tuple(map(str, sig1)),
                                    },
                                    c2={
                                        "pass": bool(e2["oracle_terminal_success"]),
                                        "sub_passed": int(e2["subtask_eval"]["subtasks_passed"]),
                                        "n_steps": int(e2["n_steps"]),
                                        "action": st2["parsed_action"],
                                        "raw": st2["raw_output"],
                                        "sig": tuple(map(str, sig2)),
                                    },
                                    pair_source=src_label,
                                )
                            break
                        hist.append(st1["parsed_action"])

    for tag in ("m3_ep2_t07_k4", "m3_ep1_t07_k4"):
        ep_dir = probe_root / tag / "episodes"
        if ep_dir.exists():
            eps = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(ep_dir.glob("*.json"))]
            for ep in eps:
                _maybe_add_ep(ep, f"probe_{tag}")
            _harvest_exact_episode_forks(eps, f"probe_{tag}_exact_fork")

    for tree_root in tree_roots:
        if (tree_root / "base_episodes").exists():
            b_eps = [
                json.loads(p.read_text(encoding="utf-8"))
                for p in sorted((tree_root / "base_episodes").glob("*.json"))
            ]
            for ep in b_eps:
                _maybe_add_ep(ep, f"{tree_root.name}_base")
            _harvest_exact_episode_forks(b_eps, f"{tree_root.name}_exact_fork")

        if (tree_root / "tree_nodes").exists():
            for p in sorted((tree_root / "tree_nodes").glob("*.json")):
                node = json.loads(p.read_text(encoding="utf-8"))
                if node.get("status") != "branched":
                    dpo_stats[f"node_{node.get('status')}"] += 1
                    continue
                dpo_stats["node_branched"] += 1
                tid = str(node["task_id"])
                comp = str(node.get("component") or tid)
                if tid in forb_ids or comp in forb_comps:
                    raise AssertionError(f"Forbidden overlap in tree node: {tid}")
                b_img = str(node["before_image"])
                if not pathlib.Path(b_img).exists():
                    continue

                bo = node["base_outcome"]
                candidates = [
                    {
                        "kind": "base",
                        "pass": bool(bo["pass"]),
                        "sub_passed": int(bo["subtasks_passed"]),
                        "sub_total": int(bo["subtasks_total"]),
                        "n_steps": int(bo["n_steps"]),
                        "action": node["base_action"],
                        "raw": node["base_raw"],
                        "sig": tuple(node["base_semantic_sig"]),
                    }
                ]
                for br in node.get("branches") or []:
                    if "subtask_eval" not in br:
                        continue
                    if br.get("oracle_terminal_success"):
                        base_k = node["base_k"]
                        base_ep_p = tree_root / "base_episodes" / f"{tid}_k{base_k}.json"
                        if base_ep_p.exists():
                            b_ep = json.loads(base_ep_p.read_text(encoding="utf-8"))
                            prefix_s = b_ep["steps"][: node["branch_step"]]
                            suffix_s = [s for s in br["steps"] if not s.get("replayed")]
                            merged = dict(br)
                            merged["task_id"] = tid
                            merged["component"] = comp
                            merged["goal"] = node["goal"]
                            merged["steps"] = prefix_s + suffix_s
                            _maybe_add_ep(merged, f"{tree_root.name}_branch_rescued")

                    candidates.append(
                        {
                            "kind": f"branch_{br.get('branch_idx')}",
                            "pass": bool(br["oracle_terminal_success"]),
                            "sub_passed": int(br["subtask_eval"]["subtasks_passed"]),
                            "sub_total": int(br["subtask_eval"]["subtasks_total"]),
                            "n_steps": int(br["n_steps"]),
                            "action": br["forced_action"],
                            "raw": br["forced_raw"],
                            "sig": tuple(br["chosen_semantic_sig"]),
                        }
                    )

                for i in range(len(candidates)):
                    for j in range(i + 1, len(candidates)):
                        _try_add_pair(
                            tid=tid,
                            comp=comp,
                            step_idx=node["branch_step"],
                            b_img=b_img,
                            b_sha=node["before_sha256"],
                            b_app_hash=node.get("before_app_state_hash"),
                            goal=node["goal"],
                            vis_hist=node.get("visible_history") or [],
                            c1=candidates[i],
                            c2=candidates[j],
                            pair_source=f"{tree_root.name}_active_branch",
                        )

    m3_all = [json.loads(x) for x in replay_jsonl.read_text(encoding="utf-8").splitlines() if x.strip()]
    m3_eligible = [
        r
        for r in m3_all
        if r.get("task_id") not in forb_ids
        and (r.get("parent_task_id") or r.get("task_id")) not in forb_comps
        and pathlib.Path(r["before_image"]).exists()
    ]
    n_replay = min(len(m3_eligible), max(200, int(round(len(rft_rows_self) * replay_ratio))))
    rng = random.Random(seed)
    replay_sample = rng.sample(m3_eligible, n_replay)
    for row in replay_sample:
        row["source"] = f"m3_replay:{row.get('source', 'sft')}"

    rft_combined = rft_rows_self + replay_sample
    rng.shuffle(rft_combined)

    assert_no_forbidden_overlap(rft_combined, forb_ids, forb_comps, dataset_name="rft")
    assert_no_forbidden_overlap(dpo_pairs, forb_ids, forb_comps, dataset_name="dpo")

    rft_path = out_dir / "v6_rft_train.jsonl"
    dpo_path = out_dir / "v6_tree_dpo_train.jsonl"
    rft_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rft_combined), encoding="utf-8"
    )
    dpo_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dpo_pairs), encoding="utf-8"
    )

    manifest = {
        "rft_jsonl": str(rft_path),
        "rft_sha256": _sha256_file(rft_path),
        "rft_self_rows": len(rft_rows_self),
        "rft_replay_rows": len(replay_sample),
        "rft_total_rows": len(rft_combined),
        "rft_episodes_by_source": dict(rft_source_counts),
        "dpo_jsonl": str(dpo_path),
        "dpo_sha256": _sha256_file(dpo_path),
        "dpo_total_pairs": len(dpo_pairs),
        "dpo_stats": dict(dpo_stats),
        "leakage_checks_passed": True,
    }
    (out_dir / "v6_datasets_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build V6 RFT and Strict Semantic Step-DPO datasets.")
    parser.add_argument("--tree-roots", required=True, help="Comma-separated tree_collect directories")
    parser.add_argument("--probe-root", required=True)
    parser.add_argument("--replay-jsonl", required=True)
    parser.add_argument("--task-freeze-json", required=True)
    parser.add_argument("--fresh-holdout-json", default="")
    parser.add_argument("--tasks-yaml", required=True)
    parser.add_argument("--replay-ratio", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)

    manifest = build_datasets(
        tree_roots=[pathlib.Path(s.strip()) for s in args.tree_roots.split(",") if s.strip()],
        probe_root=pathlib.Path(args.probe_root),
        replay_jsonl=pathlib.Path(args.replay_jsonl),
        task_freeze_json=pathlib.Path(args.task_freeze_json),
        fresh_holdout_json=pathlib.Path(args.fresh_holdout_json) if args.fresh_holdout_json.strip() else None,
        tasks_yaml=pathlib.Path(args.tasks_yaml),
        out_dir=pathlib.Path(args.out_dir),
        replay_ratio=args.replay_ratio,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
