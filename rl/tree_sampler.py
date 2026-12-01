"""Concurrent SQLite-isolated OpenApps rollout, semantic Tree-Branching & RLOO collector.

Requires external ``open_apps``, ``browsergym``, ``gymnasium``, ``omegaconf``,
``hydra``, and ``Pillow`` only at runtime when driving live Chromium instances.
State hashing, command mapping, branch-node selection, and fail-closed replay
alignment checks are pure Python and CPU-testable.
"""

from __future__ import annotations

import argparse
import collections
from dataclasses import dataclass
import hashlib
import json
import multiprocessing
import pathlib
import time
import urllib.request
from typing import Any, Mapping, Sequence

from policy.eval_openapps import VIEWPORT_H, VIEWPORT_W, evaluate_composite_subtasks
from protocols.qwen_computer_use_v2 import Geometry, parse_tool_call
from rl.semantic_dedup import dedup_parsed_candidates, semantic_signature


@dataclass(frozen=True)
class TreeSamplerConfig:
    """Configuration for concurrent SQLite-isolated OpenApps tree branching and RLOO sampling."""

    api_url: str
    out_dir: str
    pool_json: str
    task_freeze_json: str
    tasks_yaml: str
    fresh_holdout_json: str = ""
    mode: str = "tree_collect"
    workers: int = 3
    base_k: int = 2
    g: int = 4
    n_tasks: int = 12
    round_idx: int = 0
    max_steps: int = 32
    max_branches: int = 3
    n_candidates: int = 6
    sample_temp: float = 0.9
    rollout_temp: float = 0.8
    task_slice: str = "active"
    seed: int = 281
    dev_layout: str = "openapps_dev_layout"


def state_hash(app_state: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 of an OpenApps state dictionary ignoring ``_``-prefixed keys."""
    clean = {k: v for k, v in app_state.items() if not str(k).startswith("_")}
    return hashlib.sha256(
        json.dumps(clean, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def step_to_exec_cmd(
    act: Mapping[str, Any],
    default_cmd: str,
    *,
    viewport_w: int = VIEWPORT_W,
    viewport_h: int = VIEWPORT_H,
) -> str:
    """Translate normalized policy scroll actions into explicit BrowserGym viewport scroll commands."""
    if act.get("action") == "scroll":
        coord = act["coordinate"]
        return (
            f"mouse_move({coord[0] * viewport_w / 1000!r},{coord[1] * viewport_h / 1000!r})\n"
            f"scroll(0,{-int(act['pixels'])!r})"
        )
    return default_cmd


def verify_replay_alignment(
    *,
    replay_ok: bool,
    expected_sha: str | None,
    got_sha: str,
    expected_state_hash: str | None,
    got_state_hash: str,
) -> dict[str, Any]:
    """Fail-closed alignment verification requiring both screenshot SHA and app-state SHA match."""
    sha_match = (not expected_sha) or (got_sha == expected_sha)
    state_match = (not expected_state_hash) or (got_state_hash == expected_state_hash)
    ok = bool(replay_ok and sha_match and state_match)
    if ok:
        return {"ok": True, "status": "aligned", "sha_match": True, "app_state_match": True}
    if not replay_ok:
        status = "replay_early_terminal"
    elif not sha_match:
        status = "replay_sha_mismatch"
    else:
        status = "replay_app_state_mismatch"
    return {
        "ok": False,
        "status": status,
        "sha_match": sha_match,
        "app_state_match": state_match,
    }


def select_branch_steps(episode: Mapping[str, Any], max_branches: int = 3) -> list[int]:
    """Select high-leverage decision step indices for semantic tree branching."""
    steps = [
        s
        for s in (episode.get("steps") or [])
        if s.get("parse_ok") and s.get("parsed_action") is not None
    ]
    if len(steps) < 3 or max_branches <= 0:
        return []

    candidates: list[int] = [1 if len(steps) > 1 else 0]
    high_leverage_tokens = (
        "open",
        "save",
        "create",
        "add",
        "submit",
        "send",
        "delete",
        "remove",
    )
    for i, step in enumerate(steps):
        act = step["parsed_action"]
        kind = act.get("action")
        state = (step.get("audit_before") or {}).get("state") or {}
        ctx = state.get("context") or {}
        tgt = state.get("target") or {}
        txt = (str(tgt.get("text") or "") + " " + str(ctx.get("text") or "")).lower()
        if kind == "left_click" and any(tok in txt for tok in high_leverage_tokens):
            candidates.append(i)
        elif kind == "left_click" and float(step.get("visual_delta_96x54") or 1.0) < 0.15:
            candidates.append(i)
        elif kind == "terminate":
            candidates.append(i)

    candidates.append(len(steps) // 2)
    picked: list[int] = []
    for idx in candidates:
        if 0 <= idx < len(steps) - 1 and all(abs(idx - p) >= 3 for p in picked):
            picked.append(idx)
        if len(picked) >= max_branches:
            break
    return picked


def _post_json(url: str, payload: Mapping[str, Any], timeout: int = 240) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def _get_json(url: str, timeout: int = 30) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.load(resp)


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_screenshot(page: Any, out_path: pathlib.Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            page.screenshot(path=str(out_path))
            return
        except Exception:
            if attempt == 2:
                raise
            page.wait_for_timeout(200)


def _load_task_map(cfg: TreeSamplerConfig) -> tuple[dict[str, Any], dict[str, Any], set[str], set[str]]:
    from omegaconf import OmegaConf

    frz = json.loads(pathlib.Path(cfg.task_freeze_json).read_text(encoding="utf-8"))
    lh = OmegaConf.to_container(OmegaConf.load(cfg.tasks_yaml), resolve=False)
    forb_ids = {t["official_task_id"] for t in frz["tasks"] if t["split"] in ("dev", "heldout")}
    forb_comps = {t["component"] for t in frz["tasks"] if t["split"] in ("dev", "heldout")}
    if cfg.fresh_holdout_json and pathlib.Path(cfg.fresh_holdout_json).exists():
        hold = json.loads(pathlib.Path(cfg.fresh_holdout_json).read_text(encoding="utf-8"))
        forb_ids |= {t["official_task_id"] for t in hold["tasks"]}
        forb_comps |= {t["component"] for t in hold["tasks"]}
    return frz, lh, forb_ids, forb_comps


def _run_episode_from_step(
    *,
    env: Any,
    server: Any,
    tobj: Any,
    initial_state: Mapping[str, Any],
    api_url: str,
    frame_dir: pathlib.Path,
    seed: int,
    max_steps: int,
    temperature: float,
    top_p: float,
    prefix_exec_cmds: Sequence[str] | None = None,
    prefix_parsed_acts: Sequence[Mapping[str, Any]] | None = None,
    forced_first_action: tuple[dict[str, Any], str, str] | None = None,
    expected_branch_sha: str | None = None,
    expected_branch_state_hash: str | None = None,
) -> dict[str, Any]:
    """Execute an OpenApps rollout from step 0 or replay a deterministic prefix + branch action."""
    from PIL import Image, ImageChops, ImageStat

    frame_dir.mkdir(parents=True, exist_ok=True)
    server.reset()
    env.reset(seed=seed)
    page = env.unwrapped.page
    page.wait_for_timeout(150)
    replay_initial = server.get_state()
    if prefix_exec_cmds and state_hash(replay_initial) != state_hash(initial_state):
        return {"status": "replay_initial_state_mismatch"}

    steps: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    consecutive_invalid = 0
    prev_action_sig: str | None = None
    same_no_prog = 0
    geom = Geometry(VIEWPORT_W, VIEWPORT_H)

    start_step = 0
    if prefix_exec_cmds:
        for i, (ecmd, pact) in enumerate(zip(prefix_exec_cmds, prefix_parsed_acts or [])):
            _, _, term, trunc, _ = env.step(ecmd)
            page = env.unwrapped.page
            page.wait_for_timeout(150)
            history.append(dict(pact))
            steps.append({"step_idx": i, "replayed": True, "parsed_action": dict(pact), "exec_cmd": ecmd})
            if term or trunc:
                return {"status": "replay_early_terminal", "replay_step": i}
        start_step = len(prefix_exec_cmds)

        b_path = frame_dir / f"{start_step:03d}_before.png"
        _safe_screenshot(page, b_path)
        b_sha = _sha256_file(b_path)
        cur_state_hash = state_hash(server.get_state())
        chk = verify_replay_alignment(
            replay_ok=True,
            expected_sha=expected_branch_sha,
            got_sha=b_sha,
            expected_state_hash=expected_branch_state_hash,
            got_state_hash=cur_state_hash,
        )
        if not chk["ok"]:
            return {
                "status": chk["status"],
                "expected_sha": expected_branch_sha,
                "got_sha": b_sha,
                "same_app_state": chk["app_state_match"],
            }

    t_ep = time.time()
    status = "running"
    terminate_status = None
    invalid_actions = 0
    repeat_events = 0

    for step_i in range(start_step, max_steps):
        before_path = frame_dir / f"{step_i:03d}_before.png"
        if not (prefix_exec_cmds and step_i == start_step and before_path.exists()):
            _safe_screenshot(page, before_path)
        before_sha = _sha256_file(before_path)
        before_state_hash = state_hash(server.get_state())

        if step_i == start_step and forced_first_action is not None:
            act, exec_cmd, raw = forced_first_action
            parse_ok, parse_err, lat_s = True, "", 0.0
        else:
            res = _post_json(
                api_url.rstrip("/") + "/predict",
                {
                    "image_path": str(before_path),
                    "instruction": tobj.goal,
                    "visible_history": history[-4:],
                    "visible_feedback": "",
                    "temperature": temperature,
                    "top_p": top_p,
                    "max_new_tokens": 128,
                },
            )
            raw = res["raw"]
            lat_s = res.get("latency_s")
            parse_ok = False
            parse_err = ""
            act = None
            exec_cmd = ""
            try:
                parsed = parse_tool_call(raw, geom, space="normalized", viewport=geom)
                act = dict(parsed.arguments)
                exec_cmd = step_to_exec_cmd(act, parsed.command)
                parse_ok = True
            except Exception as exc:
                parse_err = str(exc)

        audit_before = {"state": {"url": str(page.url)}}
        step_rec: dict[str, Any] = {
            "step_idx": step_i,
            "before_image": str(before_path),
            "before_sha256": before_sha,
            "before_app_state_hash": before_state_hash,
            "raw_output": raw,
            "latency_s": lat_s,
            "parse_ok": parse_ok,
            "parse_err": parse_err,
            "parsed_action": act,
            "audit_before": audit_before,
            "semantic_sig": list(map(str, semantic_signature(act, audit_before))) if parse_ok else ["invalid"],
        }

        if not parse_ok or act is None:
            invalid_actions += 1
            consecutive_invalid += 1
            history.append({"action": "invalid_parse", "error": parse_err[:40]})
            steps.append(step_rec)
            if consecutive_invalid >= 3:
                status = "repeated_invalid_action"
                break
            continue

        consecutive_invalid = 0
        if act["action"] == "terminate":
            status = "teacher_stop"
            terminate_status = act.get("status")
            steps.append(step_rec)
            break

        ob, rew, term, trunc, _ = env.step(exec_cmd)
        page = env.unwrapped.page
        page.wait_for_timeout(150)
        after_path = frame_dir / f"{step_i:03d}_after.png"
        _safe_screenshot(page, after_path)
        after_sha = _sha256_file(after_path)
        with Image.open(before_path) as ib, Image.open(after_path) as ia:
            delta = ImageStat.Stat(
                ImageChops.difference(
                    ib.convert("L").resize((96, 54)),
                    ia.convert("L").resize((96, 54)),
                )
            ).mean[0]
        err = str(ob.get("last_action_error") or "")
        sig = json.dumps(act, sort_keys=True)
        if sig == prev_action_sig and delta < 0.05:
            same_no_prog += 1
            repeat_events += 1
        else:
            same_no_prog = 0
        prev_action_sig = sig

        step_rec.update(
            {
                "exec_cmd": exec_cmd,
                "after_image": str(after_path),
                "after_sha256": after_sha,
                "visual_delta_96x54": round(delta, 4),
                "env_reward": float(rew),
                "env_terminated": bool(term),
                "env_truncated": bool(trunc),
                "env_error": err,
            }
        )
        steps.append(step_rec)
        history.append(act)

        if term or trunc:
            status = "env_terminated" if term else "env_truncated"
            break
        if same_no_prog >= 3:
            status = "repeated_action_fuse"
            break
    else:
        status = "step_budget"

    val_r, val_done, _, _ = env.unwrapped._task_validate()
    final_state = server.get_state()
    final_url = str(env.unwrapped.page.url)
    subtask_eval = evaluate_composite_subtasks(tobj, replay_initial, final_state, final_url)
    oracle_succ = bool(val_done and float(val_r) >= 1.0)
    return {
        "task_id": getattr(tobj, "task_id", ""),
        "seed": seed,
        "status": status,
        "terminate_status": terminate_status,
        "oracle_terminal_success": oracle_succ,
        "final_official_validation": {"reward": float(val_r), "done": bool(val_done)},
        "subtask_eval": subtask_eval,
        "n_steps": len(steps),
        "invalid_actions": invalid_actions,
        "repeat_events": repeat_events,
        "elapsed_s": round(time.time() - t_ep, 2),
        "initial_app_state_hash": state_hash(replay_initial),
        "steps": steps,
    }


def _collect_worker(
    wid: int,
    task_items: Sequence[Mapping[str, Any]],
    cfg: TreeSamplerConfig,
    result_q: Any,
) -> None:
    import gymnasium as gym
    from browsergym.core.action.highlevel import HighLevelActionSet
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from open_apps.mcp.appserver import AppServer
    from open_apps.tasks.add_tasks_to_browsergym import register_tasks_with_browsergym

    out_root = pathlib.Path(cfg.out_dir)
    logs_dir = out_root / f"worker_{wid}_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    _, lh, forb_ids, forb_comps = _load_task_map(cfg)

    tobj_map: dict[str, Any] = {}
    for row in task_items:
        tid = str(row["official_task_id"])
        comp = str(row["component"])
        if tid in forb_ids or comp in forb_comps:
            raise AssertionError(f"Protected split leakage blocked for task={tid}")
        tobj_map[tid] = instantiate(OmegaConf.create(lh[tid]))
    register_tasks_with_browsergym(list(tobj_map.values()))
    aset = HighLevelActionSet(subsets=["coord"], multiaction=True)
    server = AppServer(
        "todo",
        extra_overrides=[
            f"logs_dir={logs_dir}",
            "headless=True",
            f"seed={cfg.seed}",
            "apps/theme=dark",
            f"apps/start_page/layout={cfg.dev_layout}",
        ],
    )

    stats: collections.Counter[str] = collections.Counter()
    geom = Geometry(VIEWPORT_W, VIEWPORT_H)
    try:
        for row in task_items:
            tid = str(row["official_task_id"])
            comp = str(row["component"])
            tobj = tobj_map[tid]

            if cfg.mode == "rloo_collect":
                for gi in range(cfg.g):
                    ep_path = out_root / "episodes" / f"{tid}_g{gi}.json"
                    ep_path.parent.mkdir(parents=True, exist_ok=True)
                    env = gym.make(
                        "browsergym/" + tobj.task_id,
                        task_kwargs={"base_url": server.base_url, "screen_resolution": (VIEWPORT_W, VIEWPORT_H)},
                        action_mapping=aset.to_python_code,
                        headless=True,
                    )
                    try:
                        ep = _run_episode_from_step(
                            env=env,
                            server=server,
                            tobj=tobj,
                            initial_state={},
                            api_url=cfg.api_url,
                            frame_dir=out_root / "frames" / tid / f"g{gi}",
                            seed=cfg.seed,
                            max_steps=cfg.max_steps,
                            temperature=cfg.rollout_temp,
                            top_p=1.0,
                        )
                        ep["task_id"] = tid
                        ep["component"] = comp
                        ep["g_idx"] = gi
                        ep["goal"] = tobj.goal
                    finally:
                        env.close()
                    ep_path.write_text(json.dumps(ep, indent=2, ensure_ascii=False), encoding="utf-8")
                    stats["rloo_executed"] += 1
                    if ep["oracle_terminal_success"]:
                        stats["rloo_success"] += 1
                continue

            base_eps: list[dict[str, Any]] = []
            for k_idx in range(cfg.base_k):
                ep_path = out_root / "base_episodes" / f"{tid}_k{k_idx}.json"
                ep_path.parent.mkdir(parents=True, exist_ok=True)
                env = gym.make(
                    "browsergym/" + tobj.task_id,
                    task_kwargs={"base_url": server.base_url, "screen_resolution": (VIEWPORT_W, VIEWPORT_H)},
                    action_mapping=aset.to_python_code,
                    headless=True,
                )
                try:
                    ep = _run_episode_from_step(
                        env=env,
                        server=server,
                        tobj=tobj,
                        initial_state={},
                        api_url=cfg.api_url,
                        frame_dir=out_root / "frames" / tid / f"base_k{k_idx}",
                        seed=cfg.seed,
                        max_steps=cfg.max_steps,
                        temperature=0.7,
                        top_p=0.9,
                    )
                    ep["task_id"] = tid
                    ep["component"] = comp
                    ep["k_idx"] = k_idx
                finally:
                    env.close()
                ep_path.write_text(json.dumps(ep, indent=2, ensure_ascii=False), encoding="utf-8")
                base_eps.append(ep)
                stats["base_executed"] += 1
                if ep["oracle_terminal_success"]:
                    stats["base_success"] += 1

            seen_branch_nodes: set[tuple[str, Any]] = set()
            for ep_idx, ep in enumerate(base_eps):
                is_perfect_fast = bool(ep["oracle_terminal_success"]) and int(ep["n_steps"]) < 22
                if is_perfect_fast:
                    continue
                for b_step in select_branch_steps(ep, max_branches=cfg.max_branches):
                    node_file = out_root / "tree_nodes" / f"{tid}_k{ep_idx}_t{b_step:02d}.json"
                    node_file.parent.mkdir(parents=True, exist_ok=True)
                    if node_file.exists():
                        continue
                    node_key = (tid, ep["steps"][b_step].get("before_sha256"))
                    if node_key in seen_branch_nodes:
                        continue
                    seen_branch_nodes.add(node_key)

                    prefix_steps = ep["steps"][:b_step]
                    prefix_cmds = [s["exec_cmd"] for s in prefix_steps]
                    prefix_acts = [s["parsed_action"] for s in prefix_steps]
                    target_rec = ep["steps"][b_step]
                    exp_sha = target_rec.get("before_sha256")
                    exp_app_hash = target_rec.get("before_app_state_hash")

                    env = gym.make(
                        "browsergym/" + tobj.task_id,
                        task_kwargs={"base_url": server.base_url, "screen_resolution": (VIEWPORT_W, VIEWPORT_H)},
                        action_mapping=aset.to_python_code,
                        headless=True,
                    )
                    try:
                        server.reset()
                        env.reset(seed=cfg.seed)
                        page = env.unwrapped.page
                        page.wait_for_timeout(150)
                        init_state = server.get_state()
                        replay_ok = True
                        for pc in prefix_cmds:
                            _, _, term, trunc, _ = env.step(pc)
                            page = env.unwrapped.page
                            page.wait_for_timeout(150)
                            if term or trunc:
                                replay_ok = False
                                break
                        node_dir = out_root / "tree_frames" / tid / f"k{ep_idx}_t{b_step:02d}"
                        node_dir.mkdir(parents=True, exist_ok=True)
                        node_img = node_dir / "branch_before.png"
                        _safe_screenshot(page, node_img)
                        got_sha = _sha256_file(node_img)
                        got_app_hash = state_hash(server.get_state())
                        chk = verify_replay_alignment(
                            replay_ok=replay_ok,
                            expected_sha=exp_sha,
                            got_sha=got_sha,
                            expected_state_hash=exp_app_hash,
                            got_state_hash=got_app_hash,
                        )
                        if not chk["ok"]:
                            node_file.write_text(
                                json.dumps(
                                    {
                                        "task_id": tid,
                                        "base_k": ep_idx,
                                        "branch_step": b_step,
                                        "status": "replay_mismatch",
                                        "sha_match": chk["sha_match"],
                                        "app_state_match": chk["app_state_match"],
                                    },
                                    indent=2,
                                ),
                                encoding="utf-8",
                            )
                            stats["replay_mismatch"] += 1
                            continue

                        cand_res = _post_json(
                            cfg.api_url.rstrip("/") + "/sample_candidates",
                            {
                                "image_path": str(node_img),
                                "instruction": tobj.goal,
                                "visible_history": prefix_acts[-4:],
                                "n_candidates": cfg.n_candidates,
                                "temperature": cfg.sample_temp,
                                "top_p": 0.95,
                                "max_new_tokens": 128,
                            },
                        )
                        parsed_cands: list[dict[str, Any]] = []
                        audit_now = {"state": {"url": str(page.url)}}
                        for raw in cand_res["candidates"]:
                            try:
                                parsed = parse_tool_call(raw, geom, space="normalized", viewport=geom)
                                act = dict(parsed.arguments)
                                parsed_cands.append(
                                    {
                                        "parse_ok": True,
                                        "raw": raw,
                                        "parsed_action": act,
                                        "exec_cmd": step_to_exec_cmd(act, parsed.command),
                                        "audit_before": audit_now,
                                        "semantic_sig": semantic_signature(act, audit_now),
                                    }
                                )
                            except Exception as exc:
                                parsed_cands.append({"parse_ok": False, "raw": raw, "err": str(exc)})
                        dedup = dedup_parsed_candidates(parsed_cands)
                        stats["nodes_probed"] += 1
                    finally:
                        env.close()

                    base_sig = semantic_signature(target_rec["parsed_action"], target_rec["audit_before"])
                    alt_indices = [
                        idx
                        for idx in dedup["representative_indices"]
                        if parsed_cands[idx]["semantic_sig"] != base_sig
                    ][:2]
                    if not alt_indices:
                        node_file.write_text(
                            json.dumps(
                                {
                                    "task_id": tid,
                                    "base_k": ep_idx,
                                    "branch_step": b_step,
                                    "status": "skipped_single_semantic",
                                    "before_sha256": got_sha,
                                    "before_app_state_hash": got_app_hash,
                                    "dedup": dedup,
                                    "branches": [],
                                },
                                indent=2,
                                ensure_ascii=False,
                            ),
                            encoding="utf-8",
                        )
                        stats["skipped_single_semantic"] += 1
                        continue

                    branches_out = []
                    for b_i, cand_idx in enumerate(alt_indices):
                        cand = parsed_cands[cand_idx]
                        env = gym.make(
                            "browsergym/" + tobj.task_id,
                            task_kwargs={"base_url": server.base_url, "screen_resolution": (VIEWPORT_W, VIEWPORT_H)},
                            action_mapping=aset.to_python_code,
                            headless=True,
                        )
                        try:
                            b_ep = _run_episode_from_step(
                                env=env,
                                server=server,
                                tobj=tobj,
                                initial_state=init_state,
                                api_url=cfg.api_url,
                                frame_dir=node_dir / f"branch_{b_i}",
                                seed=cfg.seed,
                                max_steps=cfg.max_steps,
                                temperature=0.35,
                                top_p=0.9,
                                prefix_exec_cmds=prefix_cmds,
                                prefix_parsed_acts=prefix_acts,
                                forced_first_action=(cand["parsed_action"], cand["exec_cmd"], cand["raw"]),
                                expected_branch_sha=got_sha,
                                expected_branch_state_hash=got_app_hash,
                            )
                        finally:
                            env.close()
                        b_ep["branch_idx"] = b_i
                        b_ep["chosen_semantic_sig"] = list(map(str, cand["semantic_sig"]))
                        b_ep["forced_action"] = cand["parsed_action"]
                        b_ep["forced_raw"] = cand["raw"]
                        branches_out.append(b_ep)
                        stats["branches_executed"] += 1
                        if b_ep.get("oracle_terminal_success"):
                            stats["branch_success"] += 1

                    node_file.write_text(
                        json.dumps(
                            {
                                "task_id": tid,
                                "component": comp,
                                "base_k": ep_idx,
                                "branch_step": b_step,
                                "status": "branched",
                                "goal": tobj.goal,
                                "seed": cfg.seed,
                                "visible_history": prefix_acts[-4:],
                                "before_image": str(node_img),
                                "before_sha256": got_sha,
                                "before_app_state_hash": got_app_hash,
                                "dedup": dedup,
                                "base_action": target_rec["parsed_action"],
                                "base_raw": target_rec["raw_output"],
                                "base_semantic_sig": list(map(str, base_sig)),
                                "base_outcome": {
                                    "pass": bool(ep["oracle_terminal_success"]),
                                    "subtasks_passed": ep["subtask_eval"]["subtasks_passed"],
                                    "subtasks_total": ep["subtask_eval"]["subtasks_total"],
                                    "n_steps": ep["n_steps"],
                                },
                                "branches": branches_out,
                            },
                            indent=2,
                            ensure_ascii=False,
                        ),
                        encoding="utf-8",
                    )
    finally:
        server.close()

    result_q.put({"worker_id": wid, "stats": dict(stats)})


def run_collection(cfg: TreeSamplerConfig) -> dict[str, Any]:
    """Launch SQLite-isolated OpenApps rollout workers for tree branching or online RLOO."""
    out_root = pathlib.Path(cfg.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    pool_doc = json.loads(pathlib.Path(cfg.pool_json).read_text(encoding="utf-8"))

    if cfg.mode == "rloo_collect":
        cands = (
            pool_doc["tiers"]["tier_medium"]
            + pool_doc["tiers"]["tier_unexplored"]
            + pool_doc["tiers"]["tier_hard"]
        )
        start = (cfg.round_idx * cfg.n_tasks) % max(1, len(cands) - cfg.n_tasks + 1)
        picked = cands[start : start + cfg.n_tasks]
    elif cfg.task_slice == "active":
        picked = pool_doc["active_curriculum"]
    else:
        active_ids = {t["official_task_id"] for t in pool_doc["active_curriculum"]}
        rem_unexp = [
            t for t in pool_doc["tiers"]["tier_unexplored"] if t["official_task_id"] not in active_ids
        ]
        rem_med = [t for t in pool_doc["tiers"]["tier_medium"] if t["official_task_id"] not in active_ids]
        picked = pool_doc["tiers"]["tier_hard"] + rem_unexp + rem_med[:4]

    shards: list[list[dict[str, Any]]] = [[] for _ in range(cfg.workers)]
    for i, task in enumerate(picked):
        shards[i % cfg.workers].append(task)

    ctx = multiprocessing.get_context("spawn")
    rq = ctx.Queue()
    procs = [
        ctx.Process(target=_collect_worker, args=(wid, shards[wid], cfg, rq))
        for wid in range(cfg.workers)
    ]
    t0 = time.time()
    for pr in procs:
        pr.start()
    worker_res = [rq.get(timeout=28800) for _ in procs]
    for pr in procs:
        pr.join(timeout=60)
    if not all(pr.exitcode == 0 for pr in procs):
        raise RuntimeError(f"Sampler worker failed with exit codes {[pr.exitcode for pr in procs]}")

    srv_stats = _get_json(cfg.api_url.rstrip("/") + "/stats")
    summary = {
        "mode": cfg.mode,
        "elapsed_s": round(time.time() - t0, 2),
        "workers": worker_res,
        "server_stats": srv_stats,
        "n_active_tasks": len(picked),
    }
    (out_root / "collection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Concurrent SQLite-isolated OpenApps rollout, tree-branching & RLOO collector."
    )
    parser.add_argument("--mode", choices=("tree_collect", "rloo_collect"), required=True)
    parser.add_argument("--api-url", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--pool-json", required=True)
    parser.add_argument("--task-freeze-json", required=True)
    parser.add_argument("--tasks-yaml", required=True)
    parser.add_argument("--fresh-holdout-json", default="")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--base-k", type=int, default=2)
    parser.add_argument("--g", type=int, default=4)
    parser.add_argument("--n-tasks", type=int, default=12)
    parser.add_argument("--round-idx", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=32)
    parser.add_argument("--max-branches", type=int, default=3)
    parser.add_argument("--n-candidates", type=int, default=6)
    parser.add_argument("--sample-temp", type=float, default=0.9)
    parser.add_argument("--rollout-temp", type=float, default=0.8)
    parser.add_argument("--task-slice", choices=("active", "expand_ep1"), default="active")
    parser.add_argument("--seed", type=int, default=281)
    args = parser.parse_args(argv)

    cfg = TreeSamplerConfig(
        api_url=args.api_url,
        out_dir=args.out_dir,
        pool_json=args.pool_json,
        task_freeze_json=args.task_freeze_json,
        tasks_yaml=args.tasks_yaml,
        fresh_holdout_json=args.fresh_holdout_json,
        mode=args.mode,
        workers=args.workers,
        base_k=args.base_k,
        g=args.g,
        n_tasks=args.n_tasks,
        round_idx=args.round_idx,
        max_steps=args.max_steps,
        max_branches=args.max_branches,
        n_candidates=args.n_candidates,
        sample_temp=args.sample_temp,
        rollout_temp=args.rollout_temp,
        task_slice=args.task_slice,
        seed=args.seed,
    )
    summary = run_collection(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
