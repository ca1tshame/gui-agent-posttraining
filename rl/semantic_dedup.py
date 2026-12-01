"""Action-type-aware semantic deduplication and DOM signatures for GUI tree-branching."""

from __future__ import annotations

import json
import re
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse


def _clean_text(value: Any, limit: int = 80) -> str:
    txt = re.sub(r"\s+", " ", str(value or "").strip())
    return txt[:limit]


def _url_path(audit: Mapping[str, Any] | None) -> str:
    state = (audit or {}).get("state") or {}
    raw = str(state.get("url") or (audit or {}).get("url") or "")
    if not raw:
        return ""
    parsed = urlparse(raw)
    return parsed.path or "/"


def _element_signature(element: Mapping[str, Any] | None) -> tuple[Any, ...]:
    if not element:
        return ("none",)
    tag = str(element.get("tag") or "").lower()
    role = str(element.get("role") or "").lower()
    etype = str(element.get("type") or "").lower()
    href = str(element.get("href") or "")
    checked = element.get("checked")
    name = _clean_text(element.get("name"), 60)
    placeholder = _clean_text(element.get("placeholder"), 60)
    text = _clean_text(element.get("text"), 80)
    rect = element.get("rect") or {}
    # Use coarse geometry only when element lacks textual, attribute, or href identity.
    has_identity = bool(name or placeholder or text or href)
    geo: tuple[int, int] | tuple[()] = ()
    if not has_identity and rect:
        cx = int(round(float(rect.get("x", 0)) + float(rect.get("w", 0)) / 2.0)) // 24
        cy = int(round(float(rect.get("y", 0)) + float(rect.get("h", 0)) / 2.0)) // 24
        geo = (cx, cy)
    return (tag, role, etype, href, checked, name, placeholder, text, geo)


def semantic_signature(
    action: Mapping[str, Any] | None,
    audit_before: Mapping[str, Any] | None,
) -> tuple[Any, ...]:
    """Build an action-type-aware semantic key distinguishing decisions from coordinate jitter."""
    if not action:
        return ("invalid",)
    act = str(action.get("action") or "")
    state = (audit_before or {}).get("state") or {}
    upath = _url_path(audit_before)

    if act == "left_click":
        tgt = state.get("target") or state.get("hit") or {}
        ctx = state.get("context") or {}
        tgt_sig = _element_signature(tgt)
        ctx_text = _clean_text(ctx.get("text"), 80)
        return ("left_click", upath, tgt_sig, ctx_text)

    if act == "scroll":
        px = int(action.get("pixels") or 0)
        direction = "down" if px < 0 else ("up" if px > 0 else "zero")
        scrollers = state.get("scrollers") or []
        top_scroller = (
            (scrollers[0].get("tag"), scrollers[0].get("id"))
            if scrollers
            else ("page", "")
        )
        mag_bucket = min(4, max(1, abs(px) // 200)) if px != 0 else 0
        return ("scroll", upath, top_scroller, direction, mag_bucket)

    if act == "type":
        active = state.get("active") or {}
        return ("type", upath, _element_signature(active), str(action.get("text") or ""))

    if act == "key":
        keys = tuple(str(k).lower() for k in (action.get("keys") or []))
        return ("key", upath, keys)

    if act == "terminate":
        return ("terminate", str(action.get("status") or ""))

    return (act, upath, json.dumps(dict(action), sort_keys=True, ensure_ascii=False))


def is_dead_background_click(
    action: Mapping[str, Any] | None,
    audit_before: Mapping[str, Any] | None,
) -> bool:
    """Flag clicks landing on inert background/container tags that rarely advance GUI state."""
    if (action or {}).get("action") != "left_click":
        return False
    state = (audit_before or {}).get("state") or {}
    tgt = state.get("target") or {}
    tag = str(tgt.get("tag") or "").lower()
    role = str(tgt.get("role") or "").lower()
    interactive_tags = {"a", "button", "input", "textarea", "select", "label", "option"}
    interactive_roles = {"button", "link", "checkbox", "menuitem", "tab", "switch", "option"}
    if tag in interactive_tags or role in interactive_roles:
        return False
    if tgt.get("contenteditable") in ("true", True):
        return False
    return tag in {"html", "body", "main", "section", "form", "div", "ul", "ol", "header", "nav"}


def dedup_parsed_candidates(
    candidates: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Group candidate dicts by ``semantic_signature`` preserving first-seen representatives."""
    seen: dict[tuple[Any, ...], int] = {}
    groups: dict[tuple[Any, ...], list[int]] = {}
    invalid_count = 0
    for i, cand in enumerate(candidates):
        if not cand.get("parse_ok"):
            invalid_count += 1
            continue
        sig = semantic_signature(cand.get("parsed_action"), cand.get("audit_before"))
        if sig not in seen:
            seen[sig] = i
            groups[sig] = [i]
        else:
            groups[sig].append(i)
    rep_indices = sorted(seen.values())
    return {
        "total_candidates": len(candidates),
        "valid_candidates": len(candidates) - invalid_count,
        "invalid_candidates": invalid_count,
        "unique_semantic_count": len(rep_indices),
        "representative_indices": rep_indices,
        "signatures": [list(map(str, sig)) for sig in seen.keys()],
        "group_sizes": [len(groups[sig]) for sig in seen.keys()],
    }
