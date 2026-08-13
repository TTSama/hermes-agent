"""Materialize background-review skill writes as isolated P4 candidates.

The background reviewer already discovers learning signals and authors concrete
``skill_manage`` payloads.  This adapter snapshots those staged payloads into
the existing candidate workspace without weakening the explicit-only manual
``create_candidate`` API.
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from agent.skill_learning.promotion import content_hash
from hermes_constants import get_hermes_home


_SUPPORTED_ACTIONS = {"create", "edit", "patch", "write_file", "remove_file"}


def _now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _candidate_id(pending_id: str) -> str:
    safe = "".join(ch for ch in pending_id if ch.isalnum() or ch in "._-")
    if not safe:
        raise ValueError("pending write has no safe id")
    # user-approval/v1 requires candidate ids to be at least 16 characters.
    # Pending ids are intentionally short, so add a stable namespace segment.
    return f"auto-pending-{safe}"


def _candidate_root(candidate_id: str, state_root: Path | None = None) -> Path:
    root = state_root or get_hermes_home() / "state"
    return root / "skill-candidates" / candidate_id


def _evaluation_suite(summary: str, skill_name: str) -> dict[str, Any]:
    learning = summary.strip() or f"improve skill {skill_name}"
    return {
        "schema_version": "skill-eval-suite/v1",
        "generated_from": "background_review_pending",
        "cases": [
            {
                "case_id": "target-auto-learning",
                "kind": "target",
                "instruction": f"Verify the candidate achieves this learning: {learning}",
            },
            {
                "case_id": "regression-existing-behavior",
                "kind": "regression",
                "instruction": (
                    f"Verify existing behavior of skill {skill_name} remains available."
                ),
            },
            {
                "case_id": "negative-out-of-scope",
                "kind": "negative",
                "instruction": (
                    f"Verify skill {skill_name} does not activate for unrelated requests."
                ),
            },
            {
                "case_id": "side-effect-isolation",
                "kind": "side_effect",
                "instruction": "Verify the evaluation writes only inside its run directory.",
            },
        ],
    }


def _snapshot_existing(name: str, baseline_dir: Path) -> Path:
    from tools.skill_manager_tool import _find_skill

    existing = _find_skill(name)
    if not existing:
        raise ValueError(f"skill '{name}' no longer exists for candidate snapshot")
    source = Path(existing["path"])
    shutil.copytree(source, baseline_dir, dirs_exist_ok=True)
    return source


def _validate_skill_md(content: str, *, new_skill: bool) -> None:
    from tools.skill_manager_tool import _validate_content_size, _validate_frontmatter

    error = _validate_frontmatter(content, new_skill=new_skill)
    if error:
        raise ValueError(error)
    error = _validate_content_size(content)
    if error:
        raise ValueError(error)


def _resolve_candidate_target(candidate_dir: Path, file_path: str) -> Path:
    from tools.skill_manager_tool import _resolve_skill_target, _validate_file_path

    error = _validate_file_path(file_path)
    if error:
        raise ValueError(error)
    target, error = _resolve_skill_target(candidate_dir, file_path)
    if error or target is None:
        raise ValueError(error or "candidate target could not be resolved")
    return target


def _apply_payload(payload: dict[str, Any], candidate_dir: Path) -> str:
    from tools.skill_manager_tool import (
        MAX_SKILL_FILE_BYTES,
        _security_scan_skill,
        _validate_category,
        _validate_content_size,
        _validate_name,
    )

    action = str(payload.get("action") or "")
    name = str(payload.get("name") or "")
    if action not in _SUPPORTED_ACTIONS:
        raise ValueError(f"automatic candidate action '{action}' is not supported")
    error = _validate_name(name)
    if error:
        raise ValueError(error)

    if action == "create":
        from tools.skill_manager_tool import _find_skill

        if _find_skill(name):
            raise ValueError(f"a skill named '{name}' already exists")
        error = _validate_category(payload.get("category"))
        if error:
            raise ValueError(error)
        content = payload.get("content")
        if not isinstance(content, str):
            raise ValueError("content is required for create")
        _validate_skill_md(content, new_skill=True)
        candidate_dir.joinpath("SKILL.md").write_text(content, encoding="utf-8")

    elif action == "edit":
        content = payload.get("content")
        if not isinstance(content, str):
            raise ValueError("content is required for edit")
        _validate_skill_md(content, new_skill=False)
        candidate_dir.joinpath("SKILL.md").write_text(content, encoding="utf-8")

    elif action == "patch":
        old = payload.get("old_string")
        new = payload.get("new_string")
        if not isinstance(old, str) or not old:
            raise ValueError("old_string is required for patch")
        if not isinstance(new, str):
            raise ValueError("new_string is required for patch")
        file_path = payload.get("file_path")
        target = (
            _resolve_candidate_target(candidate_dir, str(file_path))
            if file_path
            else candidate_dir / "SKILL.md"
        )
        if not target.is_file():
            raise ValueError(f"candidate file not found: {target.relative_to(candidate_dir)}")
        from tools.fuzzy_match import fuzzy_find_and_replace

        current = target.read_text(encoding="utf-8")
        updated, _count, _strategy, match_error = fuzzy_find_and_replace(
            current,
            old,
            new,
            bool(payload.get("replace_all", False)),
        )
        if match_error:
            raise ValueError(match_error)
        error = _validate_content_size(
            updated,
            label=str(file_path or "SKILL.md"),
        )
        if error:
            raise ValueError(error)
        if not file_path:
            _validate_skill_md(updated, new_skill=False)
        target.write_text(updated, encoding="utf-8")

    elif action == "write_file":
        file_path = payload.get("file_path")
        content = payload.get("file_content")
        if not isinstance(file_path, str) or not file_path:
            raise ValueError("file_path is required for write_file")
        if not isinstance(content, str):
            raise ValueError("file_content is required for write_file")
        if len(content.encode("utf-8")) > MAX_SKILL_FILE_BYTES:
            raise ValueError("supporting file exceeds the skill file size limit")
        error = _validate_content_size(content, label=file_path)
        if error:
            raise ValueError(error)
        target = _resolve_candidate_target(candidate_dir, file_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    else:  # remove_file
        file_path = payload.get("file_path")
        if not isinstance(file_path, str) or not file_path:
            raise ValueError("file_path is required for remove_file")
        target = _resolve_candidate_target(candidate_dir, file_path)
        if not target.is_file():
            raise ValueError(f"candidate file not found: {file_path}")
        target.unlink()
        if target.parent != candidate_dir and not any(target.parent.iterdir()):
            target.parent.rmdir()

    skill_md = candidate_dir / "SKILL.md"
    if not skill_md.is_file():
        raise ValueError("candidate must contain SKILL.md")
    _validate_skill_md(skill_md.read_text(encoding="utf-8"), new_skill=action == "create")
    scan_error = _security_scan_skill(candidate_dir)
    if scan_error:
        raise ValueError(scan_error)
    return name


def materialize_background_candidate(
    record: dict[str, Any],
    *,
    state_root: Path | None = None,
) -> dict[str, Any]:
    """Snapshot one staged background skill payload into candidate state."""
    if record.get("origin") != "background_review":
        raise ValueError("only background-review writes become automatic candidates")
    pending_id = str(record.get("id") or "")
    candidate_id = _candidate_id(pending_id)
    final_root = _candidate_root(candidate_id, state_root)
    if final_root.exists():
        raise ValueError(f"candidate already exists: {candidate_id}")
    final_root.parent.mkdir(parents=True, exist_ok=True)
    temporary = final_root.parent / f".{candidate_id}.{uuid4().hex}.tmp"
    baseline_dir = temporary / "baseline"
    candidate_dir = temporary / "candidate"
    runs_dir = temporary / "runs"
    baseline_dir.mkdir(parents=True)
    candidate_dir.mkdir()
    runs_dir.mkdir()

    payload = record.get("payload")
    if not isinstance(payload, dict):
        shutil.rmtree(temporary, ignore_errors=True)
        raise ValueError("pending skill payload must be an object")
    action = str(payload.get("action") or "")
    name = str(payload.get("name") or "")
    snapshot_ref = "absent"
    try:
        if action != "create":
            source = _snapshot_existing(name, baseline_dir)
            snapshot_ref = str(source)
            shutil.copytree(baseline_dir, candidate_dir, dirs_exist_ok=True)
        skill_name = _apply_payload(payload, candidate_dir)
        cases_path = temporary / "cases.json"
        _write_json(cases_path, _evaluation_suite(str(record.get("summary") or ""), skill_name))
        created = _now()
        metadata = {
            "schema_version": "skill-candidate/v1",
            "candidate_id": candidate_id,
            "skill_name": skill_name,
            "lifecycle_state": "draft",
            "baseline": {
                "version": "absent" if action == "create" else "current",
                "manifest_hash": content_hash(baseline_dir),
                "snapshot_ref": snapshot_ref,
            },
            "candidate_hash": content_hash(candidate_dir),
            "eval_suite_hash": content_hash(cases_path),
            "hypothesis": str(record.get("summary") or ""),
            "evidence_ids": [f"pending:{pending_id}", "origin:background_review"],
            "source": {
                "kind": "background_review_pending",
                "pending_id": pending_id,
                "action": action,
            },
            "evaluation_policy": {
                "repetitions": 3,
                "requires_regression": True,
                "requires_negative": True,
                "blocker_pass_rate": 1.0,
                "side_effect_policy": "no-unauthorized-writes",
                "max_duration_ratio": 2.0,
                "max_token_ratio": 2.0,
            },
            "created_at": created,
            "updated_at": created,
        }
        _write_json(temporary / "candidate.json", metadata)
        os.replace(temporary, final_root)
        return {
            "candidate_id": candidate_id,
            "lifecycle_state": "draft",
            "candidate_hash": metadata["candidate_hash"],
        }
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def candidate_state(candidate_id: str) -> str:
    path = _candidate_root(candidate_id) / "candidate.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return str(payload.get("lifecycle_state") or "unknown")
    except (OSError, json.JSONDecodeError, TypeError):
        return "missing"


def reject_candidate(candidate_id: str) -> bool:
    path = _candidate_root(candidate_id) / "candidate.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return False
        payload["lifecycle_state"] = "rejected"
        payload["updated_at"] = _now()
        _write_json(path, payload)
        return True
    except (OSError, json.JSONDecodeError, TypeError):
        return False
