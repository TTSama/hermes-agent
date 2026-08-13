"""Durable Feishu approval requests for evaluated Skill candidates.

The card callback is deliberately narrower than promotion: it can only mint a
hash-bound ``user-approval/v1`` envelope for a candidate whose evaluation is
still eligible.  Git writes remain the responsibility of the explicit
``hermes skill-learning promote`` command.
"""

from __future__ import annotations

import json
import re
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from agent.skill_learning.promotion import content_hash
from hermes_constants import get_hermes_home
from utils import atomic_json_write


_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_REQUEST_LOCK = threading.Lock()


def _now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    atomic_json_write(path, value, indent=2, sort_keys=True, mode=0o600)


def _root(state_root: Path | None = None) -> Path:
    return state_root or get_hermes_home() / "state"


def _candidate_root(candidate_id: str, state_root: Path | None = None) -> Path:
    if not _SAFE_ID.fullmatch(candidate_id):
        raise ValueError("candidate id contains unsupported characters")
    return _root(state_root) / "skill-candidates" / candidate_id


def _request_path(action_id: str, state_root: Path | None = None) -> Path:
    if not _SAFE_ID.fullmatch(action_id):
        raise ValueError("approval action id contains unsupported characters")
    return _root(state_root) / "skill-approvals" / f"{action_id}.json"


def _verified_candidate(candidate_id: str, state_root: Path | None = None) -> dict[str, Any]:
    if not 16 <= len(candidate_id) <= 64:
        raise ValueError("candidate id does not satisfy the approval contract")
    root = _candidate_root(candidate_id, state_root)
    metadata = _read_json(root / "candidate.json")
    if metadata.get("candidate_id") != candidate_id:
        raise ValueError("candidate metadata id mismatch")
    if metadata.get("lifecycle_state") != "ready_for_approval":
        raise ValueError("candidate is not ready for approval")

    summary_path = root / "eval-summary.json"
    cases_path = root / "cases.json"
    summary = _read_json(summary_path)
    if summary.get("schema_version") != "eval-summary/v2":
        raise ValueError("candidate evaluation summary schema is unsupported")
    if summary.get("candidate_id") != candidate_id or summary.get("verdict") != "eligible":
        raise ValueError("candidate evaluation is not eligible")

    bindings = {
        "candidate_hash": content_hash(root / "candidate"),
        "baseline_manifest_hash": content_hash(root / "baseline"),
        "eval_suite_hash": content_hash(cases_path),
        "eval_summary_hash": content_hash(summary_path),
    }
    expected = {
        "candidate_hash": metadata.get("candidate_hash"),
        "baseline_manifest_hash": (metadata.get("baseline") or {}).get("manifest_hash"),
        "eval_suite_hash": metadata.get("eval_suite_hash"),
        "eval_summary_hash": metadata.get("eval_summary_hash"),
    }
    for field, actual in bindings.items():
        if expected[field] != actual:
            raise ValueError(f"candidate approval binding mismatch: {field}")
    if summary.get("candidate_hash") != bindings["candidate_hash"]:
        raise ValueError("evaluation summary candidate hash mismatch")
    if summary.get("baseline_manifest_hash") != bindings["baseline_manifest_hash"]:
        raise ValueError("evaluation summary baseline hash mismatch")

    completed_at = str(summary.get("completed_at") or "")
    try:
        completed = datetime.fromisoformat(completed_at.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("evaluation summary requires an ISO-8601 completed_at") from error
    if completed.tzinfo is None:
        raise ValueError("evaluation summary completed_at requires a time zone")

    version_stamp = completed.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    candidate_digest = bindings["candidate_hash"].removeprefix("sha256:")
    return {
        "root": root,
        "metadata": metadata,
        "summary": summary,
        "skill_name": str(metadata.get("skill_name") or ""),
        "target_release_version": f"auto-{version_stamp}-{candidate_digest[:8]}",
        **bindings,
    }


def candidate_id_for_pending(pending_id: str) -> str | None:
    """Resolve an automatic pending write to its isolated candidate."""
    from tools import write_approval as wa

    record = wa.get_pending(wa.SKILLS, pending_id)
    if not record or not record.get("requires_candidate_promotion"):
        return None
    candidate_id = str(record.get("candidate_id") or "").strip()
    if not candidate_id:
        raise ValueError("automatic candidate generation did not complete")
    return candidate_id


def create_approval_request(
    *,
    candidate_id: str,
    bound_user_id: str,
    chat_id: str,
    state_root: Path | None = None,
) -> dict[str, Any]:
    """Persist the server-side state referenced by an opaque card action id."""
    user = str(bound_user_id or "").strip()
    chat = str(chat_id or "").strip()
    if not user or not chat:
        raise ValueError("Feishu approval requires a bound user and chat")
    verified = _verified_candidate(candidate_id, state_root)
    action_id = f"skill-approval-{uuid4().hex}"
    created_at = _now()
    request = {
        "schema_version": "skill-approval-request/v1",
        "approval_id": f"approval-{uuid4().hex}",
        "action_id": action_id,
        "gateway_assertion_id": f"gateway-{uuid4().hex}",
        "state": "pending",
        "channel": "feishu_verified",
        "bound_user_id": user,
        "chat_id": chat,
        "candidate_id": candidate_id,
        "skill_name": verified["skill_name"],
        "candidate_hash": verified["candidate_hash"],
        "baseline_manifest_hash": verified["baseline_manifest_hash"],
        "eval_suite_hash": verified["eval_suite_hash"],
        "eval_summary_hash": verified["eval_summary_hash"],
        "target_release_version": verified["target_release_version"],
        "created_at": created_at,
        "updated_at": created_at,
    }
    _write_json(_request_path(action_id, state_root), request)
    return request


def load_approval_request(
    action_id: str,
    *,
    state_root: Path | None = None,
) -> dict[str, Any]:
    return _read_json(_request_path(action_id, state_root))


def mark_delivery_failed(
    action_id: str,
    *,
    error: str = "card delivery failed",
    state_root: Path | None = None,
) -> None:
    with _REQUEST_LOCK:
        request = load_approval_request(action_id, state_root=state_root)
        if request.get("state") == "pending":
            request["state"] = "delivery_failed"
            request["delivery_error"] = str(error)[:500]
            request["updated_at"] = _now()
            _write_json(_request_path(action_id, state_root), request)


def _request_matches_candidate(
    request: dict[str, Any],
    verified: dict[str, Any],
) -> None:
    checks = {
        "candidate_id": verified["metadata"]["candidate_id"],
        "skill_name": verified["skill_name"],
        "candidate_hash": verified["candidate_hash"],
        "baseline_manifest_hash": verified["baseline_manifest_hash"],
        "eval_suite_hash": verified["eval_suite_hash"],
        "eval_summary_hash": verified["eval_summary_hash"],
        "target_release_version": verified["target_release_version"],
    }
    for field, expected in checks.items():
        if request.get(field) != expected:
            raise ValueError(f"approval request binding mismatch: {field}")


def _discard_linked_pending(candidate_id: str) -> None:
    from tools import write_approval as wa

    for record in wa.list_pending(wa.SKILLS):
        if record.get("candidate_id") == candidate_id:
            wa.discard_pending(wa.SKILLS, str(record.get("id") or ""))


def resolve_approval_request(
    *,
    action_id: str,
    decision: str,
    operator_open_id: str,
    chat_id: str,
    state_root: Path | None = None,
) -> dict[str, Any]:
    """Approve or reject one request after exact operator/chat verification."""
    if decision not in {"approve", "reject"}:
        raise ValueError("unsupported Skill approval decision")
    operator = str(operator_open_id or "").strip()
    chat = str(chat_id or "").strip()
    with _REQUEST_LOCK:
        request = load_approval_request(action_id, state_root=state_root)
        if request.get("schema_version") != "skill-approval-request/v1":
            raise ValueError("Skill approval request schema is unsupported")
        if request.get("channel") != "feishu_verified":
            raise ValueError("Skill approval request channel is not verified")
        if request.get("bound_user_id") != operator:
            raise PermissionError("Skill approval operator does not match the requester")
        if request.get("chat_id") != chat:
            raise PermissionError("Skill approval callback chat does not match the request")
        if request.get("state") in {"approved", "rejected"}:
            return request
        if request.get("state") != "pending":
            raise ValueError("Skill approval request is not pending")

        candidate_id = str(request.get("candidate_id") or "")
        verified = _verified_candidate(candidate_id, state_root)
        _request_matches_candidate(request, verified)
        now = _now()

        if decision == "reject":
            metadata = verified["metadata"]
            metadata["lifecycle_state"] = "rejected"
            metadata["updated_at"] = now
            _write_json(verified["root"] / "candidate.json", metadata)
            _discard_linked_pending(candidate_id)
            request["state"] = "rejected"
        else:
            approval = {
                "schema_version": "user-approval/v1",
                "approval_id": request["approval_id"],
                "state": "approved",
                "bound_user_id": request["bound_user_id"],
                "candidate_id": candidate_id,
                "candidate_hash": request["candidate_hash"],
                "baseline_manifest_hash": request["baseline_manifest_hash"],
                "eval_suite_hash": request["eval_suite_hash"],
                "eval_summary_hash": request["eval_summary_hash"],
                "target_release_version": request["target_release_version"],
                "action_id": request["action_id"],
                "channel": "feishu_verified",
                "gateway_assertion_id": request["gateway_assertion_id"],
                "approved_at": now,
            }
            approval_path = verified["root"] / "approval.json"
            _write_json(approval_path, approval)
            metadata = verified["metadata"]
            metadata["approval_ref"] = str(approval_path)
            metadata["approval_hash"] = content_hash(approval_path)
            metadata["updated_at"] = now
            _write_json(verified["root"] / "candidate.json", metadata)
            request["state"] = "approved"
            request["approval_ref"] = str(approval_path)
            request["approval_hash"] = metadata["approval_hash"]

        request["resolved_by"] = operator
        request["resolved_at"] = now
        request["updated_at"] = now
        _write_json(_request_path(action_id, state_root), request)
        return request
