from __future__ import annotations

import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.skill_learning.feishu_approval import (
    create_approval_request,
    load_approval_request,
    resolve_approval_request,
)
from agent.skill_learning.promotion import content_hash


def _ready_candidate(home: Path, candidate_id: str = "auto-fixture-0001") -> Path:
    root = home / "state" / "skill-candidates" / candidate_id
    baseline = root / "baseline"
    candidate = root / "candidate"
    baseline.mkdir(parents=True)
    candidate.mkdir()
    (root / "runs").mkdir()
    baseline.joinpath("SKILL.md").write_text(
        "---\nname: approval-fixture\ndescription: Review a Skill approval.\n---\n\nOld.\n",
        encoding="utf-8",
    )
    candidate.joinpath("SKILL.md").write_text(
        "---\nname: approval-fixture\ndescription: Review a Skill approval.\n---\n\nNew.\n",
        encoding="utf-8",
    )
    cases = root / "cases.json"
    cases.write_text(
        json.dumps({"schema_version": "skill-eval-suite/v1", "cases": []}),
        encoding="utf-8",
    )
    summary = root / "eval-summary.json"
    summary.write_text(
        json.dumps(
            {
                "schema_version": "eval-summary/v2",
                "candidate_id": candidate_id,
                "candidate_hash": content_hash(candidate),
                "baseline_manifest_hash": content_hash(baseline),
                "verdict": "eligible",
                "completed_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            }
        ),
        encoding="utf-8",
    )
    root.joinpath("candidate.json").write_text(
        json.dumps(
            {
                "schema_version": "skill-candidate/v1",
                "candidate_id": candidate_id,
                "skill_name": "approval-fixture",
                "lifecycle_state": "ready_for_approval",
                "candidate_hash": content_hash(candidate),
                "baseline": {"manifest_hash": content_hash(baseline)},
                "eval_suite_hash": content_hash(cases),
                "eval_summary_hash": content_hash(summary),
            }
        ),
        encoding="utf-8",
    )
    return root


def test_feishu_approval_mints_bound_envelope_without_promoting(
    tmp_path: Path,
    monkeypatch,
) -> None:
    home = tmp_path / "hermes-home"
    root = _ready_candidate(home)
    monkeypatch.setenv("HERMES_HOME", str(home))

    from tools import write_approval as wa

    pending = wa.stage_write(
        wa.SKILLS,
        {"action": "edit", "name": "approval-fixture"},
        summary="automatic fixture",
        origin="background_review",
        requires_candidate_promotion=True,
    )
    wa.update_pending(wa.SKILLS, pending["id"], candidate_id="auto-fixture-0001")
    request = create_approval_request(
        candidate_id="auto-fixture-0001",
        bound_user_id="ou_owner",
        chat_id="oc_chat",
    )
    assert request["state"] == "pending"
    assert request["candidate_hash"] == content_hash(root / "candidate")
    assert request["target_release_version"].startswith("auto-")

    resolved = resolve_approval_request(
        action_id=request["action_id"],
        decision="approve",
        operator_open_id="ou_owner",
        chat_id="oc_chat",
    )

    assert resolved["state"] == "approved"
    approval = json.loads((root / "approval.json").read_text(encoding="utf-8"))
    assert approval["schema_version"] == "user-approval/v1"
    assert approval["channel"] == "feishu_verified"
    assert approval["bound_user_id"] == "ou_owner"
    assert 16 <= len(approval["candidate_id"]) <= 64
    assert approval["candidate_hash"] == request["candidate_hash"]
    assert approval["eval_summary_hash"] == request["eval_summary_hash"]
    assert all(
        approval[field].startswith("sha256:") and len(approval[field]) == 71
        for field in (
            "candidate_hash",
            "baseline_manifest_hash",
            "eval_suite_hash",
            "eval_summary_hash",
        )
    )
    metadata = json.loads((root / "candidate.json").read_text(encoding="utf-8"))
    assert metadata["lifecycle_state"] == "ready_for_approval"
    assert wa.get_pending(wa.SKILLS, pending["id"]) is not None
    assert not (home / "skills" / "approval-fixture").exists()


def test_feishu_approval_fails_closed_for_other_user_or_changed_candidate(
    tmp_path: Path,
    monkeypatch,
) -> None:
    home = tmp_path / "hermes-home"
    root = _ready_candidate(home)
    monkeypatch.setenv("HERMES_HOME", str(home))
    request = create_approval_request(
        candidate_id="auto-fixture-0001",
        bound_user_id="ou_owner",
        chat_id="oc_chat",
    )

    with pytest.raises(PermissionError, match="operator"):
        resolve_approval_request(
            action_id=request["action_id"],
            decision="approve",
            operator_open_id="ou_other",
            chat_id="oc_chat",
        )
    assert load_approval_request(request["action_id"])["state"] == "pending"

    (root / "candidate" / "SKILL.md").write_text("changed after review\n", encoding="utf-8")
    with pytest.raises(ValueError, match="binding mismatch"):
        resolve_approval_request(
            action_id=request["action_id"],
            decision="approve",
            operator_open_id="ou_owner",
            chat_id="oc_chat",
        )
    assert not (root / "approval.json").exists()


def test_feishu_reject_marks_candidate_and_clears_linked_pending(
    tmp_path: Path,
    monkeypatch,
) -> None:
    home = tmp_path / "hermes-home"
    root = _ready_candidate(home)
    monkeypatch.setenv("HERMES_HOME", str(home))

    from tools import write_approval as wa

    pending = wa.stage_write(
        wa.SKILLS,
        {"action": "edit", "name": "approval-fixture"},
        summary="automatic fixture",
        origin="background_review",
        requires_candidate_promotion=True,
    )
    wa.update_pending(wa.SKILLS, pending["id"], candidate_id="auto-fixture-0001")
    request = create_approval_request(
        candidate_id="auto-fixture-0001",
        bound_user_id="ou_owner",
        chat_id="oc_chat",
    )
    resolved = resolve_approval_request(
        action_id=request["action_id"],
        decision="reject",
        operator_open_id="ou_owner",
        chat_id="oc_chat",
    )

    assert resolved["state"] == "rejected"
    metadata = json.loads((root / "candidate.json").read_text(encoding="utf-8"))
    assert metadata["lifecycle_state"] == "rejected"
    assert wa.get_pending(wa.SKILLS, pending["id"]) is None
    assert not (root / "approval.json").exists()


def test_feishu_envelope_is_consumed_only_by_explicit_git_promotion(
    tmp_path: Path,
    monkeypatch,
) -> None:
    home = tmp_path / "hermes-home"
    root = _ready_candidate(home)
    monkeypatch.setenv("HERMES_HOME", str(home))

    from hermes_cli.skill_learning import _promote
    from tools import write_approval as wa

    pending = wa.stage_write(
        wa.SKILLS,
        {"action": "edit", "name": "approval-fixture"},
        summary="automatic fixture",
        origin="background_review",
        requires_candidate_promotion=True,
    )
    wa.update_pending(wa.SKILLS, pending["id"], candidate_id="auto-fixture-0001")
    request = create_approval_request(
        candidate_id="auto-fixture-0001",
        bound_user_id="ou_owner",
        chat_id="oc_chat",
    )
    resolve_approval_request(
        action_id=request["action_id"],
        decision="approve",
        operator_open_id="ou_owner",
        chat_id="oc_chat",
    )

    repo = tmp_path / "skills-repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Hermes Test"], cwd=repo, check=True)
    subprocess.run(
        ["git", "config", "user.email", "hermes@example.invalid"],
        cwd=repo,
        check=True,
    )
    shutil.copytree(root / "baseline", repo / "approval-fixture")
    subprocess.run(["git", "add", "approval-fixture"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "initial skill"], cwd=repo, check=True, capture_output=True)

    promoted = _promote(
        SimpleNamespace(
            state_root=str(home / "state"),
            candidate="auto-fixture-0001",
            approval=None,
            repo=str(repo),
            skill_path="approval-fixture",
        )
    )

    assert promoted["lifecycle_state"] == "promoted"
    assert promoted["tag"] == f"skill/approval-fixture/{request['target_release_version']}"
    assert (repo / "approval-fixture" / "SKILL.md").read_text(encoding="utf-8").endswith("New.\n")
    assert wa.get_pending(wa.SKILLS, pending["id"]) is None
