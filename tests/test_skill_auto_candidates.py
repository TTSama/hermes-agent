from __future__ import annotations

import json
from pathlib import Path


_SKILL = (
    "---\n"
    "name: auto-review\n"
    "description: Preserve concise review corrections.\n"
    "---\n\n"
    "# Auto review\n\nUse the user's corrected review format.\n"
)


def _enable_skill_approval() -> None:
    from hermes_cli import config

    current = config.load_config()
    current.setdefault("skills", {})["write_approval"] = True
    config.save_config(current)


def test_background_skill_write_becomes_isolated_candidate(
    tmp_path: Path,
    monkeypatch,
) -> None:
    hermes_home = tmp_path / "hermes-home"
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    _enable_skill_approval()

    from tools import write_approval as wa
    from tools.skill_manager_tool import skill_manage
    from tools.skill_provenance import (
        reset_current_write_origin,
        set_current_write_origin,
    )

    token = set_current_write_origin("background_review")
    try:
        result = json.loads(skill_manage("create", "auto-review", content=_SKILL))
    finally:
        reset_current_write_origin(token)

    assert result["success"] is True
    assert result["staged"] is True
    assert result["candidate_id"].startswith("auto-pending-")
    assert len(result["candidate_id"]) >= 16
    assert not (hermes_home / "skills" / "auto-review").exists()

    pending = wa.get_pending(wa.SKILLS, result["pending_id"])
    assert pending is not None
    assert pending["requires_candidate_promotion"] is True
    assert pending["candidate_id"] == result["candidate_id"]

    root = hermes_home / "state" / "skill-candidates" / result["candidate_id"]
    assert (root / "candidate" / "SKILL.md").read_text(encoding="utf-8") == _SKILL
    assert list((root / "baseline").iterdir()) == []
    metadata = json.loads((root / "candidate.json").read_text(encoding="utf-8"))
    assert metadata["lifecycle_state"] == "draft"
    assert metadata["source"]["kind"] == "background_review_pending"
    assert metadata["source"]["pending_id"] == result["pending_id"]
    suite = json.loads((root / "cases.json").read_text(encoding="utf-8"))
    assert {case["kind"] for case in suite["cases"]} == {
        "target",
        "regression",
        "negative",
        "side_effect",
    }


def test_candidate_backed_pending_cannot_use_legacy_approve(
    tmp_path: Path,
    monkeypatch,
) -> None:
    hermes_home = tmp_path / "hermes-home"
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    _enable_skill_approval()

    from hermes_cli.write_approval_commands import handle_pending_subcommand
    from tools import write_approval as wa
    from tools.skill_manager_tool import skill_manage
    from tools.skill_provenance import (
        reset_current_write_origin,
        set_current_write_origin,
    )

    token = set_current_write_origin("background_review")
    try:
        staged = json.loads(skill_manage("create", "auto-review", content=_SKILL))
    finally:
        reset_current_write_origin(token)

    listing = handle_pending_subcommand(wa.SKILLS, ["pending"])
    assert staged["candidate_id"] in listing
    assert "draft" in listing

    approval = handle_pending_subcommand(
        wa.SKILLS,
        ["approve", staged["pending_id"]],
    )
    assert "Approved 0" in approval
    assert "skill-learning eval" in approval
    assert wa.get_pending(wa.SKILLS, staged["pending_id"]) is not None
    assert not (hermes_home / "skills" / "auto-review").exists()


def test_background_patch_snapshots_live_skill_without_mutating_it(
    tmp_path: Path,
    monkeypatch,
) -> None:
    hermes_home = tmp_path / "hermes-home"
    live = hermes_home / "skills" / "auto-review"
    live.mkdir(parents=True)
    live.joinpath("SKILL.md").write_text(_SKILL, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    _enable_skill_approval()

    from tools.skill_manager_tool import skill_manage
    from tools.skill_provenance import (
        reset_current_write_origin,
        set_current_write_origin,
    )
    from tools.skill_usage import mark_agent_created

    mark_agent_created("auto-review")
    token = set_current_write_origin("background_review")
    try:
        staged = json.loads(
            skill_manage(
                "patch",
                "auto-review",
                old_string="Use the user's corrected review format.",
                new_string="Use the user's corrected concise review format.",
            )
        )
    finally:
        reset_current_write_origin(token)

    root = hermes_home / "state" / "skill-candidates" / staged["candidate_id"]
    assert live.joinpath("SKILL.md").read_text(encoding="utf-8") == _SKILL
    assert root.joinpath("baseline", "SKILL.md").read_text(encoding="utf-8") == _SKILL
    assert "corrected concise" in root.joinpath("candidate", "SKILL.md").read_text(
        encoding="utf-8"
    )


def test_foreground_pending_keeps_human_approve_behavior(
    tmp_path: Path,
    monkeypatch,
) -> None:
    hermes_home = tmp_path / "hermes-home"
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    _enable_skill_approval()

    from hermes_cli.write_approval_commands import handle_pending_subcommand
    from tools import write_approval as wa
    from tools.skill_manager_tool import skill_manage

    staged = json.loads(skill_manage("create", "auto-review", content=_SKILL))
    record = wa.get_pending(wa.SKILLS, staged["pending_id"])
    assert record is not None
    assert not record.get("requires_candidate_promotion")

    result = handle_pending_subcommand(wa.SKILLS, ["approve", staged["pending_id"]])
    assert "Approved 1" in result
    assert (hermes_home / "skills" / "auto-review" / "SKILL.md").is_file()


def test_failed_auto_candidate_stays_locked_from_live_apply(
    tmp_path: Path,
    monkeypatch,
) -> None:
    hermes_home = tmp_path / "hermes-home"
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    from hermes_cli.write_approval_commands import handle_pending_subcommand
    from tools import write_approval as wa

    record = wa.stage_write(
        wa.SKILLS,
        {"action": "delete", "name": "auto-review"},
        summary="delete skill 'auto-review'",
        origin="background_review",
        requires_candidate_promotion=True,
    )
    result = handle_pending_subcommand(wa.SKILLS, ["approve", record["id"]])

    assert "Approved 0" in result
    assert "automatic candidate" in result
    assert wa.get_pending(wa.SKILLS, record["id"]) is not None


def test_reject_marks_auto_candidate_rejected(
    tmp_path: Path,
    monkeypatch,
) -> None:
    hermes_home = tmp_path / "hermes-home"
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    _enable_skill_approval()

    from hermes_cli.write_approval_commands import handle_pending_subcommand
    from tools import write_approval as wa
    from tools.skill_manager_tool import skill_manage
    from tools.skill_provenance import (
        reset_current_write_origin,
        set_current_write_origin,
    )

    token = set_current_write_origin("background_review")
    try:
        staged = json.loads(skill_manage("create", "auto-review", content=_SKILL))
    finally:
        reset_current_write_origin(token)

    result = handle_pending_subcommand(
        wa.SKILLS,
        ["reject", staged["pending_id"]],
    )
    assert "Rejected" in result
    assert wa.get_pending(wa.SKILLS, staged["pending_id"]) is None
    metadata_path = (
        hermes_home
        / "state"
        / "skill-candidates"
        / staged["candidate_id"]
        / "candidate.json"
    )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["lifecycle_state"] == "rejected"
