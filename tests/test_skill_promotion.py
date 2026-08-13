from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

from agent.skill_learning.promotion import (
    Approval,
    ApprovalHashMismatch,
    EvaluationNotEligible,
    PromotionRequest,
    SmokeEvaluationFailed,
    content_hash,
    promote,
    rollback_to_previous_tag,
)


@dataclass(slots=True)
class ScriptedSmokeEvaluator:
    result: bool = True
    calls: int = 0

    def run(self, skill_dir: Path) -> bool:
        self.calls += 1
        return self.result and (skill_dir / "SKILL.md").is_file()


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def skills_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "skills-repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Hermes Test")
    _git(repo, "config", "user.email", "hermes@example.invalid")
    skill_dir = repo / "concise-review"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text("version one", encoding="utf-8")
    _git(repo, "add", "concise-review")
    _git(repo, "commit", "-m", "initial skill")
    _git(repo, "tag", "skill/concise-review/1.0.0")
    return repo


def _promotion_request(tmp_path: Path, repo: Path, version: str = "1.1.0") -> PromotionRequest:
    candidate = tmp_path / f"candidate-{version}"
    candidate.mkdir()
    (candidate / "SKILL.md").write_text(f"version {version}", encoding="utf-8")
    summary = tmp_path / f"eval-{version}.json"
    summary.write_text('{"verdict":"eligible"}', encoding="utf-8")
    baseline = tmp_path / "baseline"
    if not baseline.exists():
        baseline.mkdir()
        (baseline / "SKILL.md").write_text("version one", encoding="utf-8")
    approval = Approval(
        candidate_hash=content_hash(candidate),
        baseline_hash=content_hash(baseline),
        eval_summary_hash=content_hash(summary),
        target_version=version,
    )
    return PromotionRequest(
        repo=repo,
        skill_name="concise-review",
        skill_relative_path=Path("concise-review"),
        candidate_dir=candidate,
        baseline_dir=baseline,
        eval_summary_path=summary,
        approval=approval,
    )


def test_approval_hash_mismatch_rejects_without_git_change(
    tmp_path: Path, skills_repo: Path
) -> None:
    request = _promotion_request(tmp_path, skills_repo)
    (request.candidate_dir / "SKILL.md").write_text("tampered", encoding="utf-8")
    before = _git(skills_repo, "rev-parse", "HEAD")

    with pytest.raises(ApprovalHashMismatch):
        promote(request, ScriptedSmokeEvaluator())

    assert _git(skills_repo, "rev-parse", "HEAD") == before
    assert "skill/concise-review/1.1.0" not in _git(skills_repo, "tag", "--list")


def test_blocked_eval_summary_rejects_without_git_change(
    tmp_path: Path, skills_repo: Path
) -> None:
    request = _promotion_request(tmp_path, skills_repo)
    request.eval_summary_path.write_text('{"verdict":"blocked"}', encoding="utf-8")
    blocked_approval = Approval(
        candidate_hash=request.approval.candidate_hash,
        baseline_hash=request.approval.baseline_hash,
        eval_summary_hash=content_hash(request.eval_summary_path),
        target_version=request.approval.target_version,
    )
    blocked_request = PromotionRequest(
        repo=request.repo,
        skill_name=request.skill_name,
        skill_relative_path=request.skill_relative_path,
        candidate_dir=request.candidate_dir,
        baseline_dir=request.baseline_dir,
        eval_summary_path=request.eval_summary_path,
        approval=blocked_approval,
    )

    with pytest.raises(EvaluationNotEligible):
        promote(blocked_request, ScriptedSmokeEvaluator())

    assert _git(skills_repo, "rev-list", "--count", "HEAD") == "1"


def test_qualified_candidate_commits_tags_and_passes_smoke(
    tmp_path: Path, skills_repo: Path
) -> None:
    smoke = ScriptedSmokeEvaluator()

    result = promote(_promotion_request(tmp_path, skills_repo), smoke)

    assert result.tag == "skill/concise-review/1.1.0"
    assert _git(skills_repo, "log", "-1", "--pretty=%s") == (
        "promote concise-review candidate-1.1.0"
    )
    assert _git(skills_repo, "tag", "--points-at", "HEAD") == result.tag
    assert (skills_repo / "concise-review" / "SKILL.md").read_text(
        encoding="utf-8"
    ) == "version 1.1.0"
    assert smoke.calls == 1


def test_promoted_skill_rolls_back_to_previous_tag(
    tmp_path: Path, skills_repo: Path
) -> None:
    promoted = promote(
        _promotion_request(tmp_path, skills_repo), ScriptedSmokeEvaluator()
    )

    result = rollback_to_previous_tag(
        repo=skills_repo,
        skill_name="concise-review",
        skill_relative_path=Path("concise-review"),
        current_tag=promoted.tag,
    )

    assert result.restored_tag == "skill/concise-review/1.0.0"
    assert (skills_repo / "concise-review" / "SKILL.md").read_text(
        encoding="utf-8"
    ) == "version one"
    assert _git(skills_repo, "log", "-1", "--pretty=%s") == (
        "rollback concise-review to skill/concise-review/1.0.0"
    )


def test_rollback_smoke_failure_restores_current_skill_without_commit(
    tmp_path: Path, skills_repo: Path
) -> None:
    promoted = promote(
        _promotion_request(tmp_path, skills_repo), ScriptedSmokeEvaluator()
    )
    before_head = _git(skills_repo, "rev-parse", "HEAD")
    before_skill = (skills_repo / "concise-review" / "SKILL.md").read_text(
        encoding="utf-8"
    )

    with pytest.raises(SmokeEvaluationFailed):
        rollback_to_previous_tag(
            repo=skills_repo,
            skill_name="concise-review",
            skill_relative_path=Path("concise-review"),
            current_tag=promoted.tag,
            smoke=ScriptedSmokeEvaluator(result=False),
        )

    assert _git(skills_repo, "rev-parse", "HEAD") == before_head
    assert (skills_repo / "concise-review" / "SKILL.md").read_text(
        encoding="utf-8"
    ) == before_skill
    assert _git(skills_repo, "status", "--porcelain") == ""


def test_failed_smoke_leaves_head_and_formal_skill_unchanged_then_can_retry(
    tmp_path: Path, skills_repo: Path
) -> None:
    request = _promotion_request(tmp_path, skills_repo)
    before_head = _git(skills_repo, "rev-parse", "HEAD")
    before_skill = (skills_repo / "concise-review" / "SKILL.md").read_text(
        encoding="utf-8"
    )
    with pytest.raises(SmokeEvaluationFailed):
        promote(request, ScriptedSmokeEvaluator(result=False))

    assert _git(skills_repo, "rev-parse", "HEAD") == before_head
    assert (skills_repo / "concise-review" / "SKILL.md").read_text(
        encoding="utf-8"
    ) == before_skill
    assert _git(skills_repo, "status", "--porcelain") == ""
    assert "skill/concise-review/1.1.0" not in _git(skills_repo, "tag", "--list")

    result = promote(request, ScriptedSmokeEvaluator(result=True))

    assert result.tag == "skill/concise-review/1.1.0"
    assert _git(skills_repo, "rev-list", "--count", "HEAD") == "2"
    assert not (skills_repo / ".promotion-journal").exists()
