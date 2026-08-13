from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True, slots=True)
class Approval:
    candidate_hash: str
    baseline_hash: str
    eval_summary_hash: str
    target_version: str


@dataclass(frozen=True, slots=True)
class PromotionRequest:
    repo: Path
    skill_name: str
    skill_relative_path: Path
    candidate_dir: Path
    baseline_dir: Path
    eval_summary_path: Path
    approval: Approval


class SmokeEvaluator(Protocol):
    def run(self, skill_dir: Path) -> bool: ...


@dataclass(frozen=True, slots=True)
class PromotionResult:
    commit: str
    tag: str


@dataclass(frozen=True, slots=True)
class RollbackResult:
    commit: str
    restored_tag: str


@dataclass(frozen=True, slots=True)
class ApprovalHashMismatch(Exception):
    field: str

    def __str__(self) -> str:
        return f"approval hash mismatch: {self.field}"


@dataclass(frozen=True, slots=True)
class SmokeEvaluationFailed(Exception):
    skill_name: str

    def __str__(self) -> str:
        return f"smoke evaluation failed for {self.skill_name}"


@dataclass(frozen=True, slots=True)
class EvaluationNotEligible(Exception):
    verdict: str

    def __str__(self) -> str:
        return f"evaluation verdict is {self.verdict}, expected eligible"


@dataclass(frozen=True, slots=True)
class PreviousTagNotFound(Exception):
    current_tag: str

    def __str__(self) -> str:
        return f"no previous skill tag before {self.current_tag}"


def content_hash(path: Path) -> str:
    digest = hashlib.sha256()
    if path.is_file():
        digest.update(path.read_bytes())
    else:
        for item in sorted(path.rglob("*")):
            digest.update(str(item.relative_to(path)).encode())
            if item.is_file():
                digest.update(item.read_bytes())
    return f"sha256:{digest.hexdigest()}"


def promote(request: PromotionRequest, smoke: SmokeEvaluator) -> PromotionResult:
    _verify_approval(request)
    verdict = json.loads(request.eval_summary_path.read_text(encoding="utf-8")).get(
        "verdict"
    )
    if verdict != "eligible":
        raise EvaluationNotEligible(str(verdict))
    if not smoke.run(request.candidate_dir):
        raise SmokeEvaluationFailed(request.skill_name)
    target = request.repo / request.skill_relative_path
    tag = f"skill/{request.skill_name}/{request.approval.target_version}"
    if _tag_exists(request.repo, tag):
        commit = _git(request.repo, "rev-list", "-n", "1", tag)
    else:
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(request.candidate_dir, target)
        _git(request.repo, "add", "--", str(request.skill_relative_path))
        if _git(request.repo, "status", "--porcelain", "--", str(request.skill_relative_path)):
            candidate_id = request.candidate_dir.name
            _git(
                request.repo,
                "commit",
                "-m",
                f"promote {request.skill_name} {candidate_id}",
                "--",
                str(request.skill_relative_path),
            )
        commit = _git(request.repo, "rev-parse", "HEAD")

    if not _tag_exists(request.repo, tag):
        _git(request.repo, "tag", tag, commit)
    return PromotionResult(commit, tag)


def rollback_to_previous_tag(
    *,
    repo: Path,
    skill_name: str,
    skill_relative_path: Path,
    current_tag: str,
    smoke: SmokeEvaluator | None = None,
) -> RollbackResult:
    tags = _git(
        repo,
        "tag",
        "--list",
        f"skill/{skill_name}/*",
        "--sort=-version:refname",
    ).splitlines()
    try:
        index = tags.index(current_tag)
        previous_tag = tags[index + 1]
    except (ValueError, IndexError) as error:
        raise PreviousTagNotFound(current_tag) from error
    current_commit = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", previous_tag, "--", str(skill_relative_path))
    if smoke is not None and not smoke.run(repo / skill_relative_path):
        _git(repo, "checkout", current_commit, "--", str(skill_relative_path))
        raise SmokeEvaluationFailed(skill_name)
    _git(repo, "commit", "-m", f"rollback {skill_name} to {previous_tag}", "--", str(skill_relative_path))
    return RollbackResult(_git(repo, "rev-parse", "HEAD"), previous_tag)


def _verify_approval(request: PromotionRequest) -> None:
    checks = (
        ("candidate", content_hash(request.candidate_dir), request.approval.candidate_hash),
        ("baseline", content_hash(request.baseline_dir), request.approval.baseline_hash),
        (
            "eval_summary",
            content_hash(request.eval_summary_path),
            request.approval.eval_summary_hash,
        ),
    )
    for field, actual, approved in checks:
        if actual != approved:
            raise ApprovalHashMismatch(field)


def _tag_exists(repo: Path, tag: str) -> bool:
    return bool(_git(repo, "tag", "--list", tag))


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
