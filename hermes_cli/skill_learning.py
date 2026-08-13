"""Concrete CLI adapters for the explicit Skill candidate workflow."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from agent.skill_learning.eval import (
    AuthoringRequest,
    CandidateWorkspace,
    CaseKind,
    EvalCase,
    EvalResult,
    EvalRunRequest,
    EvaluationPolicy,
    create_candidate,
    evaluate_candidate,
)
from agent.skill_learning.promotion import (
    Approval,
    PromotionRequest,
    content_hash,
    promote,
    rollback_to_previous_tag,
)
from hermes_constants import get_hermes_home


_SKILL_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
_CASE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_REQUIRED_APPROVAL_FIELDS = {
    "approval_id",
    "bound_user_id",
    "candidate_id",
    "candidate_hash",
    "baseline_manifest_hash",
    "eval_suite_hash",
    "eval_summary_hash",
    "target_release_version",
    "action_id",
    "gateway_assertion_id",
    "approved_at",
}


def _now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _state_root(args) -> Path:
    configured = getattr(args, "state_root", None)
    return Path(configured).expanduser() if configured else get_hermes_home() / "state"


def _candidate_root(state_root: Path, candidate_id: str) -> Path:
    if not _CASE_ID.fullmatch(candidate_id):
        raise ValueError("candidate id contains unsupported characters")
    return state_root / "skill-candidates" / candidate_id


def _relative_skill_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError("skill path must stay relative to the Skills repository")
    return path


def _validate_skill_dir(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_dir() or not (resolved / "SKILL.md").is_file():
        raise ValueError(f"{label} must be a Skill directory containing SKILL.md")
    return resolved


def _load_cases(path: Path) -> tuple[EvalCase, ...]:
    payload = _read_json(path)
    if payload.get("schema_version") != "skill-eval-suite/v1":
        raise ValueError("evaluation suite schema_version must be skill-eval-suite/v1")
    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list):
        raise ValueError("evaluation suite cases must be a list")
    cases: list[EvalCase] = []
    seen: set[str] = set()
    for raw in raw_cases:
        if not isinstance(raw, dict):
            raise ValueError("every evaluation case must be an object")
        case_id = str(raw.get("case_id") or "")
        instruction = str(raw.get("instruction") or "").strip()
        if not _CASE_ID.fullmatch(case_id) or case_id in seen:
            raise ValueError(f"invalid or duplicate case id: {case_id}")
        try:
            kind = CaseKind(str(raw.get("kind") or ""))
        except ValueError as error:
            raise ValueError(f"invalid case kind for {case_id}") from error
        if not instruction:
            raise ValueError(f"case {case_id} requires an instruction")
        seen.add(case_id)
        cases.append(EvalCase(case_id, kind, instruction))
    missing = {kind for kind in CaseKind} - {case.kind for case in cases}
    if missing:
        labels = ", ".join(sorted(kind.value for kind in missing))
        raise ValueError(f"evaluation suite is missing required groups: {labels}")
    return tuple(cases)


@dataclass(slots=True)
class CopyCandidateAuthor:
    source: Path

    def author(self, request: AuthoringRequest) -> None:
        shutil.copytree(self.source, request.candidate_dir, dirs_exist_ok=True)


@dataclass(slots=True)
class ProcessCandidateEvaluator:
    runner: Path
    runner_args: tuple[str, ...]
    timeout: int

    def run(self, request: EvalRunRequest) -> EvalResult:
        request_path = request.run_dir / "request.json"
        _write_json(
            request_path,
            {
                "schema_version": "skill-eval-run-request/v1",
                "variant": request.variant,
                "skill_dir": str(request.skill_dir),
                "case": {
                    "case_id": request.case.case_id,
                    "kind": request.case.kind.value,
                    "instruction": request.case.instruction,
                },
                "repetition": request.repetition,
                "run_dir": str(request.run_dir),
            },
        )
        completed = subprocess.run(
            [str(self.runner), *self.runner_args, str(request_path)],
            cwd=request.run_dir,
            check=False,
            capture_output=True,
            text=True,
            timeout=self.timeout,
        )
        if completed.returncode != 0:
            raise ValueError(
                f"evaluation runner failed with exit code {completed.returncode}"
            )
        try:
            payload = json.loads(completed.stdout)
            passed = payload["passed"]
            score = payload["score"]
            tokens = payload["tokens"]
            duration_ms = payload["duration_ms"]
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            raise ValueError("evaluation runner returned an invalid result") from error
        if not isinstance(passed, bool):
            raise ValueError("evaluation runner passed must be boolean")
        if not isinstance(score, (int, float)) or not 0 <= float(score) <= 1:
            raise ValueError("evaluation runner score must be between 0 and 1")
        if not isinstance(tokens, int) or tokens < 0:
            raise ValueError("evaluation runner tokens must be a non-negative integer")
        if not isinstance(duration_ms, int) or duration_ms < 0:
            raise ValueError(
                "evaluation runner duration_ms must be a non-negative integer"
            )
        return EvalResult(passed, float(score), tokens, duration_ms)


class SkillSmokeEvaluator:
    def run(self, skill_dir: Path) -> bool:
        skill_md = skill_dir / "SKILL.md"
        if not skill_md.is_file():
            return False
        try:
            from tools.skill_manager_tool import (
                _validate_content_size,
                _validate_frontmatter,
            )

            content = skill_md.read_text(encoding="utf-8")
            return (
                _validate_frontmatter(content) is None
                and _validate_content_size(content) is None
            )
        except (OSError, UnicodeError, ValueError):
            return False


def _workspace(state_root: Path, candidate_id: str) -> tuple[CandidateWorkspace, dict[str, Any]]:
    root = _candidate_root(state_root, candidate_id)
    metadata = _read_json(root / "candidate.json")
    workspace = CandidateWorkspace(
        candidate_id,
        str(metadata["skill_name"]),
        root,
        root / "candidate",
        root / "baseline",
        root / "runs",
    )
    return workspace, metadata


def _candidate_build(args) -> dict[str, Any]:
    if not args.explicit_user_instruction:
        raise ValueError("--explicit-user-instruction is required")
    if not _SKILL_NAME.fullmatch(args.skill):
        raise ValueError("skill name must be a lowercase hyphenated slug")
    baseline = _validate_skill_dir(Path(args.baseline), "baseline")
    candidate_source = _validate_skill_dir(Path(args.candidate_source), "candidate source")
    cases_source = Path(args.cases).expanduser().resolve()
    _load_cases(cases_source)
    candidate_id = args.candidate_id or f"candidate-{uuid4().hex}"
    if not 16 <= len(candidate_id) <= 64:
        raise ValueError("candidate id must be 16 to 64 characters")
    state_root = _state_root(args)
    root = _candidate_root(state_root, candidate_id)
    preview = {
        "schema_version": "skill-candidate/v1",
        "candidate_id": candidate_id,
        "skill_name": args.skill,
        "lifecycle_state": "draft",
        "state_path": str(root),
        "dry_run": bool(args.dry_run),
    }
    if args.dry_run:
        return preview

    cases = _load_cases(cases_source)
    workspace = create_candidate(
        state_root=state_root,
        candidate_id=candidate_id,
        skill_name=args.skill,
        instruction=args.instruction,
        explicit_instruction=True,
        baseline_source=baseline,
        cases=cases,
        author=CopyCandidateAuthor(candidate_source),
    )
    cases_path = workspace.root / "cases.json"
    shutil.copy2(cases_source, cases_path)
    created = _now()
    metadata = {
        "schema_version": "skill-candidate/v1",
        "candidate_id": candidate_id,
        "skill_name": args.skill,
        "lifecycle_state": "draft",
        "baseline": {
            "version": args.baseline_version,
            "manifest_hash": content_hash(workspace.baseline_dir),
            "snapshot_ref": str(baseline),
        },
        "candidate_hash": content_hash(workspace.candidate_dir),
        "eval_suite_hash": content_hash(cases_path),
        "hypothesis": args.instruction,
        "evidence_ids": list(dict.fromkeys(args.evidence)),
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
    _write_json(workspace.root / "candidate.json", metadata)
    return {**preview, "dry_run": False, "candidate_hash": metadata["candidate_hash"]}


def _group_dict(group) -> dict[str, Any]:
    return {
        "case_count": group.case_count,
        "repetitions": group.repetitions,
        "passed_case_count": group.passed_case_count,
        "failed_case_count": group.failed_case_count,
    }


def _eval(args) -> dict[str, Any]:
    state_root = _state_root(args)
    workspace, metadata = _workspace(state_root, args.candidate)
    cases_path = workspace.root / "cases.json"
    if content_hash(workspace.candidate_dir) != metadata["candidate_hash"]:
        raise ValueError("candidate content changed after build")
    if content_hash(workspace.baseline_dir) != metadata["baseline"]["manifest_hash"]:
        raise ValueError("baseline content changed after build")
    if content_hash(cases_path) != metadata["eval_suite_hash"]:
        raise ValueError("evaluation suite changed after build")
    if any(workspace.runs_dir.iterdir()):
        raise ValueError("candidate already has evaluation runs")

    runner = Path(args.runner).expanduser().resolve()
    if not runner.is_file():
        raise ValueError("evaluation runner does not exist")
    policy = EvaluationPolicy(
        repetitions=args.repetitions,
        max_variance=args.max_variance,
        max_token_ratio=args.max_token_ratio,
        max_duration_ratio=args.max_duration_ratio,
    )
    metadata["lifecycle_state"] = "evaluating"
    metadata["updated_at"] = _now()
    metadata["evaluation_policy"] = {
        **metadata["evaluation_policy"],
        "repetitions": policy.repetitions,
        "max_duration_ratio": policy.max_duration_ratio,
        "max_token_ratio": policy.max_token_ratio,
    }
    _write_json(workspace.root / "candidate.json", metadata)
    protected = [get_hermes_home() / "skills"]
    protected.extend(Path(item).expanduser().resolve() for item in args.protected_path)
    summary = evaluate_candidate(
        workspace=workspace,
        cases=_load_cases(cases_path),
        evaluator=ProcessCandidateEvaluator(
            runner,
            tuple(args.runner_arg),
            args.timeout,
        ),
        policy=policy,
        protected_paths=tuple(dict.fromkeys(protected)),
    )
    summary_payload = {
        "schema_version": "eval-summary/v2",
        "eval_summary_id": f"eval-{uuid4().hex}",
        "candidate_id": workspace.candidate_id,
        "candidate_hash": content_hash(workspace.candidate_dir),
        "baseline_manifest_hash": content_hash(workspace.baseline_dir),
        "verdict": summary.verdict,
        "groups": {
            "target": _group_dict(summary.groups.target),
            "regression": _group_dict(summary.groups.regression),
            "negative": _group_dict(summary.groups.negative),
            "side_effect": _group_dict(summary.groups.side_effect),
        },
        "variance": {
            "observed_max": summary.variance.observed_max,
            "allowed_max": summary.variance.allowed_max,
            "passed": summary.variance.passed,
        },
        "budget": {
            "token_ratio": summary.budget.token_ratio,
            "duration_ratio": summary.budget.duration_ratio,
            "allowed_token_ratio": summary.budget.allowed_token_ratio,
            "allowed_duration_ratio": summary.budget.allowed_duration_ratio,
            "exceeded": list(summary.budget.exceeded),
            "passed": summary.budget.passed,
        },
        "cost": {"tokens": summary.tokens, "duration_ms": summary.duration_ms},
        "completed_at": _now(),
    }
    summary_path = workspace.root / "eval-summary.json"
    _write_json(summary_path, summary_payload)
    metadata["lifecycle_state"] = (
        "ready_for_approval" if summary.verdict == "eligible" else "blocked"
    )
    metadata["eval_summary_ref"] = str(summary_path)
    metadata["eval_summary_hash"] = content_hash(summary_path)
    metadata["updated_at"] = _now()
    _write_json(workspace.root / "candidate.json", metadata)
    return {
        **summary_payload,
        "blockers": list(summary.blockers),
        "contaminated_paths": [str(path) for path in summary.contaminated_paths],
        "eval_summary_hash": metadata["eval_summary_hash"],
        "eval_suite_hash": metadata["eval_suite_hash"],
    }


def _validate_approval(
    payload: dict[str, Any],
    workspace: CandidateWorkspace,
    metadata: dict[str, Any],
    summary_path: Path,
) -> Approval:
    missing = sorted(field for field in _REQUIRED_APPROVAL_FIELDS if not payload.get(field))
    if missing:
        raise ValueError(f"approval is missing fields: {', '.join(missing)}")
    if payload.get("schema_version") != "user-approval/v1":
        raise ValueError("approval schema_version must be user-approval/v1")
    if payload.get("state") != "approved" or payload.get("channel") != "feishu_verified":
        raise ValueError("approval must be approved through feishu_verified")
    version = str(payload["target_release_version"])
    if not _VERSION.fullmatch(version):
        raise ValueError("approval target_release_version is not a safe tag component")
    summary_payload = _read_json(summary_path)
    try:
        approved_at = datetime.fromisoformat(str(payload["approved_at"]).replace("Z", "+00:00"))
        completed_at = datetime.fromisoformat(
            str(summary_payload["completed_at"]).replace("Z", "+00:00")
        )
    except (KeyError, ValueError) as error:
        raise ValueError("approval and evaluation require ISO-8601 timestamps") from error
    if approved_at.tzinfo is None or completed_at.tzinfo is None:
        raise ValueError("approval and evaluation timestamps require time zones")
    if approved_at < completed_at:
        raise ValueError("approval predates the completed evaluation")
    checks = {
        "candidate_id": workspace.candidate_id,
        "candidate_hash": content_hash(workspace.candidate_dir),
        "baseline_manifest_hash": content_hash(workspace.baseline_dir),
        "eval_suite_hash": metadata["eval_suite_hash"],
        "eval_summary_hash": content_hash(summary_path),
    }
    for field, expected in checks.items():
        if payload.get(field) != expected:
            raise ValueError(f"approval binding mismatch: {field}")
    return Approval(
        candidate_hash=checks["candidate_hash"],
        baseline_hash=checks["baseline_manifest_hash"],
        eval_summary_hash=checks["eval_summary_hash"],
        target_version=version,
    )


def _promote(args) -> dict[str, Any]:
    workspace, metadata = _workspace(_state_root(args), args.candidate)
    if metadata.get("lifecycle_state") != "ready_for_approval":
        raise ValueError("candidate is not ready for approval")
    summary_path = workspace.root / "eval-summary.json"
    approval_path = (
        Path(args.approval).expanduser().resolve()
        if getattr(args, "approval", None)
        else workspace.root / "approval.json"
    )
    if not approval_path.is_file():
        raise ValueError(
            "approval envelope does not exist; approve the candidate in Feishu "
            "or pass --approval"
        )
    approval_payload = _read_json(approval_path)
    approval = _validate_approval(approval_payload, workspace, metadata, summary_path)
    repo = Path(args.repo).expanduser().resolve()
    skill_path = _relative_skill_path(args.skill_path)
    target = repo / skill_path
    if not repo.is_dir() or not (repo / ".git").exists():
        raise ValueError("--repo must be a Git repository")
    if target.exists():
        current_hash = content_hash(target)
        allowed = {approval.baseline_hash, approval.candidate_hash}
        if current_hash not in allowed:
            raise ValueError("formal Skill changed since the approved baseline")
    result = promote(
        PromotionRequest(
            repo=repo,
            skill_name=workspace.skill_name,
            skill_relative_path=skill_path,
            candidate_dir=workspace.candidate_dir,
            baseline_dir=workspace.baseline_dir,
            eval_summary_path=summary_path,
            approval=approval,
        ),
        SkillSmokeEvaluator(),
    )
    metadata["lifecycle_state"] = "promoted"
    metadata["approval_ref"] = str(approval_path)
    metadata["approval_hash"] = content_hash(approval_path)
    metadata["release_version"] = approval.target_version
    metadata["updated_at"] = _now()
    _write_json(workspace.root / "candidate.json", metadata)
    _discard_linked_pending(workspace.candidate_id)
    return {
        "candidate_id": workspace.candidate_id,
        "skill_name": workspace.skill_name,
        "commit": result.commit,
        "tag": result.tag,
        "lifecycle_state": "promoted",
    }


def _discard_linked_pending(candidate_id: str) -> None:
    """Clear the background pending item after its candidate is promoted."""
    try:
        from tools import write_approval as wa

        for record in wa.list_pending(wa.SKILLS):
            if record.get("candidate_id") == candidate_id:
                wa.discard_pending(wa.SKILLS, str(record.get("id") or ""))
    except Exception:
        pass


def _rollback(args) -> dict[str, Any]:
    repo = Path(args.repo).expanduser().resolve()
    if not repo.is_dir() or not (repo / ".git").exists():
        raise ValueError("--repo must be a Git repository")
    skill_path = _relative_skill_path(args.skill_path)
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--", str(skill_path)],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if dirty:
        raise ValueError("formal Skill has uncommitted changes; rollback refused")
    result = rollback_to_previous_tag(
        repo=repo,
        skill_name=args.skill,
        skill_relative_path=skill_path,
        current_tag=args.version,
        smoke=SkillSmokeEvaluator(),
    )
    return {
        "skill_name": args.skill,
        "commit": result.commit,
        "restored_tag": result.restored_tag,
    }


def _emit(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        return
    for key, value in payload.items():
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False, sort_keys=True)
        print(f"{key}: {value}")


def skill_learning_command(args) -> int:
    """Dispatch ``hermes skill-learning`` without touching automatic learning."""
    action = getattr(args, "skill_learning_action", None)
    try:
        if action == "candidate" and getattr(args, "candidate_action", None) == "build":
            payload = _candidate_build(args)
        elif action == "eval":
            payload = _eval(args)
        elif action == "promote":
            payload = _promote(args)
        elif action == "rollback":
            payload = _rollback(args)
        else:
            raise ValueError("a skill-learning subcommand is required")
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        payload = {"error": str(error), "ok": False}
        if getattr(args, "json", False):
            print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        else:
            print(f"skill-learning: {error}", file=sys.stderr)
        return 2
    _emit(payload, bool(getattr(args, "json", False)))
    return 0
