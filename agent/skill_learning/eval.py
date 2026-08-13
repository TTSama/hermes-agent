from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from statistics import fmean
from typing import Literal, Protocol


class CaseKind(StrEnum):
    TARGET = "target"
    REGRESSION = "regression"
    NEGATIVE = "negative"


@dataclass(frozen=True, slots=True)
class EvalCase:
    case_id: str
    kind: CaseKind
    instruction: str


@dataclass(frozen=True, slots=True)
class AuthoringRequest:
    prompt: str
    target_cases: tuple[EvalCase, ...]
    candidate_dir: Path


class CandidateAuthor(Protocol):
    def author(self, request: AuthoringRequest) -> None: ...


@dataclass(frozen=True, slots=True)
class CandidateWorkspace:
    candidate_id: str
    skill_name: str
    root: Path
    candidate_dir: Path
    baseline_dir: Path
    runs_dir: Path


@dataclass(frozen=True, slots=True)
class EvalRunRequest:
    variant: Literal["baseline", "candidate"]
    skill_dir: Path
    case: EvalCase
    repetition: int
    run_dir: Path


@dataclass(frozen=True, slots=True)
class EvalResult:
    passed: bool
    score: float
    tokens: int
    duration_ms: int


class CandidateEvaluator(Protocol):
    def run(self, request: EvalRunRequest) -> EvalResult: ...


@dataclass(frozen=True, slots=True)
class EvaluationPolicy:
    repetitions: int = 3
    max_variance: float = 0.05

    def __post_init__(self) -> None:
        if self.repetitions < 3:
            raise InvalidEvaluationPolicy(self.repetitions)


@dataclass(frozen=True, slots=True)
class GroupSummary:
    case_count: int
    repetitions: int
    passed_case_count: int
    failed_case_count: int


@dataclass(frozen=True, slots=True)
class GroupSummaries:
    target: GroupSummary
    regression: GroupSummary
    negative: GroupSummary


@dataclass(frozen=True, slots=True)
class VarianceSummary:
    repetitions: int
    observed_max: float
    allowed_max: float
    passed: bool


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    verdict: Literal["eligible", "blocked"]
    groups: GroupSummaries
    variance: VarianceSummary
    blockers: tuple[str, ...]
    contaminated_paths: tuple[Path, ...]
    target_improved: bool
    tokens: int
    duration_ms: int


@dataclass(frozen=True, slots=True)
class ExplicitInstructionRequired(Exception):
    candidate_id: str

    def __str__(self) -> str:
        return f"candidate {self.candidate_id} requires explicit user instruction"


@dataclass(frozen=True, slots=True)
class InvalidEvaluationPolicy(Exception):
    repetitions: int

    def __str__(self) -> str:
        return f"evaluation requires at least three repetitions, got {self.repetitions}"


def create_candidate(
    *,
    state_root: Path,
    candidate_id: str,
    skill_name: str,
    instruction: str,
    explicit_instruction: bool,
    baseline_source: Path,
    cases: tuple[EvalCase, ...],
    author: CandidateAuthor,
) -> CandidateWorkspace:
    if not explicit_instruction:
        raise ExplicitInstructionRequired(candidate_id)

    root = state_root / "skill-candidates" / candidate_id
    candidate_dir = root / "candidate"
    baseline_dir = root / "baseline"
    runs_dir = root / "runs"
    candidate_dir.mkdir(parents=True)
    shutil.copytree(baseline_source, baseline_dir)
    runs_dir.mkdir()
    target_cases = tuple(case for case in cases if case.kind is CaseKind.TARGET)
    prompt = instruction + "\n" + "\n".join(case.instruction for case in target_cases)
    author.author(AuthoringRequest(prompt, target_cases, candidate_dir))
    return CandidateWorkspace(
        candidate_id,
        skill_name,
        root,
        candidate_dir,
        baseline_dir,
        runs_dir,
    )


def evaluate_candidate(
    *,
    workspace: CandidateWorkspace,
    cases: tuple[EvalCase, ...],
    evaluator: CandidateEvaluator,
    policy: EvaluationPolicy,
    protected_paths: tuple[Path, ...],
) -> EvaluationSummary:
    before = {path: _tree_hash(path) for path in protected_paths}
    results: dict[tuple[str, str], list[EvalResult]] = {}
    for variant, skill_dir in (
        ("baseline", workspace.baseline_dir),
        ("candidate", workspace.candidate_dir),
    ):
        for case in cases:
            case_results: list[EvalResult] = []
            for repetition in range(policy.repetitions):
                run_dir = workspace.runs_dir / f"{variant}-{case.case_id}-{repetition}"
                run_dir.mkdir()
                request = EvalRunRequest(variant, skill_dir, case, repetition, run_dir)
                result = evaluator.run(request)
                _write_run_result(run_dir, result)
                case_results.append(result)
            results[(variant, case.case_id)] = case_results

    contaminated = tuple(
        path for path, fingerprint in before.items() if _tree_hash(path) != fingerprint
    )
    groups = GroupSummaries(
        _group_summary(CaseKind.TARGET, cases, results, policy.repetitions),
        _group_summary(CaseKind.REGRESSION, cases, results, policy.repetitions),
        _group_summary(CaseKind.NEGATIVE, cases, results, policy.repetitions),
    )
    observed = max(
        (
            max(item.score for item in run_results)
            - min(item.score for item in run_results)
            for (variant, _), run_results in results.items()
            if variant == "candidate"
        ),
        default=0.0,
    )
    variance = VarianceSummary(
        policy.repetitions,
        observed,
        policy.max_variance,
        observed <= policy.max_variance,
    )
    failed_case_blockers = tuple(
        f"{case.kind.value}:{case.case_id}"
        for case in cases
        if not all(result.passed for result in results[("candidate", case.case_id)])
    )
    unimproved_targets = tuple(
        f"target-not-improved:{case.case_id}"
        for case in cases
        if case.kind is CaseKind.TARGET
        and fmean(result.score for result in results[("candidate", case.case_id)])
        <= fmean(result.score for result in results[("baseline", case.case_id)])
    )
    blockers = failed_case_blockers + unimproved_targets
    all_results = [item for run_results in results.values() for item in run_results]
    eligible = not blockers and not contaminated and variance.passed
    return EvaluationSummary(
        "eligible" if eligible else "blocked",
        groups,
        variance,
        blockers,
        contaminated,
        not unimproved_targets,
        sum(item.tokens for item in all_results),
        sum(item.duration_ms for item in all_results),
    )


def _group_summary(
    kind: CaseKind,
    cases: tuple[EvalCase, ...],
    results: dict[tuple[str, str], list[EvalResult]],
    repetitions: int,
) -> GroupSummary:
    matching = tuple(case for case in cases if case.kind is kind)
    passed = sum(
        all(result.passed for result in results[("candidate", case.case_id)])
        for case in matching
    )
    return GroupSummary(len(matching), repetitions, passed, len(matching) - passed)


def _tree_hash(path: Path) -> str:
    digest = hashlib.sha256()
    if not path.exists():
        digest.update(b"missing")
        return digest.hexdigest()
    for item in sorted(path.rglob("*")):
        digest.update(str(item.relative_to(path)).encode())
        if item.is_file():
            digest.update(item.read_bytes())
    return digest.hexdigest()


def _write_run_result(run_dir: Path, result: EvalResult) -> None:
    (run_dir / "result.json").write_text(
        json.dumps(
            {
                "passed": result.passed,
                "score": result.score,
                "tokens": result.tokens,
                "duration_ms": result.duration_ms,
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
