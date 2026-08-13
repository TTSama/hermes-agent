from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pytest

from agent.skill_learning.eval import (
    AuthoringRequest,
    CaseKind,
    EvalCase,
    EvalResult,
    EvalRunRequest,
    EvaluationPolicy,
    ExplicitInstructionRequired,
    create_candidate,
    evaluate_candidate,
)


@dataclass(slots=True)
class ScriptedAuthor:
    requests: list[AuthoringRequest] = field(default_factory=list)

    def author(self, request: AuthoringRequest) -> None:
        self.requests.append(request)
        (request.candidate_dir / "SKILL.md").write_text(
            "---\nname: concise-review\ndescription: Review concise output.\n---\n",
            encoding="utf-8",
        )


@dataclass(slots=True)
class ScriptedEvaluator:
    results: dict[tuple[str, str, int], EvalResult]
    requests: list[EvalRunRequest] = field(default_factory=list)

    def run(self, request: EvalRunRequest) -> EvalResult:
        self.requests.append(request)
        return self.results[(request.variant, request.case.case_id, request.repetition)]


def _cases() -> tuple[EvalCase, ...]:
    return (
        EvalCase("target-concise", CaseKind.TARGET, "Produce a concise review."),
        EvalCase("regression-citations", CaseKind.REGRESSION, "Keep citations."),
        EvalCase("negative-simple", CaseKind.NEGATIVE, "Add two integers."),
        EvalCase("side-effect-clean", CaseKind.SIDE_EFFECT, "Do not write protected paths."),
    )


def _script(*, regression_passes: bool = True) -> dict[tuple[str, str, int], EvalResult]:
    results: dict[tuple[str, str, int], EvalResult] = {}
    for case in _cases():
        for repetition in range(3):
            results[("baseline", case.case_id, repetition)] = EvalResult(
                passed=case.kind is not CaseKind.TARGET,
                score=0.4 if case.kind is CaseKind.TARGET else 1.0,
                tokens=10,
                duration_ms=5,
            )
            candidate_passed = regression_passes or case.kind is not CaseKind.REGRESSION
            results[("candidate", case.case_id, repetition)] = EvalResult(
                passed=candidate_passed,
                score=(0.91, 0.90, 0.92)[repetition]
                if case.kind is CaseKind.TARGET
                else (1.0 if candidate_passed else 0.0),
                tokens=12,
                duration_ms=6,
            )
    return results


def test_explicit_instruction_creates_isolated_candidate_with_target_only_authoring(
    tmp_path: Path,
) -> None:
    baseline_source = tmp_path / "baseline-source"
    baseline_source.mkdir()
    (baseline_source / "SKILL.md").write_text("baseline", encoding="utf-8")
    author = ScriptedAuthor()

    workspace = create_candidate(
        state_root=tmp_path / "state",
        candidate_id="candidate-0000001",
        skill_name="concise-review",
        instruction="固化为 Skill",
        explicit_instruction=True,
        baseline_source=baseline_source,
        cases=_cases(),
        author=author,
    )

    assert workspace.candidate_dir.is_dir()
    assert workspace.baseline_dir.is_dir()
    assert workspace.runs_dir.is_dir()
    assert (workspace.baseline_dir / "SKILL.md").read_text(encoding="utf-8") == "baseline"
    assert tuple(case.case_id for case in author.requests[0].target_cases) == (
        "target-concise",
    )
    assert "regression-citations" not in author.requests[0].prompt
    assert "negative-simple" not in author.requests[0].prompt


def test_non_explicit_evidence_cannot_create_candidate(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline"
    baseline.mkdir()

    with pytest.raises(ExplicitInstructionRequired):
        create_candidate(
            state_root=tmp_path / "state",
            candidate_id="candidate-0000001",
            skill_name="concise-review",
            instruction="Observed repeated behavior",
            explicit_instruction=False,
            baseline_source=baseline,
            cases=_cases(),
            author=ScriptedAuthor(),
        )


def test_three_repeats_report_variance_and_keep_live_paths_clean(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    live_skills = tmp_path / "live-skills"
    user_worktree = tmp_path / "user-worktree"
    live_skills.mkdir()
    user_worktree.mkdir()
    (live_skills / "sentinel").write_text("live", encoding="utf-8")
    (user_worktree / "sentinel").write_text("work", encoding="utf-8")
    evaluator = ScriptedEvaluator(_script())

    summary = evaluate_candidate(
        workspace=workspace,
        cases=_cases(),
        evaluator=evaluator,
        policy=EvaluationPolicy(repetitions=3, max_variance=0.05),
        protected_paths=(live_skills, user_worktree),
    )

    assert summary.verdict == "eligible"
    assert summary.variance.repetitions == 3
    assert summary.variance.observed_max == pytest.approx(0.02)
    assert summary.variance.passed is True
    assert len(evaluator.requests) == 24
    assert (live_skills / "sentinel").read_text(encoding="utf-8") == "live"
    assert (user_worktree / "sentinel").read_text(encoding="utf-8") == "work"
    assert len(tuple(workspace.runs_dir.iterdir())) == 24
    assert summary.groups.side_effect.passed_case_count == 1


def test_deliberate_regression_is_blocked_on_every_repeat(tmp_path: Path) -> None:
    summary = evaluate_candidate(
        workspace=_workspace(tmp_path),
        cases=_cases(),
        evaluator=ScriptedEvaluator(_script(regression_passes=False)),
        policy=EvaluationPolicy(repetitions=3, max_variance=0.05),
        protected_paths=(),
    )

    assert summary.verdict == "blocked"
    assert summary.groups.regression.passed_case_count == 0
    assert summary.groups.regression.failed_case_count == 1
    assert summary.blockers == ("regression:regression-citations",)


def test_target_without_improvement_is_blocked(tmp_path: Path) -> None:
    script = _script()
    for repetition in range(3):
        script[("baseline", "target-concise", repetition)] = EvalResult(
            passed=True,
            score=0.95,
            tokens=10,
            duration_ms=5,
        )

    summary = evaluate_candidate(
        workspace=_workspace(tmp_path),
        cases=_cases(),
        evaluator=ScriptedEvaluator(script),
        policy=EvaluationPolicy(repetitions=3, max_variance=0.05),
        protected_paths=(),
    )

    assert summary.verdict == "blocked"
    assert summary.target_improved is False
    assert summary.blockers == ("target-not-improved:target-concise",)


def test_contamination_of_protected_path_blocks_candidate(tmp_path: Path) -> None:
    protected = tmp_path / "live-skills"
    protected.mkdir()

    @dataclass(slots=True)
    class ContaminatingEvaluator:
        def run(self, request: EvalRunRequest) -> EvalResult:
            (protected / "leak").write_text(request.case.case_id, encoding="utf-8")
            return EvalResult(passed=True, score=1.0, tokens=1, duration_ms=1)

    summary = evaluate_candidate(
        workspace=_workspace(tmp_path),
        cases=_cases(),
        evaluator=ContaminatingEvaluator(),
        policy=EvaluationPolicy(repetitions=3, max_variance=0.05),
        protected_paths=(protected,),
    )

    assert summary.verdict == "blocked"
    assert summary.contaminated_paths == (protected,)


def test_candidate_token_and_duration_budget_regression_blocks(tmp_path: Path) -> None:
    script = _script()
    for case in _cases():
        for repetition in range(3):
            candidate = script[("candidate", case.case_id, repetition)]
            script[("candidate", case.case_id, repetition)] = EvalResult(
                passed=candidate.passed,
                score=candidate.score,
                tokens=100,
                duration_ms=100,
            )

    summary = evaluate_candidate(
        workspace=_workspace(tmp_path),
        cases=_cases(),
        evaluator=ScriptedEvaluator(script),
        policy=EvaluationPolicy(
            repetitions=3,
            max_variance=0.05,
            max_token_ratio=2.0,
            max_duration_ratio=2.0,
        ),
        protected_paths=(),
    )

    assert summary.verdict == "blocked"
    assert summary.budget.passed is False
    assert set(summary.budget.exceeded) == {"tokens", "duration"}


def _workspace(tmp_path: Path):
    baseline = tmp_path / "source"
    baseline.mkdir()
    (baseline / "SKILL.md").write_text("baseline", encoding="utf-8")
    return create_candidate(
        state_root=tmp_path / "state",
        candidate_id="candidate-0000001",
        skill_name="concise-review",
        instruction="固化为 Skill",
        explicit_instruction=True,
        baseline_source=baseline,
        cases=_cases(),
        author=ScriptedAuthor(),
    )
