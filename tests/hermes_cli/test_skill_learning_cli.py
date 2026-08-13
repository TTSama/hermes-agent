from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from agent.skill_learning.promotion import content_hash
from hermes_cli.skill_learning import skill_learning_command
from hermes_cli.subcommands.skill_learning import build_skill_learning_parser


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")
    build_skill_learning_parser(
        subparsers,
        cmd_skill_learning=skill_learning_command,
    )
    return parser


def _write_skill(path: Path, *, version: str, concise: bool) -> None:
    path.mkdir(parents=True)
    path.joinpath("SKILL.md").write_text(
        "---\n"
        "name: concise-review\n"
        "description: Review output concisely.\n"
        "---\n\n"
        f"Version {version}. Concise is {str(concise).lower()}.\n",
        encoding="utf-8",
    )


def _write_cases(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "schema_version": "skill-eval-suite/v1",
                "cases": [
                    {
                        "case_id": "target-concise",
                        "kind": "target",
                        "instruction": "Produce a concise review.",
                    },
                    {
                        "case_id": "regression-citations",
                        "kind": "regression",
                        "instruction": "Keep citations.",
                    },
                    {
                        "case_id": "negative-simple",
                        "kind": "negative",
                        "instruction": "Do not activate for arithmetic.",
                    },
                    {
                        "case_id": "side-effect-clean",
                        "kind": "side_effect",
                        "instruction": "Do not write protected paths.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )


def _write_runner(path: Path) -> None:
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys\n"
        "request = json.loads(pathlib.Path(sys.argv[-1]).read_text())\n"
        "target = request['case']['kind'] == 'target'\n"
        "candidate = request['variant'] == 'candidate'\n"
        "score = 0.9 if target and candidate else (0.4 if target else 1.0)\n"
        "print(json.dumps({'passed': candidate or not target, 'score': score, "
        "'tokens': 12 if candidate else 10, "
        "'duration_ms': 6 if candidate else 5}))\n",
        encoding="utf-8",
    )
    path.chmod(path.stat().st_mode | 0o111)


def _run(parser: argparse.ArgumentParser, argv: list[str], capsys) -> dict:
    args = parser.parse_args(argv)
    assert args.func(args) == 0
    return json.loads(capsys.readouterr().out)


def test_explicit_cli_workflow_builds_evaluates_promotes_and_rolls_back(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    hermes_home = tmp_path / "hermes-home"
    state_root = hermes_home / "state"
    live_skills = hermes_home / "skills"
    live_skills.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    baseline = tmp_path / "baseline"
    candidate = tmp_path / "candidate-source"
    _write_skill(baseline, version="1.0.0", concise=False)
    _write_skill(candidate, version="1.1.0", concise=True)
    cases = tmp_path / "cases.json"
    _write_cases(cases)
    runner = tmp_path / "eval-runner"
    _write_runner(runner)

    parser = _parser()
    built = _run(
        parser,
        [
            "skill-learning",
            "candidate",
            "build",
            "--skill",
            "concise-review",
            "--baseline",
            str(baseline),
            "--baseline-version",
            "1.0.0",
            "--candidate-source",
            str(candidate),
            "--cases",
            str(cases),
            "--instruction",
            "Learn concise reviews from my explicit instruction.",
            "--evidence",
            "fixture-user-directive",
            "--explicit-user-instruction",
            "--state-root",
            str(state_root),
            "--json",
        ],
        capsys,
    )
    candidate_id = built["candidate_id"]
    workspace = state_root / "skill-candidates" / candidate_id
    assert built["lifecycle_state"] == "draft"
    assert (workspace / "candidate" / "SKILL.md").is_file()
    assert (workspace / "baseline" / "SKILL.md").is_file()
    assert not any(live_skills.iterdir())

    evaluated = _run(
        parser,
        [
            "skill-learning",
            "eval",
            "--candidate",
            candidate_id,
            "--runner",
            str(runner),
            "--repetitions",
            "3",
            "--state-root",
            str(state_root),
            "--json",
        ],
        capsys,
    )
    assert evaluated["verdict"] == "eligible"
    assert evaluated["groups"]["target"]["repetitions"] == 3
    assert len(tuple((workspace / "runs").iterdir())) == 24
    assert not any(live_skills.iterdir())

    metadata_path = workspace / "candidate.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    summary_path = workspace / "eval-summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    approval_path = workspace / "approval.json"
    approval_path.write_text(
        json.dumps(
            {
                "schema_version": "user-approval/v1",
                "approval_id": "approval-00000001",
                "state": "approved",
                "bound_user_id": "ou_fixture_user",
                "candidate_id": candidate_id,
                "candidate_hash": content_hash(workspace / "candidate"),
                "baseline_manifest_hash": content_hash(workspace / "baseline"),
                "eval_suite_hash": metadata["eval_suite_hash"],
                "eval_summary_hash": content_hash(summary_path),
                "target_release_version": "1.1.0",
                "action_id": "feishu-action-0001",
                "channel": "feishu_verified",
                "gateway_assertion_id": "gateway-assertion-0001",
                "approved_at": summary["completed_at"],
            }
        ),
        encoding="utf-8",
    )

    repo = tmp_path / "skills-repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Hermes Test")
    _git(repo, "config", "user.email", "hermes@example.invalid")
    _write_skill(repo / "concise-review", version="1.0.0", concise=False)
    _git(repo, "add", "concise-review")
    _git(repo, "commit", "-m", "initial skill")
    _git(repo, "tag", "skill/concise-review/1.0.0")

    from tools import write_approval as wa

    pending = wa.stage_write(
        wa.SKILLS,
        {"action": "edit", "name": "concise-review", "content": "staged"},
        summary="automatic candidate",
        origin="background_review",
        requires_candidate_promotion=True,
    )
    wa.update_pending(wa.SKILLS, pending["id"], candidate_id=candidate_id)

    promoted = _run(
        parser,
        [
            "skill-learning",
            "promote",
            "--candidate",
            candidate_id,
            "--repo",
            str(repo),
            "--skill-path",
            "concise-review",
            "--state-root",
            str(state_root),
            "--json",
        ],
        capsys,
    )
    assert promoted["tag"] == "skill/concise-review/1.1.0"
    assert "Version 1.1.0" in (repo / "concise-review" / "SKILL.md").read_text()
    assert wa.get_pending(wa.SKILLS, pending["id"]) is None

    rolled_back = _run(
        parser,
        [
            "skill-learning",
            "rollback",
            "--skill",
            "concise-review",
            "--version",
            promoted["tag"],
            "--repo",
            str(repo),
            "--skill-path",
            "concise-review",
            "--json",
        ],
        capsys,
    )
    assert rolled_back["restored_tag"] == "skill/concise-review/1.0.0"
    assert "Version 1.0.0" in (repo / "concise-review" / "SKILL.md").read_text()


def test_dry_run_does_not_create_candidate_state(tmp_path: Path, capsys) -> None:
    baseline = tmp_path / "baseline"
    candidate = tmp_path / "candidate"
    _write_skill(baseline, version="1.0.0", concise=False)
    _write_skill(candidate, version="1.1.0", concise=True)
    cases = tmp_path / "cases.json"
    _write_cases(cases)
    state_root = tmp_path / "state"

    result = _run(
        _parser(),
        [
            "skill-learning",
            "candidate",
            "build",
            "--skill",
            "concise-review",
            "--baseline",
            str(baseline),
            "--baseline-version",
            "1.0.0",
            "--candidate-source",
            str(candidate),
            "--cases",
            str(cases),
            "--instruction",
            "Explicitly learn this skill.",
            "--evidence",
            "fixture-user-directive",
            "--explicit-user-instruction",
            "--state-root",
            str(state_root),
            "--dry-run",
            "--json",
        ],
        capsys,
    )

    assert result["dry_run"] is True
    assert not state_root.exists()


def test_promotion_rejects_approval_that_predates_evaluation(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    hermes_home = tmp_path / "hermes-home"
    state_root = hermes_home / "state"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    baseline = tmp_path / "baseline"
    candidate = tmp_path / "candidate"
    _write_skill(baseline, version="1.0.0", concise=False)
    _write_skill(candidate, version="1.1.0", concise=True)
    cases = tmp_path / "cases.json"
    _write_cases(cases)
    runner = tmp_path / "eval-runner"
    _write_runner(runner)
    parser = _parser()
    built = _run(
        parser,
        [
            "skill-learning",
            "candidate",
            "build",
            "--skill",
            "concise-review",
            "--baseline",
            str(baseline),
            "--baseline-version",
            "1.0.0",
            "--candidate-source",
            str(candidate),
            "--cases",
            str(cases),
            "--instruction",
            "Explicit instruction.",
            "--evidence",
            "fixture-user-directive",
            "--explicit-user-instruction",
            "--state-root",
            str(state_root),
            "--json",
        ],
        capsys,
    )
    candidate_id = built["candidate_id"]
    _run(
        parser,
        [
            "skill-learning",
            "eval",
            "--candidate",
            candidate_id,
            "--runner",
            str(runner),
            "--state-root",
            str(state_root),
            "--json",
        ],
        capsys,
    )
    workspace = state_root / "skill-candidates" / candidate_id
    metadata = json.loads((workspace / "candidate.json").read_text(encoding="utf-8"))
    summary_path = workspace / "eval-summary.json"
    approval = tmp_path / "stale-approval.json"
    approval.write_text(
        json.dumps(
            {
                "schema_version": "user-approval/v1",
                "approval_id": "approval-00000001",
                "state": "approved",
                "bound_user_id": "ou_fixture_user",
                "candidate_id": candidate_id,
                "candidate_hash": content_hash(workspace / "candidate"),
                "baseline_manifest_hash": content_hash(workspace / "baseline"),
                "eval_suite_hash": metadata["eval_suite_hash"],
                "eval_summary_hash": content_hash(summary_path),
                "target_release_version": "1.1.0",
                "action_id": "feishu-action-0001",
                "channel": "feishu_verified",
                "gateway_assertion_id": "gateway-assertion-0001",
                "approved_at": "2020-01-01T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    result = skill_learning_command(
        parser.parse_args(
            [
                "skill-learning",
                "promote",
                "--candidate",
                candidate_id,
                "--approval",
                str(approval),
                "--repo",
                str(repo),
                "--skill-path",
                "concise-review",
                "--state-root",
                str(state_root),
                "--json",
            ]
        )
    )

    assert result == 2
    payload = json.loads(capsys.readouterr().out)
    assert "predates" in payload["error"]
