"""``hermes skill-learning`` subcommand parser."""

from __future__ import annotations

from typing import Callable


def _add_state_root(parser) -> None:
    parser.add_argument(
        "--state-root",
        help="Candidate state root (default: $HERMES_HOME/state)",
    )


def _add_json(parser) -> None:
    parser.add_argument("--json", action="store_true", help="Emit JSON output")


def build_skill_learning_parser(
    subparsers,
    *,
    cmd_skill_learning: Callable,
) -> None:
    parser = subparsers.add_parser(
        "skill-learning",
        help="Evaluate and promote isolated Skill candidates",
        description=(
            "Build or evaluate an isolated Skill candidate, compare it with its "
            "baseline, and promote only a hash-bound approved result. Gated "
            "background-review writes are also materialized as draft candidates."
        ),
    )
    actions = parser.add_subparsers(dest="skill_learning_action")

    candidate = actions.add_parser("candidate", help="Manage isolated candidates")
    candidate_actions = candidate.add_subparsers(dest="candidate_action")
    build = candidate_actions.add_parser(
        "build",
        help="Snapshot a baseline and an explicitly authored candidate",
    )
    build.add_argument("--skill", required=True, help="Skill frontmatter name")
    build.add_argument("--baseline", required=True, help="Baseline Skill directory")
    build.add_argument("--baseline-version", required=True, help="Baseline version label")
    build.add_argument(
        "--candidate-source",
        required=True,
        help="Locally authored candidate Skill directory",
    )
    build.add_argument("--cases", required=True, help="JSON evaluation suite")
    build.add_argument("--instruction", required=True, help="Explicit learning instruction")
    build.add_argument(
        "--evidence",
        action="append",
        required=True,
        help="Local evidence id; repeat for multiple evidence items",
    )
    build.add_argument(
        "--explicit-user-instruction",
        action="store_true",
        help="Confirm that the candidate was requested explicitly by the user",
    )
    build.add_argument("--candidate-id", help="Stable candidate id (default: generated)")
    build.add_argument("--dry-run", action="store_true", help="Validate without writing state")
    _add_state_root(build)
    _add_json(build)

    evaluate = actions.add_parser("eval", help="Run baseline and candidate cases")
    evaluate.add_argument("--candidate", required=True, help="Candidate id")
    evaluate.add_argument(
        "--runner",
        required=True,
        help="Executable implementing the Skill evaluation runner contract",
    )
    evaluate.add_argument(
        "--runner-arg",
        action="append",
        default=[],
        help="Argument passed to the runner before the generated request path",
    )
    evaluate.add_argument("--repetitions", type=int, default=3)
    evaluate.add_argument("--max-variance", type=float, default=0.05)
    evaluate.add_argument("--max-token-ratio", type=float, default=2.0)
    evaluate.add_argument("--max-duration-ratio", type=float, default=2.0)
    evaluate.add_argument(
        "--protected-path",
        action="append",
        default=[],
        help="Additional path that must remain unchanged; repeat as needed",
    )
    evaluate.add_argument("--timeout", type=int, default=300, help="Seconds per runner call")
    _add_state_root(evaluate)
    _add_json(evaluate)

    promote = actions.add_parser("promote", help="Promote an approved candidate")
    promote.add_argument("--candidate", required=True, help="Candidate id")
    promote.add_argument(
        "--approval",
        help=(
            "Feishu-verified user-approval/v1 JSON envelope "
            "(default: the candidate's approval.json)"
        ),
    )
    promote.add_argument("--repo", required=True, help="Git-backed formal Skills repository")
    promote.add_argument(
        "--skill-path",
        required=True,
        help="Skill directory relative to --repo",
    )
    _add_state_root(promote)
    _add_json(promote)

    rollback = actions.add_parser("rollback", help="Restore the preceding Skill tag")
    rollback.add_argument("--skill", required=True, help="Skill name")
    rollback.add_argument(
        "--version",
        required=True,
        help="Current skill/<name>/<version> tag",
    )
    rollback.add_argument("--repo", required=True, help="Git-backed formal Skills repository")
    rollback.add_argument(
        "--skill-path",
        required=True,
        help="Skill directory relative to --repo",
    )
    _add_json(rollback)

    parser.set_defaults(func=cmd_skill_learning)
