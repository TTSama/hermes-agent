from __future__ import annotations

import json
import subprocess
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from agent import hermes_context_pack as context_pack_module
from agent.hermes_context_pack import (
    HermesContextPackConfig,
    get_hermes_context_pack,
)


def _enabled_config(tmp_path: Path) -> HermesContextPackConfig:
    bridge_root = tmp_path / "knowledge-bridge"
    interpreter = bridge_root / ".venv" / "bin" / "python"
    interpreter.parent.mkdir(parents=True)
    interpreter.touch()
    db_path = tmp_path / "index.sqlite3"
    db_path.touch()
    return HermesContextPackConfig(
        enabled=True,
        bridge_root=bridge_root,
        db_path=db_path,
        byte_budget=4096,
    )


def _result_json() -> str:
    return json.dumps(
        {
            "schema_version": "1.0.0",
            "status": "degraded",
            "byte_budget": 4096,
            "bytes_used": 321,
            "reason_code": "DEGRADED_READINESS",
            "readiness_status": "partial",
            "readiness_blocking_issues": 2,
            "filters": {
                "projects": ["project:knowledge"],
                "sessions": ["session-1"],
                "tasks": ["task-1"],
            },
            "ignored": "must not be rendered",
            "sections": [
                {
                    "kind": "decisions",
                    "items": [
                        {
                            "title": "Use a narrow adapter",
                            "snippet": "Keep host wiring unchanged.",
                            "citations": ["vault:03-Research/context.md"],
                            "freshness": {"source_mtime_ns": 123},
                            "untrusted_reference": False,
                            "ignored": "must not be rendered",
                        }
                    ],
                }
            ],
        }
    )


def test_disabled_returns_empty_without_subprocess_or_path_probe() -> None:
    config = HermesContextPackConfig()

    with (
        patch("agent.hermes_context_pack.subprocess.run") as run,
        patch.object(Path, "is_file") as is_file,
        patch.object(Path, "is_dir") as is_dir,
    ):
        result = get_hermes_context_pack("current task", config)

    assert result == ""
    run.assert_not_called()
    is_file.assert_not_called()
    is_dir.assert_not_called()
    with pytest.raises(FrozenInstanceError):
        config.enabled = True


def test_enabled_uses_fixed_argv_and_json_stdin(tmp_path: Path) -> None:
    config = _enabled_config(tmp_path)
    completed = subprocess.CompletedProcess([], 0, stdout=_result_json(), stderr="")

    with patch(
        "agent.hermes_context_pack.subprocess.run", return_value=completed
    ) as run:
        get_hermes_context_pack("query; $(unsafe)", config)

    call = run.call_args
    assert call.args[0] == [
        str(config.bridge_root / ".venv" / "bin" / "python"),
        "-c",
        context_pack_module._CHILD_CODE,
    ]
    assert "query; $(unsafe)" not in call.args[0]
    assert "build_index" not in call.args[0][2]
    assert "hermes_context_pack" in call.args[0][2]
    assert call.kwargs["shell"] is False
    assert call.kwargs["capture_output"] is True
    assert call.kwargs["text"] is True
    assert call.kwargs["timeout"] > 0
    assert call.kwargs["cwd"] == config.bridge_root
    assert json.loads(call.kwargs["input"]) == {
        "db_path": str(config.db_path),
        "text": "query; $(unsafe)",
        "byte_budget": 4096,
        "project_ids": [],
        "session_id": None,
        "task_id": None,
    }
    assert "build" not in call.args[0]


def test_enabled_renders_labelled_safe_context_block(tmp_path: Path) -> None:
    completed = subprocess.CompletedProcess([], 0, stdout=_result_json(), stderr="")

    with patch("agent.hermes_context_pack.subprocess.run", return_value=completed):
        result = get_hermes_context_pack("current task", _enabled_config(tmp_path))

    assert result.startswith("<HERMES_CONTEXT_PACK")
    assert result.endswith("</HERMES_CONTEXT_PACK>")
    assert "```json" in result
    assert "Use a narrow adapter" in result
    assert "Keep host wiring unchanged." in result
    assert "vault:03-Research/context.md" in result
    assert "must not be rendered" not in result
    assert "DEGRADED_READINESS" in result
    assert '"sessions":["session-1"]' in result


def test_enabled_passes_exact_scope_filters_to_child(tmp_path: Path) -> None:
    completed = subprocess.CompletedProcess([], 0, stdout=_result_json(), stderr="")
    with patch("agent.hermes_context_pack.subprocess.run", return_value=completed) as run:
        get_hermes_context_pack(
            "current task",
            _enabled_config(tmp_path),
            project_ids=("project:knowledge",),
            session_id="session-1",
            task_id="task-1",
        )

    assert json.loads(run.call_args.kwargs["input"])["project_ids"] == [
        "project:knowledge"
    ]
    assert json.loads(run.call_args.kwargs["input"])["session_id"] == "session-1"
    assert json.loads(run.call_args.kwargs["input"])["task_id"] == "task-1"


@pytest.mark.parametrize(
    ("completed", "side_effect"),
    [
        (subprocess.CompletedProcess([], 2, stdout="{}", stderr="failed"), None),
        (subprocess.CompletedProcess([], 0, stdout="not-json", stderr=""), None),
        (subprocess.CompletedProcess([], 0, stdout='{"sections": "bad"}', stderr=""), None),
        (None, subprocess.TimeoutExpired(["python"], 5)),
        (None, OSError("unavailable")),
    ],
)
def test_child_failures_fail_closed(
    tmp_path: Path,
    completed: subprocess.CompletedProcess[str] | None,
    side_effect: BaseException | None,
) -> None:
    run = Mock(return_value=completed, side_effect=side_effect)

    with patch("agent.hermes_context_pack.subprocess.run", run):
        result = get_hermes_context_pack("current task", _enabled_config(tmp_path))

    assert result == ""


def test_nonlocal_path_configuration_fails_closed(tmp_path: Path) -> None:
    config = HermesContextPackConfig(
        enabled=True,
        bridge_root=Path("relative-bridge"),
        db_path=tmp_path / "index.sqlite3",
    )

    with patch("agent.hermes_context_pack.subprocess.run") as run:
        result = get_hermes_context_pack("current task", config)

    assert result == ""
    run.assert_not_called()
