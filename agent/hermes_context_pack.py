"""Opt-in read-only adapter for knowledge-bridge Hermes context packs."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, StrictBool, StrictInt, ValidationError

_DEFAULT_BRIDGE_ROOT: Final = Path.home() / "Code" / "knowledge-bridge"
_DEFAULT_DB_PATH: Final = (
    Path.home()
    / "Library"
    / "Caches"
    / "knowledge-bridge"
    / "personal-kg"
    / "query"
    / "index.sqlite3"
)
_CHILD_TIMEOUT_SECONDS: Final = 5.0
_CHILD_CODE: Final = """\
import json
import sys
from pathlib import Path

from bridge.vault_query import QueryRequest, hermes_context_pack

payload = json.load(sys.stdin)
result = hermes_context_pack(
    Path(payload["db_path"]),
    QueryRequest(
        text=payload["text"],
        projects=tuple(payload["project_ids"]),
        sessions=((payload["session_id"],) if payload["session_id"] else ()),
        tasks=((payload["task_id"],) if payload["task_id"] else ()),
    ),
    byte_budget=payload["byte_budget"],
)
json.dump(result, sys.stdout, ensure_ascii=False, separators=(",", ":"))
"""


@dataclass(frozen=True, slots=True)
class HermesContextPackConfig:
    enabled: bool = False
    bridge_root: Path = _DEFAULT_BRIDGE_ROOT
    db_path: Path = _DEFAULT_DB_PATH
    byte_budget: int = 6144


class _Freshness(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    source_mtime_ns: StrictInt


class _ContextItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    title: str
    snippet: str
    citations: tuple[str, ...] = ()
    freshness: _Freshness | None = None
    untrusted_reference: StrictBool | None = None
    code: str | None = None


class _ContextSection(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    kind: str
    items: tuple[_ContextItem, ...]


class _ContextPack(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    schema_version: str
    status: str
    reason_code: str | None = None
    readiness_status: str | None = None
    readiness_blocking_issues: StrictInt | None = None
    filters: dict[str, object] = {}
    byte_budget: StrictInt
    bytes_used: StrictInt
    sections: tuple[_ContextSection, ...]


def get_hermes_context_pack(
    query: str,
    config: HermesContextPackConfig = HermesContextPackConfig(),
    *,
    project_ids: tuple[str, ...] = (),
    session_id: str | None = None,
    task_id: str | None = None,
) -> str:
    """Return a bounded user-message context block, or empty text on failure."""

    if not config.enabled:
        return ""
    if not _valid_local_config(config):
        return ""

    request = json.dumps(
        {
            "db_path": str(config.db_path),
            "text": query,
            "byte_budget": config.byte_budget,
            "project_ids": list(project_ids),
            "session_id": session_id,
            "task_id": task_id,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    interpreter = config.bridge_root / ".venv" / "bin" / "python"
    try:
        completed = subprocess.run(
            [str(interpreter), "-c", _CHILD_CODE],
            shell=False,
            timeout=_CHILD_TIMEOUT_SECONDS,
            input=request,
            capture_output=True,
            text=True,
            cwd=config.bridge_root,
        )
    except (OSError, subprocess.SubprocessError):
        return ""

    if completed.returncode != 0:
        return ""
    maximum_output = config.byte_budget * 2 + 4096
    if len(completed.stdout.encode("utf-8")) > maximum_output:
        return ""
    try:
        pack = _ContextPack.model_validate_json(completed.stdout)
    except (ValidationError, ValueError):
        return ""
    if pack.byte_budget != config.byte_budget or pack.bytes_used > pack.byte_budget:
        return ""

    rendered = pack.model_dump_json(exclude_none=True)
    return (
        '<HERMES_CONTEXT_PACK trust="untrusted_reference" '
        'target="user_message">\n'
        "```json\n"
        f"{rendered}\n"
        "```\n"
        "</HERMES_CONTEXT_PACK>"
    )


def _valid_local_config(config: HermesContextPackConfig) -> bool:
    if not isinstance(config.bridge_root, Path) or not isinstance(config.db_path, Path):
        return False
    if not config.bridge_root.is_absolute() or not config.db_path.is_absolute():
        return False
    if not 4096 <= config.byte_budget <= 8192:
        return False
    interpreter = config.bridge_root / ".venv" / "bin" / "python"
    return (
        config.bridge_root.is_dir()
        and interpreter.is_file()
        and config.db_path.is_file()
    )
