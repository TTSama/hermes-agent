"""Opt-in read-only personal context packs for the ``pre_llm_call`` hook.

Double opt-in by design:

1. Standalone plugins only load when explicitly enabled
   (``hermes plugins enable personal/hermes_context_pack``) -- until then
   this module is never even imported.
2. The hook handler additionally requires ``memory.context_pack_enabled:
   true`` in ``~/.hermes/config.yaml`` before doing any work.

When both gates are open, the handler returns
``{"context": <block>, "persist": false}`` per
the sanctioned ``pre_llm_call`` contract (see ``PluginManager.invoke_hook``
in ``hermes_cli/plugins.py``): the block is appended to the API copy of the
current turn's user message only. It is never persisted, never injected into
the cached system prompt, and the prompt-cache prefix stays intact.

The underlying adapter (``agent/hermes_context_pack.py``) is read-only and
fail-closed: it runs the knowledge-bridge retrieval in a bounded subprocess
and returns ``""`` on any error, timeout, or validation failure. This module
adds a second defensive layer and returns ``None`` (no injection) on every
failure path, so a broken bridge can never break a turn.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from hermes_cli.config import cfg_get, load_config

logger = logging.getLogger(__name__)


def _context_pack_enabled() -> bool:
    """Read ``memory.context_pack_enabled`` -- fail closed on any error."""
    try:
        return bool(
            cfg_get(load_config(), "memory", "context_pack_enabled", default=False)
        )
    except Exception:
        logger.warning(
            "hermes_context_pack: config read failed; treating as disabled",
            exc_info=True,
        )
        return False


def on_pre_llm_call(**kwargs: Any) -> Optional[dict]:
    """Return a read-only personal context pack for the current user message.

    Returning ``{"context": text}`` appends ``text`` to the current turn's
    user message (ephemeral, user-message only). Returning ``None`` injects
    nothing. All failure paths return ``None``.
    """
    if not _context_pack_enabled():
        return None

    query = kwargs.get("user_message")
    if not isinstance(query, str) or not query.strip():
        return None

    # Deferred import: keeps plugin registration cheap and avoids loading the
    # adapter (and pydantic) when the second gate is closed.
    try:
        from agent.hermes_context_pack import (
            HermesContextPackConfig,
            get_hermes_context_pack,
        )

        raw_projects = kwargs.get("project_ids")
        if isinstance(raw_projects, (list, tuple)):
            project_ids = tuple(str(value) for value in raw_projects if value)
        elif kwargs.get("project_id"):
            project_ids = (str(kwargs["project_id"]),)
        else:
            project_ids = ()
        session_id = kwargs.get("session_id")
        task_id = kwargs.get("task_id")
        block = get_hermes_context_pack(
            query,
            HermesContextPackConfig(enabled=True),
            project_ids=project_ids,
            session_id=str(session_id) if session_id else None,
            task_id=str(task_id) if task_id else None,
        )
    except Exception:
        logger.warning(
            "hermes_context_pack: adapter failed; skipping injection",
            exc_info=True,
        )
        return None

    if not block:
        return None
    return {"context": block, "persist": False}


def register(ctx) -> None:
    ctx.register_hook("pre_llm_call", on_pre_llm_call)
