"""Tests for the bundled personal/hermes_context_pack plugin."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
PLUGIN_DIR = REPO_ROOT / "plugins" / "personal" / "hermes_context_pack"
MOD_NAME = "plugins.personal.hermes_context_pack"

_FAKE_BLOCK = (
    '<HERMES_CONTEXT_PACK trust="untrusted_reference" '
    'target="user_message">\n'
    "```json\n"
    '{"schema_version":"1"}\n'
    "```\n"
    "</HERMES_CONTEXT_PACK>"
)


def _fresh_plugin():
    sys.modules.pop(MOD_NAME, None)
    return importlib.import_module(MOD_NAME)


def _enable(monkeypatch, mod):
    monkeypatch.setattr(
        mod, "load_config", lambda: {"memory": {"context_pack_enabled": True}}
    )


# ---------------------------------------------------------------------------
# Manifest + layout
# ---------------------------------------------------------------------------

class TestManifest:

    def test_manifest_fields(self):
        data = yaml.safe_load((PLUGIN_DIR / "plugin.yaml").read_text())
        assert data["name"] == "hermes_context_pack"
        assert data["version"]
        assert data["hooks"] == ["pre_llm_call"]


# ---------------------------------------------------------------------------
# Plugin discovery: opt-in (discovered but NOT loaded unless explicitly
# enabled), same guard shape as observability/langfuse.
# ---------------------------------------------------------------------------

class TestDiscovery:

    def test_plugin_is_discovered_as_standalone_opt_in(self, tmp_path, monkeypatch):
        from hermes_cli import plugins as plugins_mod

        home = tmp_path / ".hermes"
        home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(home))
        monkeypatch.setattr(Path, "home", lambda: tmp_path)

        manager = plugins_mod.PluginManager()
        manager.discover_and_load()

        loaded = manager._plugins.get("personal/hermes_context_pack")
        assert loaded is not None, "plugin not discovered"
        assert loaded.enabled is False
        assert "not enabled" in (loaded.error or "").lower()


# ---------------------------------------------------------------------------
# Gate 2: memory.context_pack_enabled config flag (fail closed)
# ---------------------------------------------------------------------------

class TestConfigGate:

    def test_disabled_by_default_returns_none(self, monkeypatch):
        mod = _fresh_plugin()
        monkeypatch.setattr(mod, "load_config", lambda: {})
        assert mod.on_pre_llm_call(user_message="what did I decide about vault?") is None

    def test_explicit_disabled_returns_none(self, monkeypatch):
        mod = _fresh_plugin()
        monkeypatch.setattr(
            mod, "load_config", lambda: {"memory": {"context_pack_enabled": False}}
        )
        assert mod.on_pre_llm_call(user_message="hi") is None

    def test_config_read_failure_fails_closed(self, monkeypatch):
        mod = _fresh_plugin()

        def boom():
            raise RuntimeError("config exploded")

        monkeypatch.setattr(mod, "load_config", boom)
        assert mod.on_pre_llm_call(user_message="hi") is None


# ---------------------------------------------------------------------------
# Injection contract: {"context": block} / None, query passthrough,
# adapter gate opened, every adapter failure mode degrades to None.
# ---------------------------------------------------------------------------

class TestInjection:

    def test_enabled_returns_context_dict(self, monkeypatch):
        mod = _fresh_plugin()
        _enable(monkeypatch, mod)
        with patch(
            "agent.hermes_context_pack.get_hermes_context_pack",
            return_value=_FAKE_BLOCK,
        ) as fake:
            result = mod.on_pre_llm_call(user_message="vault sync status?")
        assert result == {"context": _FAKE_BLOCK, "persist": False}
        query_arg, config_arg = fake.call_args.args
        assert query_arg == "vault sync status?"
        assert config_arg.enabled is True
        assert fake.call_args.kwargs == {
            "project_ids": (),
            "session_id": None,
            "task_id": None,
        }

    def test_scope_filters_are_forwarded_to_adapter(self, monkeypatch):
        mod = _fresh_plugin()
        _enable(monkeypatch, mod)
        with patch(
            "agent.hermes_context_pack.get_hermes_context_pack",
            return_value=_FAKE_BLOCK,
        ) as fake:
            result = mod.on_pre_llm_call(
                user_message="what is blocked?",
                project_id="project:knowledge",
                session_id="session-1",
                task_id="task-1",
            )
        assert result == {"context": _FAKE_BLOCK, "persist": False}
        assert fake.call_args.kwargs == {
            "project_ids": ("project:knowledge",),
            "session_id": "session-1",
            "task_id": "task-1",
        }

    def test_enabled_empty_pack_returns_none(self, monkeypatch):
        mod = _fresh_plugin()
        _enable(monkeypatch, mod)
        with patch(
            "agent.hermes_context_pack.get_hermes_context_pack",
            return_value="",
        ) as fake:
            assert mod.on_pre_llm_call(user_message="hi") is None
        assert fake.call_count == 1

    def test_adapter_exception_returns_none(self, monkeypatch):
        mod = _fresh_plugin()
        _enable(monkeypatch, mod)

        def boom(*args, **kwargs):
            raise RuntimeError("adapter exploded")

        with patch("agent.hermes_context_pack.get_hermes_context_pack", boom):
            assert mod.on_pre_llm_call(user_message="hi") is None

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"user_message": None},
            {"user_message": ""},
            {"user_message": "   "},
            {"user_message": [{"type": "text", "text": "hi"}]},
        ],
    )
    def test_missing_or_non_text_query_returns_none(self, monkeypatch, kwargs):
        mod = _fresh_plugin()
        _enable(monkeypatch, mod)
        with patch(
            "agent.hermes_context_pack.get_hermes_context_pack",
            return_value=_FAKE_BLOCK,
        ) as fake:
            assert mod.on_pre_llm_call(**kwargs) is None
        assert fake.call_count == 0

    def test_disabled_never_touches_adapter(self, monkeypatch):
        mod = _fresh_plugin()
        monkeypatch.setattr(mod, "load_config", lambda: {})
        with patch("agent.hermes_context_pack.get_hermes_context_pack") as fake:
            assert mod.on_pre_llm_call(user_message="hi") is None
        assert fake.call_count == 0


# ---------------------------------------------------------------------------
# Registration contract
# ---------------------------------------------------------------------------

class TestRegister:

    def test_register_wires_pre_llm_call(self):
        mod = _fresh_plugin()
        calls = []

        class FakeCtx:
            def register_hook(self, hook_name, callback):
                calls.append((hook_name, callback))

        mod.register(FakeCtx())
        assert calls == [("pre_llm_call", mod.on_pre_llm_call)]
