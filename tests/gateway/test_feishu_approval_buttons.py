"""Tests for Feishu interactive card approval buttons."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Ensure the repo root is importable
# ---------------------------------------------------------------------------
_repo = str(Path(__file__).resolve().parents[2])
if _repo not in sys.path:
    sys.path.insert(0, _repo)


# ---------------------------------------------------------------------------
# Minimal Feishu mock so FeishuAdapter can be imported without lark-oapi
# ---------------------------------------------------------------------------
def _ensure_feishu_mocks():
    """Provide stubs for lark-oapi / aiohttp.web so the import succeeds."""
    if importlib.util.find_spec("lark_oapi") is None and "lark_oapi" not in sys.modules:
        mod = MagicMock()
        for name in (
            "lark_oapi", "lark_oapi.api.im.v1",
            "lark_oapi.event", "lark_oapi.event.callback_type",
        ):
            sys.modules.setdefault(name, mod)
    if importlib.util.find_spec("aiohttp") is None and "aiohttp" not in sys.modules:
        aio = MagicMock()
        sys.modules.setdefault("aiohttp", aio)
        sys.modules.setdefault("aiohttp.web", aio.web)


_ensure_feishu_mocks()

from gateway.config import PlatformConfig
import plugins.platforms.feishu.adapter as feishu_module
from plugins.platforms.feishu.adapter import FeishuAdapter


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_adapter() -> FeishuAdapter:
    """Create a FeishuAdapter with mocked internals."""
    config = PlatformConfig(enabled=True)
    adapter = FeishuAdapter(config)
    adapter._client = MagicMock()
    return adapter


def _make_card_action_data(
    action_value: dict,
    chat_id: str = "oc_12345",
    open_id: str = "ou_user1",
    token: str = "tok_abc",
) -> SimpleNamespace:
    """Create a mock Feishu card action callback data object."""
    return SimpleNamespace(
        event=SimpleNamespace(
            token=token,
            context=SimpleNamespace(open_chat_id=chat_id),
            operator=SimpleNamespace(open_id=open_id),
            action=SimpleNamespace(
                tag="button",
                value=action_value,
            ),
        ),
    )


def _close_submitted_coro(coro, _loop):
    """Close scheduled coroutines in sync-handler tests to avoid unawaited warnings."""
    coro.close()
    return SimpleNamespace(add_done_callback=lambda *_args, **_kwargs: None)


# ===========================================================================
# send_exec_approval — interactive card with buttons
# ===========================================================================

class TestFeishuExecApproval:
    """Test send_exec_approval sends an interactive card."""

    @pytest.mark.asyncio
    async def test_sends_interactive_card(self):
        adapter = _make_adapter()

        mock_response = SimpleNamespace(
            success=lambda: True,
            data=SimpleNamespace(message_id="msg_001"),
        )
        with patch.object(
            adapter, "_feishu_send_with_retry", new_callable=AsyncMock,
            return_value=mock_response,
        ) as mock_send:
            result = await adapter.send_exec_approval(
                chat_id="oc_12345",
                command="rm -rf /important",
                session_key="agent:main:feishu:group:oc_12345",
                description="dangerous deletion",
            )

        assert result.success is True
        assert result.message_id == "msg_001"

        mock_send.assert_called_once()
        kwargs = mock_send.call_args[1]
        assert kwargs["chat_id"] == "oc_12345"
        assert kwargs["msg_type"] == "interactive"

        # Verify card payload contains the command and buttons
        card = json.loads(kwargs["payload"])
        assert card["header"]["template"] == "orange"
        assert "rm -rf /important" in card["elements"][0]["content"]
        assert "dangerous deletion" in card["elements"][0]["content"]

        # Check buttons
        actions = card["elements"][1]["actions"]
        assert len(actions) == 4
        action_names = [a["value"]["hermes_action"] for a in actions]
        assert action_names == [
            "approve_once", "approve_session", "approve_always", "deny"
        ]

    @pytest.mark.asyncio
    async def test_stores_approval_state(self):
        adapter = _make_adapter()

        mock_response = SimpleNamespace(
            success=lambda: True,
            data=SimpleNamespace(message_id="msg_002"),
        )
        with patch.object(
            adapter, "_feishu_send_with_retry", new_callable=AsyncMock,
            return_value=mock_response,
        ):
            await adapter.send_exec_approval(
                chat_id="oc_12345",
                command="echo test",
                session_key="my-session-key",
            )

        assert len(adapter._approval_state) == 1
        approval_id = list(adapter._approval_state.keys())[0]
        state = adapter._approval_state[approval_id]
        assert state["session_key"] == "my-session-key"
        assert state["message_id"] == "msg_002"
        assert state["chat_id"] == "oc_12345"


# ===========================================================================
# send_update_prompt — interactive card with buttons
# ===========================================================================

class TestFeishuUpdatePrompt:
    """Test send_update_prompt sends an interactive card."""

    @pytest.mark.asyncio
    async def test_sends_interactive_card(self):
        adapter = _make_adapter()

        mock_response = SimpleNamespace(
            success=lambda: True,
            data=SimpleNamespace(message_id="msg_up_001"),
        )
        with patch.object(
            adapter, "_feishu_send_with_retry", new_callable=AsyncMock,
            return_value=mock_response,
        ) as mock_send:
            result = await adapter.send_update_prompt(
                chat_id="oc_12345",
                prompt="Restore stashed changes after update?",
                default="y",
                session_key="agent:main:feishu:group:oc_12345",
                metadata={"thread_id": "th_1"},
            )

        assert result.success is True
        assert result.message_id == "msg_up_001"

        kwargs = mock_send.call_args[1]
        assert kwargs["chat_id"] == "oc_12345"
        assert kwargs["msg_type"] == "interactive"
        assert kwargs["metadata"] == {"thread_id": "th_1"}

        card = json.loads(kwargs["payload"])
        assert card["header"]["template"] == "orange"
        assert "Restore stashed changes after update?" in card["elements"][0]["content"]
        assert "Default: `y`" in card["elements"][0]["content"]
        actions = card["elements"][1]["actions"]
        assert [a["value"]["hermes_update_prompt_action"] for a in actions] == ["y", "n"]


class TestFeishuSkillApproval:
    """Skill candidate approvals use Card 2.0 and an opaque callback id."""

    @pytest.mark.asyncio
    async def test_sends_hash_bound_skill_approval_card(self):
        adapter = _make_adapter()
        request = {
            "action_id": "skill-approval-abc",
            "skill_name": "concise-review",
            "candidate_id": "auto-1234",
            "candidate_hash": "a" * 64,
            "eval_summary_hash": "b" * 64,
            "target_release_version": "auto-20260814T120000Z-aaaaaaaa",
        }
        response = SimpleNamespace(
            success=lambda: True,
            data=SimpleNamespace(message_id="msg_skill_001"),
        )

        with patch.object(
            adapter,
            "_feishu_send_with_retry",
            new_callable=AsyncMock,
            return_value=response,
        ) as mock_send:
            result = await adapter.send_skill_approval_request("oc_12345", request)

        assert result.success is True
        card = json.loads(mock_send.call_args.kwargs["payload"])
        assert card["schema"] == "2.0"
        assert card["header"]["text_tag_list"][0]["text"]["content"] == "Pending"
        buttons = card["body"]["elements"][2]["columns"]
        values = [column["elements"][0]["behaviors"][0]["value"] for column in buttons]
        assert values == [
            {
                "hermes_skill_approval_action": "approve",
                "skill_approval_action_id": "skill-approval-abc",
            },
            {
                "hermes_skill_approval_action": "reject",
                "skill_approval_action_id": "skill-approval-abc",
            },
        ]
        assert all(set(value) == {"hermes_skill_approval_action", "skill_approval_action_id"} for value in values)


# ===========================================================================
# _resolve_approval — approval state pop + gateway resolution
# ===========================================================================

class TestResolveApproval:
    """Test _resolve_approval pops state and calls resolve_gateway_approval."""

    @pytest.mark.asyncio
    async def test_resolves_once(self):
        adapter = _make_adapter()
        adapter._approval_state[1] = {
            "session_key": "agent:main:feishu:group:oc_12345",
            "message_id": "msg_001",
            "chat_id": "oc_12345",
        }

        with patch("tools.approval.resolve_gateway_approval", return_value=1) as mock_resolve:
            await adapter._resolve_approval(1, "once", "Norbert", open_id="ou_user1", chat_id="oc_12345")

        mock_resolve.assert_called_once_with("agent:main:feishu:group:oc_12345", "once")
        assert 1 not in adapter._approval_state


    @pytest.mark.asyncio
    async def test_unauthorized_click_does_not_resolve(self):
        adapter = _make_adapter()
        adapter._admins = {"ou_admin"}
        adapter._approval_state[5] = {
            "session_key": "sess-5",
            "message_id": "msg_005",
            "chat_id": "oc_12345",
        }

        with patch("tools.approval.resolve_gateway_approval") as mock_resolve:
            await adapter._resolve_approval(5, "once", "Mallory", open_id="ou_intruder", chat_id="oc_12345")

        mock_resolve.assert_not_called()
        assert 5 in adapter._approval_state


# ===========================================================================
# _handle_card_action_event — non-approval card actions
# ===========================================================================

class TestNonApprovalCardAction:
    """Non-approval card actions should still route as synthetic commands."""

    @pytest.mark.asyncio
    async def test_routes_as_synthetic_command(self):
        adapter = _make_adapter()

        data = _make_card_action_data(
            action_value={"custom_action": "something_else"},
            token="tok_normal",
        )

        with (
            patch.object(
                adapter, "_resolve_sender_profile", new_callable=AsyncMock,
                return_value={"user_id": "ou_u", "user_name": "Dave", "user_id_alt": None},
            ),
            patch.object(adapter, "get_chat_info", new_callable=AsyncMock, return_value={"name": "Test Chat"}),
            patch.object(adapter, "_handle_message_with_guards", new_callable=AsyncMock) as mock_handle,
        ):
            await adapter._handle_card_action_event(data)

        mock_handle.assert_called_once()
        event = mock_handle.call_args[0][0]
        assert "/card button" in event.text


class TestPersonalWorkOSCardAction:
    """Personal Work OS callbacks bypass the agent and refresh the same card."""

    def test_schedules_deterministic_callback_instead_of_agent_route(
        self, _patch_callback_card_types
    ):
        adapter = _make_adapter()
        adapter._loop = MagicMock()
        adapter._loop.is_closed = MagicMock(return_value=False)
        data = _make_card_action_data(
            {
                "work_os_action": "done",
                "work_item_id": "wi_123",
            },
            token="tok_work_os",
        )

        with (
            patch.object(adapter, "_handle_work_os_card_action_event", new_callable=AsyncMock) as mock_work_os,
            patch.object(adapter, "_handle_card_action_event", new_callable=AsyncMock) as mock_generic,
            patch("asyncio.run_coroutine_threadsafe", side_effect=_close_submitted_coro),
        ):
            response = adapter._on_card_action_trigger(data)

        assert response is not None
        mock_work_os.assert_called_once_with(data)
        mock_generic.assert_not_called()

    @pytest.mark.asyncio
    async def test_orca_uses_event_message_id_and_leaves_original_card_to_worker(self):
        adapter = _make_adapter()
        adapter._allowed_group_users = {"ou_user1"}
        value = {"work_os_action": "orca", "work_item_id": "wi_1",
                 "orca_role": "BOFC排障", "_original_card_id": "untrusted"}
        data = _make_card_action_data(value, token="tok_orca")
        data.event.context.open_message_id = "om_original"
        with (
            patch.object(adapter, "_run_work_os_card_action", new_callable=AsyncMock,
                         return_value={"ok": True, "original_card_update": True}) as submit,
            patch.object(adapter, "_update_card_with_callback_token", new_callable=AsyncMock) as update,
        ):
            await adapter._handle_work_os_card_action_event(data)
        submit.assert_awaited_once_with({**value, "_original_card_id": "om_original"}, "oc_12345")
        update.assert_not_awaited()

    @pytest.mark.parametrize("action", ["orca_reply", "reply_confirm", "reply_cancel"])
    @pytest.mark.asyncio
    async def test_user_reply_actions_use_private_card_and_verified_operator(self, action, tmp_path, monkeypatch):
        adapter = _make_adapter()
        directory = tmp_path / "personal-work-os"
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps({
            "personal_bot_chat_id": "oc_12345", "personal_bot_owner_open_id": "ou_user1",
            "work_user_open_id": "ou_other_app_user",
        }))
        monkeypatch.setattr(feishu_module, "get_hermes_home", lambda: tmp_path)
        adapter._group_policy = adapter._default_group_policy = "open"
        value = {"work_os_action": action, "work_item_id": "wi_1", "draft_token": "version1",
                 "_original_card_id": "om_unsafe", "_operator_open_id": "ou_unsafe"}
        card = {"schema": "2.0", "body": {"elements": []}}
        with (patch.object(adapter, "_run_work_os_card_action", new_callable=AsyncMock,
                           return_value={"ok": True, "card": card}) as run,
              patch.object(adapter, "_update_card_with_callback_token", new_callable=AsyncMock) as update):
            rejected_inputs = [
                ("oc_other", "ou_user1", "om_real", "v"),
                ("oc_12345", "ou_intruder", "om_real", "v"),
                ("oc_12345", "ou_user1", "", "v"),
            ]
            if action != "orca_reply":
                rejected_inputs.append(("oc_12345", "ou_user1", "om_real", ""))
            for i, (room, sender, mid, draft) in enumerate(rejected_inputs):
                rejected = _make_card_action_data({**value, "draft_token": draft}, room, sender, f"bad_{i}")
                rejected.event.context.open_message_id = mid
                await adapter._handle_work_os_card_action_event(rejected)
            run.assert_not_awaited()
            event = _make_card_action_data(value, token="allowed")
            event.event.context.open_message_id = "om_real"
            await adapter._handle_work_os_card_action_event(event)
            run.assert_awaited_once_with({**value, "_original_card_id": "om_real",
                                         "_operator_open_id": "ou_user1"}, "oc_12345")
            update.assert_awaited_once_with("allowed", card)

    @pytest.mark.parametrize("action,extras", [
        ("orca_reply", {"--reply-target": "om_target", "--orca-role": "BOFC排障"}),
        ("reply_confirm", {"--draft-token": "version1"}),
        ("reply_cancel", {"--draft-token": "version1"}),
    ])
    def test_reply_handler_cli_receives_bound_ids(self, action, extras, tmp_path):
        adapter = _make_adapter()
        handler = tmp_path / "work_os.py"
        handler.touch()
        adapter.config.extra["work_os_handler"] = str(handler)
        value = {"work_os_action": action, "work_item_id": "wi_1", "draft_token": "version1",
                 "_original_card_id": "om_real", "_operator_open_id": "ou_user1",
                 "reply_target": "om_target", "orca_role": "BOFC排障", "text": "never use callback text"}
        with patch.object(feishu_module.subprocess, "run",
                          return_value=SimpleNamespace(returncode=0, stdout='{"ok":true}')) as run:
            adapter._run_work_os_card_action_sync(value, "oc_12345")
        args = run.call_args.args[0]
        options = dict(zip(args[3::2], args[4::2]))
        assert options == {"--action": action, "--chat-id": "oc_12345", "--item-id": "wi_1",
                           "--duration": "1d", "--operator-open-id": "ou_user1",
                           "--message-id": "om_real", **extras}

    @pytest.mark.asyncio
    async def test_applies_action_and_updates_original_card(self):
        adapter = _make_adapter()
        adapter._allowed_group_users = {"ou_user1"}
        data = _make_card_action_data(
            {
                "work_os_action": "ignore",
                "work_item_id": "wi_123",
            },
            token="tok_work_os_update",
        )
        refreshed_card = {"schema": "2.0", "body": {"elements": []}}

        with (
            patch.object(
                adapter,
                "_run_work_os_card_action",
                new_callable=AsyncMock,
                return_value={"ok": True, "card": refreshed_card},
            ) as mock_run,
            patch.object(
                adapter,
                "_update_card_with_callback_token",
                new_callable=AsyncMock,
            ) as mock_update,
            patch.object(adapter, "_handle_card_action_event", new_callable=AsyncMock) as mock_generic,
        ):
            await adapter._handle_work_os_card_action_event(data)

        mock_run.assert_awaited_once()
        mock_update.assert_awaited_once_with("tok_work_os_update", refreshed_card)
        mock_generic.assert_not_awaited()


# ===========================================================================
# _on_card_action_trigger — inline card response for approval actions
# ===========================================================================

class _FakeCallBackCard:
    def __init__(self):
        self.type = None
        self.data = None


class _FakeP2Response:
    def __init__(self):
        self.card = None


@pytest.fixture(autouse=False)
def _patch_callback_card_types(monkeypatch):
    """Provide real-ish P2CardActionTriggerResponse / CallBackCard for tests."""
    monkeypatch.setattr(feishu_module, "P2CardActionTriggerResponse", _FakeP2Response)
    monkeypatch.setattr(feishu_module, "CallBackCard", _FakeCallBackCard)


class TestCardActionCallbackResponse:
    """Test that _on_card_action_trigger returns updated card inline."""

    def test_drops_action_when_loop_not_ready(self, _patch_callback_card_types):
        adapter = _make_adapter()
        adapter._loop = None
        data = _make_card_action_data({"hermes_action": "approve_once", "approval_id": 1})

        with patch("asyncio.run_coroutine_threadsafe") as mock_submit:
            response = adapter._on_card_action_trigger(data)

        assert response is not None
        assert response.card is None
        mock_submit.assert_not_called()

    def test_returns_card_for_approve_action(self, _patch_callback_card_types):
        adapter = _make_adapter()
        adapter._loop = MagicMock()
        adapter._loop.is_closed = MagicMock(return_value=False)
        adapter._allowed_group_users = {"ou_bob"}
        adapter._approval_state[1] = {
            "session_key": "sess-1",
            "message_id": "msg-1",
            "chat_id": "oc_12345",
        }
        data = _make_card_action_data(
            {"hermes_action": "approve_once", "approval_id": 1},
            open_id="ou_bob",
        )
        adapter._sender_name_cache["ou_bob"] = ("Bob", 9999999999)

        with patch("asyncio.run_coroutine_threadsafe", side_effect=_close_submitted_coro):
            response = adapter._on_card_action_trigger(data)

        assert response is not None
        assert response.card is not None
        assert response.card.type == "raw"
        card = response.card.data
        assert card["header"]["template"] == "green"
        assert "Approved once" in card["header"]["title"]["content"]
        assert "Bob" in card["elements"][0]["content"]


    def test_ignores_expired_cached_name(self, _patch_callback_card_types):
        adapter = _make_adapter()
        adapter._loop = MagicMock()
        adapter._loop.is_closed = MagicMock(return_value=False)
        adapter._allowed_group_users = {"ou_expired"}
        adapter._approval_state[4] = {
            "session_key": "sess-4",
            "message_id": "msg-4",
            "chat_id": "oc_12345",
        }
        data = _make_card_action_data(
            {"hermes_action": "approve_once", "approval_id": 4},
            open_id="ou_expired",
        )
        adapter._sender_name_cache["ou_expired"] = ("Old Name", 1)

        with patch("asyncio.run_coroutine_threadsafe", side_effect=_close_submitted_coro):
            response = adapter._on_card_action_trigger(data)

        card = response.card.data
        assert "Old Name" not in card["elements"][0]["content"]
        assert "ou_expired" in card["elements"][0]["content"]

    def test_rejects_approval_click_from_unauthorized_user(self, _patch_callback_card_types):
        adapter = _make_adapter()
        adapter._loop = MagicMock()
        adapter._loop.is_closed = MagicMock(return_value=False)
        adapter._allowed_group_users = {"ou_allowed"}
        adapter._approval_state[5] = {
            "session_key": "sess-5",
            "message_id": "msg-5",
            "chat_id": "oc_12345",
        }
        data = _make_card_action_data(
            {"hermes_action": "approve_once", "approval_id": 5},
            open_id="ou_attacker",
        )

        with patch("asyncio.run_coroutine_threadsafe") as mock_submit:
            response = adapter._on_card_action_trigger(data)

        assert response is not None
        assert response.card is None
        mock_submit.assert_not_called()

    def test_skill_approval_callback_resolves_envelope_inline(self, _patch_callback_card_types):
        adapter = _make_adapter()
        adapter._loop = MagicMock()
        adapter._loop.is_closed = MagicMock(return_value=False)
        adapter._allowed_group_users = {"ou_owner"}
        request = {
            "action_id": "skill-approval-abc",
            "state": "pending",
            "chat_id": "oc_12345",
            "bound_user_id": "ou_owner",
            "skill_name": "concise-review",
        }
        resolved = {**request, "state": "approved"}
        data = _make_card_action_data(
            {
                "hermes_skill_approval_action": "approve",
                "skill_approval_action_id": "skill-approval-abc",
            },
            open_id="ou_owner",
        )

        with (
            patch(
                "agent.skill_learning.feishu_approval.load_approval_request",
                return_value=request,
            ),
            patch(
                "agent.skill_learning.feishu_approval.resolve_approval_request",
                return_value=resolved,
            ) as mock_resolve,
        ):
            response = adapter._on_card_action_trigger(data)

        mock_resolve.assert_called_once_with(
            action_id="skill-approval-abc",
            decision="approve",
            operator_open_id="ou_owner",
            chat_id="oc_12345",
        )
        assert response.card.data["schema"] == "2.0"
        assert response.card.data["header"]["template"] == "green"

    def test_skill_approval_callback_rejects_other_operator(self, _patch_callback_card_types):
        adapter = _make_adapter()
        adapter._loop = MagicMock()
        adapter._loop.is_closed = MagicMock(return_value=False)
        adapter._allowed_group_users = {"ou_owner", "ou_other"}
        request = {
            "action_id": "skill-approval-abc",
            "state": "pending",
            "chat_id": "oc_12345",
            "bound_user_id": "ou_owner",
        }
        data = _make_card_action_data(
            {
                "hermes_skill_approval_action": "approve",
                "skill_approval_action_id": "skill-approval-abc",
            },
            open_id="ou_other",
        )

        with (
            patch(
                "agent.skill_learning.feishu_approval.load_approval_request",
                return_value=request,
            ),
            patch(
                "agent.skill_learning.feishu_approval.resolve_approval_request",
            ) as mock_resolve,
        ):
            response = adapter._on_card_action_trigger(data)

        assert response.card is None
        mock_resolve.assert_not_called()


    def test_update_prompt_unauthorized_operator_returns_no_card(self, _patch_callback_card_types):
        adapter = _make_adapter()
        adapter._loop = MagicMock()
        adapter._loop.is_closed = MagicMock(return_value=False)
        adapter._update_prompt_state[1] = {
            "session_key": "sess-up-1",
            "message_id": "msg_up_006",
            "chat_id": "oc_12345",
        }
        adapter._allowed_group_users = {"ou_allowed"}
        data = _make_card_action_data(
            {"hermes_update_prompt_action": "y", "update_prompt_id": 1},
            open_id="ou_intruder",
        )

        with patch("asyncio.run_coroutine_threadsafe") as mock_submit:
            response = adapter._on_card_action_trigger(data)

        assert response is not None
        assert response.card is None
        mock_submit.assert_not_called()


    def test_update_prompt_chat_mismatch_returns_no_card(self, _patch_callback_card_types):
        adapter = _make_adapter()
        adapter._loop = MagicMock()
        adapter._loop.is_closed = MagicMock(return_value=False)
        adapter._allowed_group_users = {"ou_bob"}
        adapter._update_prompt_state[8] = {
            "session_key": "sess-up-8",
            "message_id": "msg_up_008",
            "chat_id": "oc_expected",
        }
        data = _make_card_action_data(
            {"hermes_update_prompt_action": "y", "update_prompt_id": 8},
            chat_id="oc_mismatch",
            open_id="ou_bob",
        )

        with patch("asyncio.run_coroutine_threadsafe") as mock_submit:
            response = adapter._on_card_action_trigger(data)

        assert response is not None
        assert response.card is None
        assert 8 in adapter._update_prompt_state
        mock_submit.assert_not_called()


class TestResolveUpdatePrompt:
    """Test update prompt resolution persists the response file."""

    @pytest.mark.asyncio
    async def test_writes_response_file(self, tmp_path, monkeypatch):
        adapter = _make_adapter()
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
        (tmp_path / ".hermes").mkdir()
        adapter._update_prompt_state[1] = {
            "session_key": "sess-up-1",
            "message_id": "msg_up_003",
            "chat_id": "oc_12345",
        }

        await adapter._resolve_update_prompt(1, "y", "Alice")

        assert (tmp_path / ".hermes" / ".update_response").read_text() == "y"
        assert 1 not in adapter._update_prompt_state
