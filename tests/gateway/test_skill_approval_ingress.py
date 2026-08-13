from __future__ import annotations

from types import SimpleNamespace

import pytest

import gateway.run as gateway_run
from gateway.config import Platform
from gateway.platforms.base import MessageEvent, SendResult
from gateway.session import SessionSource


class _SkillApprovalAdapter:
    def __init__(self) -> None:
        self.calls = []

    async def send_skill_approval_request(self, chat_id, request, metadata=None):
        self.calls.append((chat_id, request, metadata))
        return SendResult(success=True, message_id="msg_skill")


def _runner(adapter):
    runner = object.__new__(gateway_run.GatewayRunner)
    runner._session_key_for_source = lambda source: "feishu-session"
    runner._adapter_for_source = lambda source: adapter
    runner._thread_metadata_for_source = lambda source, anchor=None: {"thread_id": "th_1"}
    runner._evict_cached_agent = lambda session_key: None
    return runner


@pytest.mark.asyncio
async def test_feishu_skills_approve_sends_candidate_card_instead_of_applying(
    tmp_path,
    monkeypatch,
) -> None:
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))

    from hermes_cli import config
    from tools import write_approval as wa

    current = config.load_config()
    current.setdefault("skills", {})["write_approval"] = True
    config.save_config(current)
    pending = wa.stage_write(
        wa.SKILLS,
        {"action": "edit", "name": "concise-review"},
        summary="automatic candidate",
        origin="background_review",
        requires_candidate_promotion=True,
    )
    wa.update_pending(wa.SKILLS, pending["id"], candidate_id="auto-fixture-0001")

    import agent.skill_learning.feishu_approval as approval_module

    monkeypatch.setattr(
        approval_module,
        "create_approval_request",
        lambda **kwargs: {
            "action_id": "skill-approval-abc",
            "candidate_id": kwargs["candidate_id"],
            "bound_user_id": kwargs["bound_user_id"],
            "chat_id": kwargs["chat_id"],
        },
    )
    adapter = _SkillApprovalAdapter()
    source = SessionSource(
        platform=Platform.FEISHU,
        user_id="u_tenant",
        chat_id="oc_chat",
        user_name="Owner",
    )
    raw = SimpleNamespace(
        event=SimpleNamespace(
            sender=SimpleNamespace(
                sender_id=SimpleNamespace(open_id="ou_owner")
            )
        )
    )
    event = MessageEvent(
        text=f"/skills approve {pending['id']}",
        source=source,
        raw_message=raw,
    )

    result = await _runner(adapter)._handle_skills_command(event)

    assert result is None
    assert adapter.calls == [
        (
            "oc_chat",
            {
                "action_id": "skill-approval-abc",
                "candidate_id": "auto-fixture-0001",
                "bound_user_id": "ou_owner",
                "chat_id": "oc_chat",
            },
            {"thread_id": "th_1"},
        )
    ]
    assert wa.get_pending(wa.SKILLS, pending["id"]) is not None
