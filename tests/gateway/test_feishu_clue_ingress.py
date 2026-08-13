from __future__ import annotations

import logging
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import gateway.config as gateway_config
from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import MessageType
from plugins.platforms.feishu import adapter as feishu_adapter
from plugins.platforms.feishu.adapter import FeishuAdapter, _apply_yaml_config


_SOURCE_TIME_MS = "1767225600000"  # 2026-01-01T00:00:00Z


def _message_event(*, text: str, message_id: str = "om_ingress_1") -> SimpleNamespace:
    message = SimpleNamespace(
        message_id=message_id,
        chat_id="oc_ingress_1",
        chat_type="p2p",
        message_type="text",
        content=text,
        create_time=_SOURCE_TIME_MS,
        thread_id="omt_ingress_1",
        root_id="om_root_1",
        parent_id=None,
        upper_message_id=None,
        mentions=[],
    )
    sender_id = SimpleNamespace(
        open_id="ou_ingress_owner",
        user_id="u_must_not_persist",
        union_id="on_must_not_persist",
    )
    sender = SimpleNamespace(sender_type="user", sender_id=sender_id)
    return SimpleNamespace(event=SimpleNamespace(message=message, sender=sender))


def _adapter(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    enabled: bool,
) -> FeishuAdapter:
    monkeypatch.setattr(feishu_adapter, "get_hermes_home", lambda: tmp_path / "profile")
    adapter = FeishuAdapter(
        PlatformConfig(extra={"personal_clues_enabled": enabled})
    )
    adapter._admit = lambda _sender, _message: None
    adapter._is_duplicate = lambda _message_id: False
    adapter._extract_message_content = AsyncMock()
    adapter.get_chat_info = AsyncMock(
        return_value={"name": "Private chat", "type": "dm"}
    )
    adapter._resolve_sender_profile = AsyncMock(
        return_value={
            "user_id": "ou_ingress_owner",
            "user_name": "Owner",
            "user_id_alt": None,
        }
    )
    adapter._fetch_message_text = AsyncMock(return_value=None)
    adapter._dispatch_inbound_event = AsyncMock()
    return adapter


def _db_bytes(path: Path) -> bytes:
    return b"".join(
        candidate.read_bytes()
        for candidate in sorted(path.parent.glob(f"{path.name}*"))
        if candidate.is_file()
    )


def test_personal_clue_ingress_is_opt_in_and_yaml_reaches_adapter_extra() -> None:
    assert FeishuAdapter._load_settings({}).personal_clues_enabled is False
    assert _apply_yaml_config({}, {"personal_clues_enabled": True}) == {
        "personal_clues_enabled": True
    }
    assert (
        FeishuAdapter._load_settings(
            {"personal_clues_enabled": True}
        ).personal_clues_enabled
        is True
    )


def test_gateway_config_propagates_personal_clue_opt_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "config.yaml").write_text(
        "feishu:\n  personal_clues_enabled: true\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(gateway_config, "get_hermes_home", lambda: tmp_path)
    monkeypatch.delenv("FEISHU_APP_ID", raising=False)
    monkeypatch.delenv("FEISHU_APP_SECRET", raising=False)

    loaded = gateway_config.load_gateway_config()

    assert loaded.platforms[Platform.FEISHU].extra["personal_clues_enabled"] is True


@pytest.mark.asyncio
async def test_admitted_human_text_reaches_profile_clue_store_without_raw_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    canary = "请修复支付回调 FEISHU_RAW_CANARY_7b35b4b8"
    adapter = _adapter(monkeypatch, tmp_path, enabled=True)
    adapter._extract_message_content.return_value = (
        canary,
        MessageType.TEXT,
        [],
        [],
        [],
    )

    with caplog.at_level(logging.INFO):
        await adapter._handle_message_event_data(_message_event(text=canary))

    database = tmp_path / "profile" / "state" / "personal-work-os.db"
    assert database.is_file()
    with sqlite3.connect(database) as connection:
        clue = connection.execute(
            "SELECT message_id, chat_id, thread_id, actor, action, source_time FROM clues"
        ).fetchone()
        observation = connection.execute(
            "SELECT lane, window, is_clue FROM clue_observation"
        ).fetchone()
        checkpoint = connection.execute(
            "SELECT lane, window, last_cursor, message_count, clue_count FROM clue_checkpoint"
        ).fetchone()

    assert clue == (
        "om_ingress_1",
        "oc_ingress_1",
        "omt_ingress_1",
        "ou_ingress_owner",
        "fix",
        "2026-01-01T00:00:00+00:00",
    )
    assert observation == ("realtime", "2026-01-01", 1)
    assert checkpoint == ("realtime", "2026-01-01", "om_ingress_1", 1, 1)
    assert canary.encode() not in _db_bytes(database)
    assert b"u_must_not_persist" not in _db_bytes(database)
    assert b"on_must_not_persist" not in _db_bytes(database)
    assert canary not in caplog.text
    adapter._dispatch_inbound_event.assert_awaited_once()
    dispatched = adapter._dispatch_inbound_event.await_args.args[0]
    assert dispatched.metadata["redact_log_content"] is True


@pytest.mark.asyncio
async def test_disabled_denied_and_duplicate_messages_do_not_create_clue_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    event = _message_event(text="请修复任务")
    disabled = _adapter(monkeypatch, tmp_path, enabled=False)
    disabled._extract_message_content.return_value = (
        "请修复任务",
        MessageType.TEXT,
        [],
        [],
        [],
    )
    await disabled._handle_message_event_data(event)

    denied = _adapter(monkeypatch, tmp_path, enabled=True)
    denied._admit = lambda _sender, _message: "not_allowed"
    await denied._handle_message_event_data(event)

    duplicate = _adapter(monkeypatch, tmp_path, enabled=True)
    duplicate._is_duplicate = lambda _message_id: True
    await duplicate._handle_message_event_data(event)

    assert not (tmp_path / "profile" / "state" / "personal-work-os.db").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "is_bot"),
    (("请修复任务", True), ("/status", False)),
)
async def test_bot_and_command_events_are_not_observed_as_personal_clues(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    text: str,
    is_bot: bool,
) -> None:
    adapter = _adapter(monkeypatch, tmp_path, enabled=True)
    adapter._extract_message_content.return_value = (
        text,
        MessageType.TEXT,
        [],
        [],
        [],
    )
    data = _message_event(text=text)
    message = data.event.message
    await adapter._process_inbound_message(
        data=data,
        message=message,
        sender_id=data.event.sender.sender_id,
        chat_type="p2p",
        message_id=message.message_id,
        is_bot=is_bot,
    )

    assert not (tmp_path / "profile" / "state" / "personal-work-os.db").exists()
    adapter._dispatch_inbound_event.assert_awaited_once()


@pytest.mark.asyncio
async def test_clue_store_failure_does_not_block_normal_gateway_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    adapter = _adapter(monkeypatch, tmp_path, enabled=True)
    adapter._extract_message_content.return_value = (
        "请修复任务",
        MessageType.TEXT,
        [],
        [],
        [],
    )
    monkeypatch.setattr(
        adapter,
        "_get_personal_clue_store",
        lambda: (_ for _ in ()).throw(sqlite3.OperationalError("disk unavailable")),
        raising=False,
    )
    data = _message_event(text="请修复任务")

    with caplog.at_level(logging.WARNING):
        await adapter._process_inbound_message(
            data=data,
            message=data.event.message,
            sender_id=data.event.sender.sender_id,
            chat_type="p2p",
            message_id=data.event.message.message_id,
            is_bot=False,
        )

    adapter._dispatch_inbound_event.assert_awaited_once()
    assert "Personal clue observation failed" in caplog.text
