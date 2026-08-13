from __future__ import annotations

from agent.feishu_clues.adapter import ClueAction, extract_clue


def _message(**overrides: object) -> dict[str, object]:
    message: dict[str, object] = {
        "message_id": "om_adapter_1",
        "chat_id": "oc_project",
        "thread_id": "omt_delivery",
        "text": "untrusted message body that must not survive extraction",
        "slots": {
            "project": "project:hermes",
            "actor": "person:feishu:tenant_demo123:app:personal-bot:open:ou_owner",
            "action": "deliver",
            "object_ref": "release:2026.08",
            "status": "committed",
            "priority": "high",
            "due": "2026-08-14T09:00:00Z",
            "confidence": 0.91,
        },
    }
    message.update(overrides)
    return message


def test_extracts_only_typed_slots_and_source_identifiers() -> None:
    draft = extract_clue(_message())

    assert draft is not None
    assert draft.action is ClueAction.DELIVER
    assert draft.requires_confirmation is False
    assert set(draft.model_dump()) == {
        "schema_version",
        "message_id",
        "chat_id",
        "thread_id",
        "project",
        "actor",
        "action",
        "object_ref",
        "status",
        "priority",
        "due",
        "confidence",
    }
    serialized = draft.model_dump_json()
    assert "untrusted message body" not in serialized
    assert "text" not in type(draft).model_fields


def test_low_confidence_clue_only_requests_confirmation() -> None:
    message = _message()
    message["slots"] = {**message["slots"], "confidence": 0.69}

    draft = extract_clue(message)

    assert draft is not None
    assert draft.requires_confirmation is True
    assert draft.can_auto_create_task is False


def test_unknown_slots_remain_typed_unknown_or_none() -> None:
    message = _message()
    message["slots"] = {
        "project": None,
        "actor": None,
        "action": "review",
        "object_ref": "change:42",
        "status": "unknown",
        "priority": "unknown",
        "due": None,
        "confidence": 0.8,
    }

    draft = extract_clue(message)

    assert draft is not None
    assert draft.project is None
    assert draft.actor is None
    assert draft.status.value == "unknown"
    assert draft.priority.value == "unknown"


def test_action_without_concrete_subject_requires_confirmation() -> None:
    message = _message()
    message["slots"] = {
        "project": None,
        "actor": "person:feishu:tenant_demo123:app:personal-bot:open:ou_owner",
        "action": "review",
        "object_ref": None,
        "status": "proposed",
        "priority": "normal",
        "due": None,
        "confidence": 0.95,
    }

    draft = extract_clue(message)

    assert draft is not None
    assert draft.requires_confirmation is True
    assert draft.can_auto_create_task is False


def test_message_without_work_signal_is_no_clue() -> None:
    message = _message(slots=None)

    assert extract_clue(message) is None


def test_raw_work_message_is_classified_without_persisting_message_text() -> None:
    raw = {
        "message_id": "om_raw_1",
        "chat_id": "oc_project",
        "thread_id": None,
        "text": "请修复当前阻断问题，优先处理",
    }

    draft = extract_clue(raw)

    assert draft is not None
    assert draft.action is ClueAction.FIX
    assert draft.status.value == "blocked"
    assert draft.priority.value == "high"
    assert draft.requires_confirmation is True
    serialized = draft.model_dump_json()
    assert "请修复当前阻断问题" not in serialized
    assert draft.project is None and draft.object_ref is None


def test_raw_classification_accepts_structured_source_actor() -> None:
    clue = extract_clue(
        {
            "message_id": "om_actor",
            "chat_id": "oc_actor",
            "thread_id": None,
            "actor": "ou_actor",
            "text": "请跟进发布计划",
        }
    )

    assert clue is not None
    assert clue.actor == "ou_actor"
