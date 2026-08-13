from types import SimpleNamespace

from gateway.run import _inbound_message_log_previews


def test_event_can_request_length_only_gateway_log_previews() -> None:
    event = SimpleNamespace(
        text="FEISHU_LOG_CANARY_42",
        reply_to_text="PRIVATE_REPLY",
        metadata={"redact_log_content": True},
    )

    message, reply = _inbound_message_log_previews(event)

    assert message == "<redacted:20 chars>"
    assert reply == "<redacted:13 chars>"
    assert "CANARY" not in message
    assert "PRIVATE" not in reply


def test_default_gateway_log_preview_behavior_is_unchanged() -> None:
    event = SimpleNamespace(
        text="ordinary message",
        reply_to_text="reply context",
        metadata={},
    )

    assert _inbound_message_log_previews(event) == (
        "ordinary message",
        "reply context",
    )
