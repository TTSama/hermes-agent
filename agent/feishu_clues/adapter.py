from __future__ import annotations

from datetime import datetime
from enum import Enum
import re
from typing import Any, Final, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field, StrictStr, ValidationError, field_validator


_MESSAGE_ID: Final = re.compile(r"^om_[A-Za-z0-9_-]{1,128}$")
_CHAT_ID: Final = re.compile(r"^oc_[A-Za-z0-9_-]{1,128}$")
_THREAD_ID: Final = re.compile(r"^omt_[A-Za-z0-9_-]{1,128}$")
_PROJECT: Final = re.compile(r"^project:[A-Za-z0-9._/-]{1,200}$")
_CONFIDENCE_THRESHOLD: Final = 0.70


class ClueAction(str, Enum):
    CREATE = "create"
    REVIEW = "review"
    CONFIRM = "confirm"
    DECIDE = "decide"
    SCHEDULE = "schedule"
    INVESTIGATE = "investigate"
    FIX = "fix"
    DELIVER = "deliver"
    REPLY = "reply"
    FOLLOW_UP = "follow_up"
    WAIT = "wait"
    APPROVE = "approve"
    OTHER = "other"
    UNKNOWN = "unknown"


class ClueStatus(str, Enum):
    PROPOSED = "proposed"
    COMMITTED = "committed"
    IN_PROGRESS = "in_progress"
    WAITING = "waiting"
    BLOCKED = "blocked"
    DONE = "done"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"


class CluePriority(str, Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"
    UNKNOWN = "unknown"


class ClueDraft(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["feishu-clue-draft/v2"] = "feishu-clue-draft/v2"
    message_id: StrictStr
    chat_id: StrictStr
    thread_id: StrictStr | None
    project: StrictStr | None
    actor: StrictStr | None
    action: ClueAction
    object_ref: StrictStr | None
    status: ClueStatus
    priority: CluePriority
    due: datetime | None
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("message_id")
    @classmethod
    def _valid_message_id(cls, value: str) -> str:
        if not _MESSAGE_ID.fullmatch(value):
            raise ValueError("invalid Feishu message id")
        return value

    @field_validator("chat_id")
    @classmethod
    def _valid_chat_id(cls, value: str) -> str:
        if not _CHAT_ID.fullmatch(value):
            raise ValueError("invalid Feishu chat id")
        return value

    @field_validator("thread_id")
    @classmethod
    def _valid_thread_id(cls, value: str | None) -> str | None:
        if value is not None and not _THREAD_ID.fullmatch(value):
            raise ValueError("invalid Feishu thread id")
        return value

    @field_validator("project")
    @classmethod
    def _valid_project(cls, value: str | None) -> str | None:
        if value is not None and not _PROJECT.fullmatch(value):
            raise ValueError("invalid project reference")
        return value

    @field_validator("actor", "object_ref")
    @classmethod
    def _bounded_reference(cls, value: str | None) -> str | None:
        if value is not None and (not value or len(value) > 256):
            raise ValueError("reference must contain at most 256 characters")
        return value

    @property
    def has_concrete_subject(self) -> bool:
        return self.project is not None or self.object_ref is not None

    @property
    def requires_confirmation(self) -> bool:
        return self.confidence < _CONFIDENCE_THRESHOLD or not self.has_concrete_subject

    @property
    def can_auto_create_task(self) -> bool:
        return not self.requires_confirmation


def extract_clue(message: Mapping[str, Any]) -> ClueDraft | None:
    slots = message.get("slots")
    if not isinstance(slots, Mapping):
        slots = _classify_raw_text(message.get("text"))
        if slots is None:
            return None
    actor = slots.get("actor")
    if actor is None:
        actor = message.get("actor")
    candidate = {
        "message_id": message.get("message_id"),
        "chat_id": message.get("chat_id"),
        "thread_id": message.get("thread_id"),
        "project": slots.get("project"),
        "actor": actor,
        "action": slots.get("action", "unknown"),
        "object_ref": slots.get("object_ref"),
        "status": slots.get("status", "unknown"),
        "priority": slots.get("priority", "unknown"),
        "due": slots.get("due"),
        "confidence": slots.get("confidence"),
    }
    try:
        return ClueDraft.model_validate(candidate)
    except ValidationError:
        return None


def _classify_raw_text(raw_text: Any) -> Mapping[str, Any] | None:
    """Map raw text to closed slots without returning or retaining the text."""

    if not isinstance(raw_text, str) or not raw_text.strip():
        return None
    text = raw_text.strip()
    action_patterns = (
        ("fix", r"修复|解决|fix|resolve"),
        ("review", r"评审|审查|review|check"),
        ("confirm", r"确认|confirm"),
        ("decide", r"决定|决策|decide"),
        ("schedule", r"排期|安排|schedule"),
        ("investigate", r"调查|排查|investigate"),
        ("deliver", r"交付|发布|deliver|ship"),
        ("reply", r"回复|答复|reply"),
        ("follow_up", r"跟进|follow[ -]?up"),
        ("wait", r"等待|wait"),
        ("approve", r"审批|批准|approve"),
        ("create", r"创建|新增|create|add"),
    )
    action = next(
        (name for name, pattern in action_patterns if re.search(pattern, text, re.I)),
        None,
    )
    work_marker = re.search(
        r"(?:请|需要|麻烦|待办|任务|阻断|优先|urgent|please|need|todo|blocked)",
        text,
        re.I,
    )
    if action is None and work_marker is None:
        return None
    status = (
        "blocked" if re.search(r"阻断|blocked", text, re.I)
        else "waiting" if re.search(r"等待|waiting", text, re.I)
        else "done" if re.search(r"完成|done", text, re.I)
        else "proposed"
    )
    priority = (
        "urgent" if re.search(r"紧急|urgent", text, re.I)
        else "high" if re.search(r"优先|high priority", text, re.I)
        else "unknown"
    )
    return {
        "project": None,
        "actor": None,
        "action": action or "unknown",
        "object_ref": None,
        "status": status,
        "priority": priority,
        "due": None,
        "confidence": 0.55,
    }
