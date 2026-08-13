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
        return None
    candidate = {
        "message_id": message.get("message_id"),
        "chat_id": message.get("chat_id"),
        "thread_id": message.get("thread_id"),
        "project": slots.get("project"),
        "actor": slots.get("actor"),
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
