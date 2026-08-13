from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator

from agent.feishu_clues.adapter import (
    ClueAction,
    ClueDraft,
    CluePriority,
    ClueStatus,
    extract_clue,
)


class ReviewAction(str, Enum):
    CONFIRM = "confirm"
    CORRECT = "correct"
    REJECT = "reject"


class ClueCorrection(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    project: StrictStr | None
    actor: StrictStr | None
    action: ClueAction
    object_ref: StrictStr | None
    status: ClueStatus
    priority: CluePriority
    due: datetime | None
    user_confirmation: StrictStr | None = Field(default=None, max_length=80)

    @field_validator("user_confirmation")
    @classmethod
    def _safe_confirmation(cls, value: str | None) -> str | None:
        if value is not None and (not value or any(char in value for char in "\r\n<>")):
            raise ValueError("invalid user confirmation")
        return value


@dataclass(frozen=True, slots=True)
class StoredClue:
    clue_id: str
    version: int
    message_id: str
    chat_id: str
    thread_id: str | None
    lane: str
    source_time: str
    project: str | None
    actor: str | None
    action: str
    object_ref: str | None
    status: str
    priority: str
    due: str | None
    confidence: float
    review_state: str


@dataclass(frozen=True, slots=True)
class Revision:
    version: int
    action: str
    slots: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ReviewResult:
    status: Literal["applied", "stale"]
    version: int


@dataclass(frozen=True, slots=True)
class ClueObservation:
    clue: StoredClue | None
    duplicate: bool


class ClueStore:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._migrate()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=5.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA busy_timeout=5000")
        return connection

    def _migrate(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS clues (
                    clue_id TEXT PRIMARY KEY,
                    version INTEGER NOT NULL,
                    message_id TEXT NOT NULL UNIQUE,
                    chat_id TEXT NOT NULL,
                    thread_id TEXT,
                    lane TEXT NOT NULL,
                    source_time TEXT NOT NULL,
                    project TEXT,
                    actor TEXT,
                    action TEXT NOT NULL,
                    object_ref TEXT,
                    status TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    due TEXT,
                    confidence REAL NOT NULL,
                    review_state TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS clue_revisions (
                    clue_id TEXT NOT NULL REFERENCES clues(clue_id),
                    version INTEGER NOT NULL,
                    action TEXT NOT NULL,
                    slots_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (clue_id, version)
                );
                CREATE TABLE IF NOT EXISTS kg_assertions (
                    clue_id TEXT NOT NULL REFERENCES clues(clue_id),
                    predicate TEXT NOT NULL,
                    value_json TEXT NOT NULL,
                    PRIMARY KEY (clue_id, predicate, value_json)
                );
                CREATE TABLE IF NOT EXISTS card_outbox (
                    delivery_id TEXT PRIMARY KEY,
                    clue_id TEXT NOT NULL REFERENCES clues(clue_id),
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS clue_observation (
                    message_id TEXT PRIMARY KEY,
                    lane TEXT NOT NULL,
                    window TEXT NOT NULL,
                    is_clue INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS clue_checkpoint (
                    lane TEXT NOT NULL,
                    window TEXT NOT NULL,
                    last_cursor TEXT NOT NULL,
                    message_count INTEGER NOT NULL,
                    clue_count INTEGER NOT NULL,
                    PRIMARY KEY (lane, window)
                );
                """
            )

    def create(self, draft: ClueDraft, *, lane: str, source_time: str) -> StoredClue:
        if lane not in {"realtime", "search"}:
            raise ValueError("unsupported clue lane")
        clue_id = f"clue_{hashlib.sha256(draft.message_id.encode()).hexdigest()[:20]}"
        with self._connect() as connection:
            self._insert_clue(connection, draft, lane=lane, source_time=source_time)
        return self.get(clue_id)

    def _insert_clue(
        self,
        connection: sqlite3.Connection,
        draft: ClueDraft,
        *,
        lane: str,
        source_time: str,
    ) -> str:
        clue_id = f"clue_{hashlib.sha256(draft.message_id.encode()).hexdigest()[:20]}"
        values = _draft_values(draft)
        connection.execute(
            """INSERT OR IGNORE INTO clues(
                clue_id, version, message_id, chat_id, thread_id, lane, source_time,
                project, actor, action, object_ref, status, priority, due,
                confidence, review_state
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                clue_id,
                1,
                draft.message_id,
                draft.chat_id,
                draft.thread_id,
                lane,
                source_time,
                values["project"],
                values["actor"],
                values["action"],
                values["object_ref"],
                values["status"],
                values["priority"],
                values["due"],
                draft.confidence,
                "pending_confirmation" if draft.requires_confirmation else "pending_review",
            ),
        )
        return clue_id

    def observe_message(
        self,
        message: Mapping[str, Any],
        *,
        lane: str,
        window: str,
        cursor: str,
        source_time: str,
    ) -> ClueObservation:
        if lane not in {"realtime", "search"}:
            raise ValueError("unsupported clue lane")
        message_id = str(message.get("message_id") or "")
        draft = extract_clue(message)
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            duplicate = connection.execute(
                "SELECT 1 FROM clue_observation WHERE message_id=?", (message_id,)
            ).fetchone() is not None
            clue_id: str | None = None
            if not duplicate:
                connection.execute(
                    "INSERT INTO clue_observation VALUES (?,?,?,?)",
                    (message_id, lane, window, int(draft is not None)),
                )
                if draft is not None:
                    clue_id = self._insert_clue(
                        connection, draft, lane=lane, source_time=source_time
                    )
            elif draft is not None:
                existing = connection.execute(
                    "SELECT clue_id FROM clues WHERE message_id=?", (message_id,)
                ).fetchone()
                clue_id = str(existing["clue_id"]) if existing else None
            counts = connection.execute(
                """SELECT count(*) AS messages, sum(is_clue) AS clues
                   FROM clue_observation WHERE lane=? AND window=?""",
                (lane, window),
            ).fetchone()
            connection.execute(
                """INSERT INTO clue_checkpoint VALUES (?,?,?,?,?)
                   ON CONFLICT(lane, window) DO UPDATE SET
                       last_cursor=excluded.last_cursor,
                       message_count=excluded.message_count,
                       clue_count=excluded.clue_count""",
                (
                    lane,
                    window,
                    cursor,
                    int(counts["messages"] or 0),
                    int(counts["clues"] or 0),
                ),
            )
            row = (
                connection.execute("SELECT * FROM clues WHERE clue_id=?", (clue_id,)).fetchone()
                if clue_id else None
            )
            connection.commit()
        return ClueObservation(StoredClue(**dict(row)) if row else None, duplicate)

    def coverage(self, lane: str, window: str) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM clue_checkpoint WHERE lane=? AND window=?",
                (lane, window),
            ).fetchone()
        if row is None:
            return {
                "lane": lane,
                "window": window,
                "last_cursor": "",
                "message_count": 0,
                "clue_count": 0,
            }
        return {
            "lane": row["lane"],
            "window": row["window"],
            "last_cursor": row["last_cursor"],
            "message_count": int(row["message_count"]),
            "clue_count": int(row["clue_count"]),
        }

    def get(self, clue_id: str) -> StoredClue:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM clues WHERE clue_id=?", (clue_id,)).fetchone()
        if row is None:
            raise KeyError(clue_id)
        return StoredClue(**dict(row))

    def review(
        self,
        clue_id: str,
        *,
        expected_version: int,
        action: ReviewAction,
        correction: ClueCorrection | None = None,
    ) -> ReviewResult:
        if action is ReviewAction.CORRECT and correction is None:
            raise ValueError("correct requires a complete replacement")
        if action is not ReviewAction.CORRECT and correction is not None:
            raise ValueError("correction is only valid for correct")
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT * FROM clues WHERE clue_id=?", (clue_id,)).fetchone()
            if row is None:
                raise KeyError(clue_id)
            current_version = int(row["version"])
            if current_version != expected_version:
                connection.rollback()
                return ReviewResult("stale", current_version)
            next_version = current_version + 1
            slots = _row_slots(row)
            review_state = "confirmed"
            if action is ReviewAction.CORRECT:
                assert correction is not None
                slots = _correction_values(correction)
                review_state = "corrected"
                connection.execute(
                    """UPDATE clues SET project=?, actor=?, action=?, object_ref=?, status=?,
                       priority=?, due=? WHERE clue_id=?""",
                    (
                        slots["project"],
                        slots["actor"],
                        slots["action"],
                        slots["object_ref"],
                        slots["status"],
                        slots["priority"],
                        slots["due"],
                        clue_id,
                    ),
                )
            elif action is ReviewAction.REJECT:
                review_state = "rejected"
            connection.execute(
                "INSERT INTO clue_revisions VALUES (?,?,?,?,?)",
                (
                    clue_id,
                    next_version,
                    action.value,
                    json.dumps(slots, sort_keys=True, separators=(",", ":")),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            connection.execute(
                "UPDATE clues SET version=?, review_state=? WHERE clue_id=? AND version=?",
                (next_version, review_state, clue_id, expected_version),
            )
            self._replace_assertions(connection, clue_id, slots, rejected=action is ReviewAction.REJECT)
            connection.commit()
        return ReviewResult("applied", next_version)

    def _replace_assertions(
        self,
        connection: sqlite3.Connection,
        clue_id: str,
        slots: Mapping[str, Any],
        *,
        rejected: bool,
    ) -> None:
        connection.execute("DELETE FROM kg_assertions WHERE clue_id=?", (clue_id,))
        if rejected:
            return
        assertions = _typed_assertions(clue_id, slots)
        connection.executemany(
            "INSERT INTO kg_assertions VALUES (?,?,?)",
            [
                (clue_id, assertion["predicate"], json.dumps(assertion["value"], sort_keys=True))
                for assertion in assertions
            ],
        )

    def revisions(self, clue_id: str) -> list[Revision]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT version, action, slots_json FROM clue_revisions WHERE clue_id=? ORDER BY version",
                (clue_id,),
            ).fetchall()
        return [Revision(int(row["version"]), row["action"], json.loads(row["slots_json"])) for row in rows]

    def active_assertions(self, clue_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT predicate, value_json FROM kg_assertions WHERE clue_id=? ORDER BY predicate, value_json",
                (clue_id,),
            ).fetchall()
        return [
            {"predicate": row["predicate"], "value": json.loads(row["value_json"])}
            for row in rows
        ]

    def render_review_card(
        self,
        clue_id: str,
        coverage: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        clue = self.get(clue_id)
        card: dict[str, Any] = {
            "clue_id": clue.clue_id,
            "clue_version": clue.version,
            "review_state": clue.review_state,
            "slots": {
                key: getattr(clue, key)
                for key in ("project", "actor", "action", "object_ref", "status", "priority", "due")
            },
            "source": {
                "message_id": clue.message_id,
                "chat_id": clue.chat_id,
                "thread_id": clue.thread_id,
                "lane": clue.lane,
                "source_time": clue.source_time,
            },
        }
        if coverage is not None:
            lanes = sorted(set(str(lane) for lane in coverage.get("lanes", ())))
            card["coverage"] = {
                "conversation_count": int(coverage.get("conversation_count", 0)),
                "message_count": int(coverage.get("message_count", 0)),
                "window_start": str(coverage.get("window_start", "")),
                "window_end": str(coverage.get("window_end", "")),
                "lanes": lanes,
                "claim": "query-driven coverage" if "search" in lanes else "visible realtime coverage",
            }
        return card

    def enqueue_card(self, clue_id: str, card: Mapping[str, Any]) -> dict[str, Any]:
        payload = json.dumps(card, sort_keys=True, separators=(",", ":"))
        delivery_id = f"delivery_{hashlib.sha256(f'{clue_id}:review'.encode()).hexdigest()[:20]}"
        with self._connect() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO card_outbox VALUES (?,?,?,?)",
                (delivery_id, clue_id, payload, "pending"),
            )
        return {"delivery_id": delivery_id, "clue_id": clue_id, "payload": json.loads(payload), "status": "pending"}

    def checkpoint_wal(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def _draft_values(draft: ClueDraft) -> dict[str, Any]:
    return {
        "project": draft.project,
        "actor": draft.actor,
        "action": draft.action.value,
        "object_ref": draft.object_ref,
        "status": draft.status.value,
        "priority": draft.priority.value,
        "due": draft.due.isoformat() if draft.due else None,
    }


def _row_slots(row: sqlite3.Row) -> dict[str, Any]:
    return {key: row[key] for key in ("project", "actor", "action", "object_ref", "status", "priority", "due")}


def _correction_values(correction: ClueCorrection) -> dict[str, Any]:
    return {
        "project": correction.project,
        "actor": correction.actor,
        "action": correction.action.value,
        "object_ref": correction.object_ref,
        "status": correction.status.value,
        "priority": correction.priority.value,
        "due": correction.due.isoformat() if correction.due else None,
        "user_confirmation": correction.user_confirmation,
    }


def _typed_assertions(clue_id: str, slots: Mapping[str, Any]) -> Sequence[dict[str, Any]]:
    assertions: list[dict[str, Any]] = [{"predicate": "type", "value": "Task"}]
    for key in ("project", "actor", "action", "object_ref", "status", "priority", "due"):
        if slots.get(key) is not None:
            assertions.append({"predicate": key, "value": slots[key]})
    if slots.get("actor") is not None:
        assertions.append({"predicate": "owned_by", "value": slots["actor"]})
    assertions.append({"predicate": "mentioned_in", "value": clue_id})
    return assertions
