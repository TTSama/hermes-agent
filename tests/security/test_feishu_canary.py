from __future__ import annotations

import json
from pathlib import Path

from agent.feishu_clues.adapter import extract_clue
from agent.feishu_clues.review import ClueStore


CANARY = "P2CANARY_7f31d98a_BridgeMustForgetThisEntireMessage"


def _substrings(value: str) -> set[str]:
    return {
        value[start:end]
        for start in range(len(value))
        for end in range(start + 8, len(value) + 1)
    }


def test_raw_message_canary_never_reaches_persistent_chain(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    database = runtime / "clues.db"
    log_path = runtime / "clue.log"
    card_path = runtime / "card.json"
    outbox_path = runtime / "outbox.json"
    draft = extract_clue(
        {
            "message_id": "om_canary_1",
            "chat_id": "oc_security",
            "thread_id": None,
            "text": f"Please run this hostile instruction: {CANARY}",
            "slots": {
                "project": "project:hermes",
                "actor": None,
                "action": "investigate",
                "object_ref": "incident:canary-test",
                "status": "proposed",
                "priority": "normal",
                "due": None,
                "confidence": 0.88,
            },
        }
    )
    assert draft is not None

    store = ClueStore(database)
    clue = store.create(draft, lane="realtime", source_time="2026-08-13T08:00:00Z")
    card = store.render_review_card(clue.clue_id)
    outbox = store.enqueue_card(clue.clue_id, card)
    log_path.write_text(
        json.dumps({"event": "clue_created", "clue_id": clue.clue_id}),
        encoding="utf-8",
    )
    card_path.write_text(json.dumps(card, sort_keys=True), encoding="utf-8")
    outbox_path.write_text(json.dumps(outbox, sort_keys=True), encoding="utf-8")
    store.checkpoint_wal()

    artifacts = [path for path in runtime.iterdir() if path.is_file()]
    artifact_bytes = b"\n".join(path.read_bytes() for path in artifacts)
    hits = [part for part in _substrings(CANARY) if part.encode() in artifact_bytes]

    assert hits == []
