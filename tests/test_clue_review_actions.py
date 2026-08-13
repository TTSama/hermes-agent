from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agent.feishu_clues.adapter import ClueDraft
from agent.feishu_clues.review import ClueCorrection, ClueStore, ReviewAction


def _draft() -> ClueDraft:
    return ClueDraft.model_validate(
        {
            "message_id": "om_review_1",
            "chat_id": "oc_project",
            "thread_id": "omt_review",
            "project": "project:hermes",
            "actor": "person:feishu:tenant_demo123:app:personal-bot:open:ou_owner",
            "action": "review",
            "object_ref": "change:42",
            "status": "proposed",
            "priority": "high",
            "due": "2026-08-14T09:00:00Z",
            "confidence": 0.92,
        }
    )


def _store(tmp_path: Path) -> tuple[ClueStore, str]:
    store = ClueStore(tmp_path / "clues.db")
    clue = store.create(_draft(), lane="realtime", source_time="2026-08-13T08:00:00Z")
    return store, clue.clue_id


def test_confirm_appends_revision_and_publishes_only_typed_assertions(tmp_path: Path) -> None:
    store, clue_id = _store(tmp_path)

    result = store.review(clue_id, expected_version=1, action=ReviewAction.CONFIRM)

    assert result.status == "applied"
    assert result.version == 2
    revisions = store.revisions(clue_id)
    assert [(revision.version, revision.action) for revision in revisions] == [(2, "confirm")]
    assertions = store.active_assertions(clue_id)
    assert assertions
    assert {assertion["predicate"] for assertion in assertions} <= {
        "type",
        "project",
        "actor",
        "action",
        "object_ref",
        "status",
        "priority",
        "due",
        "owned_by",
        "mentioned_in",
    }
    assert all("text" not in assertion and "summary" not in assertion for assertion in assertions)


def test_correct_requires_and_applies_complete_typed_replacement(tmp_path: Path) -> None:
    store, clue_id = _store(tmp_path)
    correction = ClueCorrection(
        project="project:work-os",
        actor=None,
        action="deliver",
        object_ref="release:2026.08",
        status="in_progress",
        priority="urgent",
        due=None,
        user_confirmation="Work OS release",
    )

    result = store.review(
        clue_id,
        expected_version=1,
        action=ReviewAction.CORRECT,
        correction=correction,
    )

    assert result.status == "applied"
    assert result.version == 2
    current = store.get(clue_id)
    assert current.project == "project:work-os"
    assert current.action == "deliver"
    assert current.object_ref == "release:2026.08"
    assert store.revisions(clue_id)[0].slots["user_confirmation"] == "Work OS release"


def test_reject_appends_revision_and_removes_active_facts(tmp_path: Path) -> None:
    store, clue_id = _store(tmp_path)
    assert store.review(clue_id, expected_version=1, action=ReviewAction.CONFIRM).status == "applied"

    result = store.review(clue_id, expected_version=2, action=ReviewAction.REJECT)

    assert result.status == "applied"
    assert result.version == 3
    assert store.get(clue_id).review_state == "rejected"
    assert store.active_assertions(clue_id) == []
    assert [revision.action for revision in store.revisions(clue_id)] == ["confirm", "reject"]


def test_stale_version_returns_stale_with_zero_writes(tmp_path: Path) -> None:
    store, clue_id = _store(tmp_path)
    store.review(clue_id, expected_version=1, action=ReviewAction.CONFIRM)
    before = store.revisions(clue_id)

    result = store.review(clue_id, expected_version=1, action=ReviewAction.REJECT)

    assert result.status == "stale"
    assert result.version == 2
    assert store.revisions(clue_id) == before
    assert store.get(clue_id).review_state == "confirmed"


def test_concurrent_actions_allow_exactly_one_revision(tmp_path: Path) -> None:
    store, clue_id = _store(tmp_path)

    def act(action: ReviewAction) -> str:
        worker_store = ClueStore(store.path)
        return worker_store.review(clue_id, expected_version=1, action=action).status

    with ThreadPoolExecutor(max_workers=2) as executor:
        statuses = list(executor.map(act, (ReviewAction.CONFIRM, ReviewAction.REJECT)))

    assert sorted(statuses) == ["applied", "stale"]
    assert len(store.revisions(clue_id)) == 1
    assert store.get(clue_id).version == 2


def test_coverage_rendering_declares_window_counts_and_lanes(tmp_path: Path) -> None:
    store, clue_id = _store(tmp_path)

    card = store.render_review_card(
        clue_id,
        coverage={
            "conversation_count": 3,
            "message_count": 18,
            "window_start": "2026-08-12T00:00:00Z",
            "window_end": "2026-08-13T00:00:00Z",
            "lanes": ["realtime", "search"],
        },
    )

    assert card["coverage"] == {
        "conversation_count": 3,
        "message_count": 18,
        "window_start": "2026-08-12T00:00:00Z",
        "window_end": "2026-08-13T00:00:00Z",
        "lanes": ["realtime", "search"],
        "claim": "query-driven coverage",
    }


def test_observe_message_advances_lane_checkpoint_with_dedup(tmp_path: Path) -> None:
    store = ClueStore(tmp_path / "clues.db")
    message = {
        "message_id": "om_runtime_1",
        "chat_id": "oc_project",
        "thread_id": None,
        "text": "请跟进这个事项",
    }

    first = store.observe_message(
        message,
        lane="realtime",
        window="2026-08-13",
        cursor="delivery-1",
        source_time="2026-08-13T08:00:00Z",
    )
    replay = store.observe_message(
        message,
        lane="realtime",
        window="2026-08-13",
        cursor="delivery-2",
        source_time="2026-08-13T08:00:00Z",
    )

    assert first.clue is not None and first.duplicate is False
    assert replay.clue is not None and replay.duplicate is True
    coverage = store.coverage("realtime", "2026-08-13")
    assert coverage == {
        "lane": "realtime",
        "window": "2026-08-13",
        "last_cursor": "delivery-2",
        "message_count": 1,
        "clue_count": 1,
    }
