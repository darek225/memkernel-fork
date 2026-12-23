"""Per-turn flush wrapper + MemoryService behaviors (in-process)."""
from __future__ import annotations

import pytest
from memkernel.store import SourceLockError

from memkernel_fork.flush import PerTurnFlushSession
from memkernel_fork.service import MemoryService


def test_turn1_fact_recallable_in_turn2_separate_items():
    svc = MemoryService(capacity_kb=128)
    flusher = PerTurnFlushSession(svc.store)

    rep = flusher.add_turn(
        "The staging deploy key is named falcon-stage-key-7. Sprint planning runs every Monday at 11 AM.",
        assistant="Got it.",
    )
    assert rep["parse_ok"] is True
    assert rep["fabricated_rejected"] == 0
    texts = [i["text"] for i in rep["items"]]
    # two facts, two items, no merged summary item
    assert "The staging deploy key is named falcon-stage-key-7." in texts
    assert "Sprint planning runs every Monday at 11 AM." in texts
    assert len(rep["item_ids"]) == len(texts) >= 3  # + assistant "Got it." as src=A

    # turn 2 of the same live session: recall sees turn 1's facts
    rec = svc.recall("staging deploy key")
    assert any("falcon-stage-key-7" in h["text"] for h in rec["hits"]), rec
    rec2 = svc.recall("sprint planning Monday 11 AM")
    assert any("Monday at 11 AM" in h["text"] for h in rec2["hits"]), rec2

    # user facts outrank the assistant sentence
    by_text = {i["text"]: i["src"] for i in svc.store.active_items(include_history=False)}
    assert by_text["The staging deploy key is named falcon-stage-key-7."] == "U"
    assert by_text["Got it."] == "A"


def test_flush_second_turn_accumulates_without_merging_first():
    svc = MemoryService(capacity_kb=128)
    flusher = PerTurnFlushSession(svc.store)
    flusher.add_turn("Dana leads the Falcon project.")
    flusher.add_turn("Falcon uses PostgreSQL 16.")
    rec = svc.recall("Falcon database PostgreSQL")
    assert any("PostgreSQL 16" in h["text"] for h in rec["hits"]), rec
    texts = [i["text"] for i in svc.store.active_items(include_history=False)]
    assert "Dana leads the Falcon project." in texts
    assert "Falcon uses PostgreSQL 16." in texts


def test_precedence_lock_via_service_ingest():
    svc = MemoryService(capacity_kb=128)
    out = svc.ingest("Always answer in metric units, never imperial units.", src="U")
    uid = out["item_id"]
    with pytest.raises(SourceLockError):
        svc.ingest("Always answer in imperial units.", src="A", owner="assistant",
                   supersede_ids=[uid])
    with pytest.raises(SourceLockError):
        svc.ingest("Always answer in imperial units.", src="T", owner="tool",
                   supersede_ids=[uid])
    # user-rank supersede of the same item is allowed
    svc.ingest("Always answer in metric units.", src="U", supersede_ids=[uid])
    active_texts = [i["text"] for i in svc.store.active_items(include_history=False)]
    assert active_texts == ["Always answer in metric units."]
    assert svc.store.stats_counters["supersedes"] == 1
    st = svc.status()
    assert st["invariants_ok"] is True


def test_brief_and_status_and_sleep():
    svc = MemoryService(capacity_kb=128)
    svc.ingest("Falcon uses PostgreSQL 16.", src="U", entities=["falcon"])
    br = svc.brief("Which database does Falcon use?")
    assert "PostgreSQL 16" in br["as_prompt"]
    assert br["task"] == "Which database does Falcon use?"
    rep = svc.sleep()
    assert rep["invariants_ok"] is True
    st = svc.status()
    assert st["item_count"] == 1 and st["by_src"] == {"U": 1}
    assert st["pressure"] > 0
