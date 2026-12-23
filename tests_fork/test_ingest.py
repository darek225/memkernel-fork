"""Deterministic ingestor: zero LLM calls, provenance, precedence interplay."""
from __future__ import annotations

import json

import pytest
from memkernel.store import SourceLockError

from memkernel_fork.ingest import ingest_file, parse_markdown
from memkernel_fork.service import MemoryService

MD = """# Project Falcon

## Decisions
- Falcon uses PostgreSQL 16.
- Sprint planning runs every Monday at 11 AM.

## People
- Dana leads the Falcon project.
"""


def test_parse_markdown_sections():
    items = parse_markdown(MD)
    assert len(items) == 3
    assert items[0]["section"] == "Project Falcon > Decisions"
    assert items[0]["line"] == 4
    assert items[2]["section"] == "Project Falcon > People"


def test_ingest_markdown_zero_llm_with_provenance(tmp_path):
    p = tmp_path / "state.md"
    p.write_text(MD, encoding="utf-8")
    svc = MemoryService(capacity_kb=128)
    manifest = ingest_file(svc.store, p, src="U")
    assert manifest["llm_calls"] == 0
    assert manifest["n_items"] == 3
    assert len(manifest["file_sha256"]) == 64
    for entry in manifest["items"]:
        assert entry["origin"].startswith(str(p) + ":")
        assert entry["src"] == "U"
    rec = svc.recall("Falcon PostgreSQL database")
    assert any("PostgreSQL 16" in h["text"] for h in rec["hits"]), rec
    # ingested user-rank facts are protected by the precedence lock
    first_id = manifest["items"][0]["item_id"]
    with pytest.raises(SourceLockError):
        svc.ingest("Falcon uses MySQL 8.", src="A", owner="assistant",
                   supersede_ids=[first_id])


def test_ingest_json_with_per_item_src(tmp_path):
    p = tmp_path / "state.json"
    p.write_text(json.dumps({"items": [
        {"text": "The deploy window opens at 02:00 UTC.", "src": "U"},
        {"text": "CI reported build 4821 green.", "src": "T", "owner": "tool"},
        "A plain string item.",
    ]}), encoding="utf-8")
    svc = MemoryService(capacity_kb=128)
    manifest = ingest_file(svc.store, p)
    assert manifest["n_items"] == 3
    srcs = {e["text"]: e["src"] for e in manifest["items"]}
    assert srcs["CI reported build 4821 green."] == "T"
    st = svc.status()
    assert st["by_src"] == {"U": 2, "T": 1}
    assert st["invariants_ok"] is True


def test_ingest_section_filter(tmp_path):
    p = tmp_path / "state.md"
    p.write_text(MD, encoding="utf-8")
    svc = MemoryService(capacity_kb=128)
    manifest = ingest_file(svc.store, p, section_filter="People")
    assert manifest["n_items"] == 1
    assert manifest["items"][0]["text"] == "Dana leads the Falcon project."
