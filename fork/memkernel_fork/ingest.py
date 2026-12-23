"""Deterministic ingestor: structured state file -> MemKernel store, zero LLM calls.

Parses a Markdown or JSON state file into discrete facts and writes each one
directly via ``MemKernelStore.write_item`` with an explicit source rank. No
LLM is constructed, imported for calling, or invoked anywhere in this path;
extraction is a pure parser (headings / bullets / key-value lines for
Markdown, an ``items`` list for JSON).

Provenance: the kernel's 28-byte ItemRec has no origin field (API gap 3 in
service.py), so provenance is recorded two ways:
- in the returned/saved manifest: per item {item_id, file, sha256 of file,
  line number (Markdown) or index (JSON), section heading, src, text};
- in the store itself, the section heading is attached as an entity
  (truncated to the kernel's 28-byte entity-name cap), so items stay grouped
  by source section under entity expansion.

Markdown grammar (deliberately small and deterministic):
- ``#`` headings set the current section (nested headings join with " > ").
- Bullet lines (``-``, ``*``, ``+``), checkbox lines (``- [x] ...``) and
  numbered lines (``1. ...``) each become one item.
- ``Key: value`` lines (key <= 60 chars) become one item.
- Other non-empty lines become one item each (paragraph lines).
- HTML comments, blank lines, and horizontal rules are skipped.
Markdown emphasis markers (``**``, ``__``, backticks) are stripped from item
text so stored facts are plain text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Optional

from memkernel.store import MemKernelStore

from .service import MemoryService, make_cpu_store

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_BULLET = re.compile(r"^\s*(?:[-*+]\s+(?:\[[ xX]\]\s+)?|\d+[.)]\s+)(.*\S)\s*$")
_KV = re.compile(r"^([A-Za-z0-9][^:]{0,60}):\s+(\S.*)$")
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


def _clean(text: str) -> str:
    text = text.replace("**", "").replace("__", "").replace("`", "")
    return re.sub(r"\s+", " ", text).strip()


def _section_entity(section: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", section.lower()).strip("-")
    return slug[:28] if slug else ""


def parse_markdown(text: str) -> list[dict[str, Any]]:
    """Parse Markdown into [{text, line, section}] in file order."""
    text = _COMMENT.sub("", text)
    out: list[dict[str, Any]] = []
    sections: list[str] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line in ("---", "***", "___"):
            continue
        m = _HEADING.match(line)
        if m:
            level = len(m.group(1))
            title = _clean(m.group(2))
            sections = sections[: level - 1] + [title]
            continue
        m = _BULLET.match(line)
        if m:
            item_text = _clean(m.group(1))
        else:
            kv = _KV.match(line)
            item_text = _clean(line) if kv else _clean(line)
        if len(item_text) < 4:
            continue
        out.append({"text": item_text, "line": lineno,
                    "section": " > ".join(sections)})
    return out


def parse_json(text: str) -> list[dict[str, Any]]:
    data = json.loads(text)
    raw_items = data["items"] if isinstance(data, dict) else data
    out = []
    for idx, it in enumerate(raw_items):
        if isinstance(it, str):
            out.append({"text": it, "line": idx, "section": "", "src": None,
                        "entities": []})
        else:
            out.append({"text": str(it["text"]), "line": idx,
                        "section": str(it.get("section", "")),
                        "src": it.get("src"), "owner": it.get("owner"),
                        "tier": it.get("tier"), "kind": it.get("kind"),
                        "entities": list(it.get("entities", []))})
    return out


def parse_state_file(path: Path) -> list[dict[str, Any]]:
    text = Path(path).read_text(encoding="utf-8")
    if Path(path).suffix.lower() == ".json":
        return parse_json(text)
    return parse_markdown(text)


def ingest_file(store: MemKernelStore, path: Path, *, src: str = "U",
                owner: str = "user", tier: str = "durable",
                section_filter: Optional[str] = None,
                limit: Optional[int] = None) -> dict[str, Any]:
    """Ingest ``path`` into ``store`` deterministically. Returns the manifest.

    Zero LLM calls: this function only calls ``store.write_item``.
    """
    path = Path(path)
    raw = path.read_bytes()
    file_sha = hashlib.sha256(raw).hexdigest()
    parsed = parse_state_file(path)
    if section_filter:
        parsed = [p for p in parsed if section_filter.lower() in p["section"].lower()]
    if limit is not None:
        parsed = parsed[: int(limit)]
    entries = []
    for p in parsed:
        entities = list(p.get("entities") or [])
        ent = _section_entity(p["section"])
        if ent and ent not in entities:
            entities.insert(0, ent)
        item_src = (p.get("src") or src).upper()
        item_id = store.write_item(
            p["text"], src=item_src, owner=p.get("owner") or owner,
            tier=p.get("tier") or tier, entities=entities[:3],
        )
        entries.append({
            "item_id": item_id, "text": p["text"], "src": item_src,
            "origin": f"{path}:{p['line']}", "line": p["line"],
            "section": p["section"],
        })
    store.verify_invariants()
    return {
        "file": str(path), "file_sha256": file_sha, "format": path.suffix.lower().lstrip("."),
        "default_src": src.upper(), "llm_calls": 0,
        "n_items": len(entries), "items": entries,
    }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="memkernel_fork.ingest",
                                 description="Deterministic (zero-LLM) state-file ingestor")
    ap.add_argument("file", help="Markdown or JSON state file")
    ap.add_argument("--db", default=None, help="store .npz path (loaded if it exists, saved after)")
    ap.add_argument("--manifest", default=None, help="write provenance manifest JSON here")
    ap.add_argument("--src", default="U", choices=["U", "T", "A"], help="default source rank")
    ap.add_argument("--owner", default="user")
    ap.add_argument("--tier", default="durable")
    ap.add_argument("--capacity-kb", type=int, default=512)
    ap.add_argument("--section", default=None, help="only items under sections containing this text")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)

    svc: Optional[MemoryService] = None
    if args.db and Path(args.db).exists():
        store = MemKernelStore.from_file(
            args.db, *(_cpu_stack()), )
        svc = MemoryService(store=store)
    else:
        svc = MemoryService(capacity_kb=args.capacity_kb)
    manifest = ingest_file(svc.store, Path(args.file), src=args.src, owner=args.owner,
                           tier=args.tier, section_filter=args.section, limit=args.limit)
    if args.db:
        Path(args.db).parent.mkdir(parents=True, exist_ok=True)
        svc.save(args.db)
    if args.manifest:
        Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
        Path(args.manifest).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"n_items": manifest["n_items"], "file": manifest["file"],
                      "file_sha256": manifest["file_sha256"], "llm_calls": 0,
                      "status": svc.status()}, indent=2))
    return 0


def _cpu_stack():
    from memkernel.config import RetrievalConfig
    from memkernel.embed import build_retrieval_stack
    tok, emb, rr = build_retrieval_stack(RetrievalConfig(backend="cpu_hash"), lazy=True)
    return tok, emb, rr


if __name__ == "__main__":
    raise SystemExit(main())
