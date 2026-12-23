"""MemoryService: the fork's integration surface over the MemKernel Python API.

Thin layer over existing upstream APIs only:

- recall   -> MemKernelStore.read() (+ a documented lexical fallback, see below)
- ingest   -> MemKernelStore.write_item() / MemKernelStore.supersede_items()
- brief    -> profile sections + recall, shaped like session.SubagentBrief
- sleep    -> ops.NightlyConsolidator.sleep()
- status   -> MemKernelStore.active_items() / usage_report() / verify_invariants()

API gaps found while building this (also in REPORT.md):

1. ``MemKernelSession.build_subagent_brief`` cannot be used on an externally
   owned store: a session constructs its own store internally and there is no
   constructor/factory that adopts an existing ``MemKernelStore``. ``brief``
   here is therefore re-implemented from the same primitives the session uses
   (``build_profile_sections`` + ``read``), producing the same fields as
   ``SubagentBrief`` (task / system_constraints / recalled_context /
   recalled_items / trace).
2. ``Store.read()`` at small store scale frequently returns zero hits even for
   facts that are present verbatim (measured in the Dec 22 smoke: 0 hits for
   2 of 5 direct questions on a 13-item store). ``recall`` therefore merges
   read() hits with a deterministic lexical scan over ``active_items()`` and
   tags every hit with the channel that produced it (``read`` vs
   ``lexical_fallback``), so callers can see which path carried the answer.
   The profile block is returned separately, untagged-merged, for the same
   reason: in the smoke it, not read(), carried most answers.
3. There is no per-item provenance field in the store (no origin/line slot in
   the 28-byte ItemRec). Provenance for ingested items is kept in an external
   manifest produced by the ingestor (see ingest.py).
"""
from __future__ import annotations

import re
from typing import Any, Optional, Sequence

from memkernel import common as C
from memkernel.config import OpsConfig, StoreConfig
from memkernel.embed import CharTokenizer, HashEmbedder, LexReranker, build_retrieval_stack
from memkernel.config import RetrievalConfig
from memkernel.llm import MockLLMBackend
from memkernel.ops import NightlyConsolidator
from memkernel.store import MemKernelStore

_SRC_RANK = {"U": 3, "T": 2, "A": 1}


def make_cpu_store(capacity_kb: int = 128) -> MemKernelStore:
    """Deterministic pure-CPU store (CharTokenizer + HashEmbedder + LexReranker).

    This is upstream's own CI/test stack (``cpu_hash`` retrieval backend); it
    needs no GGUF models, no GPU, and no network.
    """
    tok, emb, rr = build_retrieval_stack(
        RetrievalConfig(backend="cpu_hash", rerank_enabled=True), lazy=True
    )
    return MemKernelStore(tok, emb, rr, config=StoreConfig(capacity_kb=int(capacity_kb)))


def make_embed_store(base_url: str, model: str = "Qwen3-Embedding-0.6B-Q8_0",
                     capacity_kb: int = 128, embed_dim: int = 128) -> MemKernelStore:
    """Store backed by an OpenAI-compatible embeddings seat (milestone 2).

    ``base_url`` is the seat's API root (e.g. ``http://127.0.0.1:19095/v1``
    for a llama-server running the Qwen3-Embedding GGUF with ``--embedding`` -
    the aibox embed seat). Upstream's ``openai_api`` retrieval stack pairs the
    seat embedder (vectors truncated + renormalized to the kernel's
    ``embed_dim`` layout) with a CharTokenizer and the lexical reranker; the
    kernel store itself is unchanged, so every milestone-1 behavior (per-turn
    flush, precedence lock, MCP surface) carries over by construction.
    """
    tok, emb, rr = build_retrieval_stack(
        RetrievalConfig(backend="openai_api", embed_api_base_url=base_url,
                        embed_api_model=model, embed_dim=int(embed_dim),
                        rerank_enabled=True), lazy=True
    )
    return MemKernelStore(tok, emb, rr, config=StoreConfig(capacity_kb=int(capacity_kb)))


def _words(text: str) -> set[str]:
    return {w for w in re.split(r"[^a-z0-9]+", C.norm_key(text)) if len(w) >= 3}


class MemoryService:
    """Stateful service wrapping one MemKernelStore. One instance = one store."""

    def __init__(self, store: Optional[MemKernelStore] = None, *, capacity_kb: int = 128,
                 sleep_llm=None, ops_cfg: Optional[OpsConfig] = None):
        self.store = store if store is not None else make_cpu_store(capacity_kb)
        self.ops_cfg = ops_cfg or OpsConfig(update_style_focus=False)
        # Sleep needs an LLM object for the native consolidator. Default is a
        # deterministic MockLLMBackend whose scripted handler returns an empty
        # ops list (plumbing proof; live-LLM consolidation quality is a later
        # milestone). Callers may inject a real backend via sleep_llm.
        self._sleep_llm = sleep_llm if sleep_llm is not None else MockLLMBackend(
            handler=lambda msgs, kw: {"ops": []}
            if kw.get("schema_name") == "memkernel_sleep_ops" else ""
        )
        self.sleeper = NightlyConsolidator(self._sleep_llm, self.ops_cfg)

    # ------------------------------------------------------------------ recall
    def recall(self, query: str, *, max_items: int = 8) -> dict[str, Any]:
        """Recall for ``query``: store.read() hits merged with lexical fallback.

        Every hit is tagged with ``channel``: ``read`` (the kernel's gated
        retrieval path) or ``lexical_fallback`` (deterministic word-overlap
        scan over active items, added because read() under-returns at small
        scale). History (superseded) items are excluded from the fallback.
        """
        hits: list[dict[str, Any]] = []
        seen: set[int] = set()
        raw_hits, trace = self.store.read(query, return_trace=True, max_items=int(max_items))
        for h in raw_hits:
            seen.add(h.item_id)
            hits.append({
                "item_id": h.item_id, "text": h.text, "src": h.src.name,
                "owner": h.owner.name.lower(), "tier": h.tier.name.lower(),
                "day": h.day, "rerank_score": round(float(h.rerank_score), 4),
                "dense_score": round(float(h.dense_score), 4),
                "sparse_score": round(float(h.sparse_score), 4),
                "entities": list(h.entities), "is_history": bool(h.is_history),
                "channel": "read",
            })
        if len(hits) < int(max_items):
            qw = _words(query)
            scored: list[tuple[float, dict[str, Any]]] = []
            for it in self.store.active_items(include_history=False):
                if it["item_id"] in seen:
                    continue
                iw = _words(it["text"])
                if not qw or not iw:
                    continue
                overlap = len(qw & iw) / max(1, min(len(qw), len(iw)))
                if overlap > 0:
                    scored.append((overlap, it))
            scored.sort(key=lambda p: (-p[0], p[1]["item_id"]))
            for overlap, it in scored[: int(max_items) - len(hits)]:
                hits.append({
                    "item_id": it["item_id"], "text": it["text"], "src": it["src"],
                    "owner": it["owner"], "tier": it["tier"], "day": it["day"],
                    "rerank_score": None, "lexical_overlap": round(float(overlap), 4),
                    "entities": it["entities"], "is_history": False,
                    "channel": "lexical_fallback",
                })
        profile = self.store.build_profile_sections()
        return {
            "query": query,
            "hits": hits,
            "n_hits": len(hits),
            "n_read_hits": sum(1 for h in hits if h["channel"] == "read"),
            "profile": profile,
            "trace": {"n_candidates": trace["n_candidates"], "tau_rel": trace["tau_rel"]},
        }

    # ------------------------------------------------------------------ ingest
    def ingest(self, text: str, *, src: str = "U", owner: str = "user",
               tier: str = "durable", kind: str = "FACT",
               entities: Sequence[str] = (),
               supersede_ids: Optional[Sequence[int]] = None) -> dict[str, Any]:
        """Direct item write with explicit source rank.

        With ``supersede_ids`` this routes through ``supersede_items``, so the
        kernel's source-rank precedence lock applies end to end: an
        assistant-rank (A) attempt to supersede a user-rank (U) item raises
        ``SourceLockError`` from the native store, which callers (and the MCP
        layer) surface unchanged.
        """
        from memkernel.store import ItemKind

        if supersede_ids:
            item_id = self.store.supersede_items(
                [int(i) for i in supersede_ids], text,
                src=src, owner=owner, tier=tier,
                entities=list(entities), kind=ItemKind[kind],
            )
            return {"item_id": item_id, "superseded_ids": [int(i) for i in supersede_ids],
                    "src": src.upper(), "text": text}
        item_id = self.store.write_item(
            text, src=src, owner=owner, tier=tier,
            entities=list(entities), kind=ItemKind[kind],
        )
        return {"item_id": item_id, "superseded_ids": [], "src": src.upper(), "text": text}

    # ------------------------------------------------------------------- brief
    def brief(self, task: str, *, max_recalled: int = 8,
              include_profile: bool = True) -> dict[str, Any]:
        """Subagent brief over this store (see API gap 1 in the module docstring).

        Mirrors ``SubagentBrief``: system_constraints carries the profile
        block, recalled_context is the formatted recall block, and
        ``as_prompt`` is the exact concatenation a subagent would receive.
        """
        rec = self.recall(task, max_items=int(max_recalled))
        constraints = ""
        if include_profile:
            prof = rec["profile"]
            lines: list[str] = []
            if prof.get("style_focus"):
                lines.append(f"Style: {prof['style_focus']}")
            for t in prof.get("user_core", []):
                lines.append(f"- [src=U] {t}")
            for t in prof.get("assistant_identity", []):
                lines.append(f"- [src=A] {t}")
            constraints = ("<profile>\n" + "\n".join(lines) + "\n</profile>") if lines else ""
        recalled_block = ""
        if rec["hits"]:
            rl = [f"- [src={h['src']}, day={h['day']}] {h['text']}" for h in rec["hits"]]
            recalled_block = "<recalled_memory>\n" + "\n".join(rl) + "\n</recalled_memory>"
        blocks = [b for b in (constraints, recalled_block) if b]
        blocks.append(f"<task>\n{task}\n</task>")
        return {
            "task": task,
            "system_constraints": constraints,
            "recalled_context": recalled_block,
            "recalled_items": rec["hits"],
            "trace": rec["trace"],
            "as_prompt": "\n\n".join(blocks),
        }

    # ------------------------------------------------------------------- sleep
    def sleep(self, *, day: Optional[int] = None) -> dict[str, Any]:
        """Trigger consolidation (NightlyConsolidator) and report the outcome."""
        before = len(self.store.active_items(include_history=True))
        report = self.sleeper.sleep(self.store, day=day)
        self.store.verify_invariants()
        after = len(self.store.active_items(include_history=True))
        return {"sleep_report": report, "items_before": before, "items_after": after,
                "invariants_ok": True}

    # ------------------------------------------------------------------ status
    def status(self) -> dict[str, Any]:
        items = self.store.active_items(include_history=True)
        active = [i for i in items if not i["is_history"]]
        invariants_ok = True
        invariants_error = ""
        try:
            self.store.verify_invariants()
        except Exception as exc:  # InvariantError from the native store
            invariants_ok = False
            invariants_error = f"{type(exc).__name__}: {exc}"
        by_src: dict[str, int] = {}
        for i in active:
            by_src[i["src"]] = by_src.get(i["src"], 0) + 1
        return {
            "item_count": len(active),
            "history_count": len(items) - len(active),
            "total_count": len(items),
            "by_src": by_src,
            "pressure": round(float(self.store.pressure()), 6),
            "usage": self.store.usage_report(),
            "invariants_ok": invariants_ok,
            "invariants_error": invariants_error,
            "day": self.store.cur_day,
        }

    # ------------------------------------------------------------- persistence
    def save(self, path: str) -> None:
        self.store.save(path)

    def load(self, path: str) -> None:
        self.store.load(path)
