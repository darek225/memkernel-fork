"""PerTurnFlushSession: per-turn, atomic, non-merging fact extraction.

Upstream behavior (measured Dec 22): ``MemKernelSession`` extraction is
deferred to sleep/end-of-session and merges a whole session's facts into one
summary item; nothing is recallable mid-session.

This wrapper fixes that at the Python level, reusing the existing machinery:
after each chat turn it drives ``MicroBatchUpdater.process()`` with a batch of
exactly that one turn. The native updater writes each extracted fact as its
own item (separate ADD ops -> separate item ids, transactionally), so a fact
stated in turn 1 is in the store, and recallable, before turn 2 starts.

Seam (documented, deliberate): the wrapper drives the updater synchronously
from Python instead of enqueueing onto the session's native async queue,
because the native session queue is exactly what defers extraction to sleep.
The updater, its strict JSON schema, provenance checks, and source-rank lock
are all upstream native code; only the scheduling changes.

Extraction backend: any object with the MockLLMBackend interface. With no
backend supplied, a deterministic *scripted* backend is installed: it splits
the turn's user/assistant text into sentences and returns one ADD op per
sentence, verbatim (so upstream's hard-literal provenance check passes on
real literals). That is a plumbing proof, not extraction quality; a live LLM
backend can be injected unchanged (``llm=...``) in a later milestone.
"""
from __future__ import annotations

import re
from typing import Any, Optional

from memkernel.config import OpsConfig
from memkernel.llm import MockLLMBackend
from memkernel.ops import MicroBatchUpdater, Turn
from memkernel.store import MemKernelStore

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_SPLIT.split((text or "").strip())]
    return [p for p in parts if len(p) >= 4]


class _ScriptedSentenceExtractor:
    """Builds the MockLLMBackend handler for the default scripted mode.

    The handler is called by the native updater mid-``process()``; it reads
    the pending turn stashed on the owning PerTurnFlushSession and returns one
    verbatim ADD op per sentence. User sentences are src=U; assistant
    sentences are src=A (so the precedence lock ranks them correctly).
    """

    def __init__(self, owner: "PerTurnFlushSession"):
        self._owner = owner

    def handler(self, msgs, kw):  # signature per MockLLMBackend handler contract
        turn = self._owner._pending_turn
        ops = []
        for s in split_sentences(turn.user if turn else ""):
            ops.append({
                "op": "ADD", "target_ids": [], "src": "U", "owner": "user",
                "tier": "durable", "entities": [], "fact": s, "turn_indices": [0],
            })
        for s in split_sentences(turn.assistant if turn else ""):
            ops.append({
                "op": "ADD", "target_ids": [], "src": "A", "owner": "assistant",
                "tier": "durable", "entities": [], "fact": s, "turn_indices": [0],
            })
        return {"ops": ops}


class PerTurnFlushSession:
    """Wrap a store; flush every turn's facts into it immediately, atomically."""

    def __init__(self, store: MemKernelStore, *, llm=None,
                 ops_cfg: Optional[OpsConfig] = None, day: int = 1,
                 session_id: str = "per-turn-flush"):
        self.store = store
        self.day = int(day)
        self.session_id = session_id
        self.turn_counter = 0
        self._pending_turn: Optional[Turn] = None
        cfg = ops_cfg or OpsConfig(provenance_fallback_episodic=False)
        if llm is None:
            self.scripted = True
            llm = MockLLMBackend(handler=_ScriptedSentenceExtractor(self).handler)
        else:
            self.scripted = False
        self.llm = llm
        self.updater = MicroBatchUpdater(llm, cfg)
        self.history: list[dict[str, Any]] = []

    def add_turn(self, user: str, *, assistant: str = "", tool: str = "",
                 day: Optional[int] = None) -> dict[str, Any]:
        """Extract and write this turn's facts NOW, as separate items.

        Returns the updater report plus the written items' ids and texts.
        After this call returns, the facts are live in the store: a recall in
        the very next turn sees them.
        """
        if day is not None:
            self.day = int(day)
        self.turn_counter += 1
        turn = Turn(day=self.day, user=user or "", assistant=assistant or "",
                    tool=tool or "", ref=self.turn_counter)
        before = {i["item_id"] for i in self.store.active_items(include_history=True)}
        self._pending_turn = turn
        try:
            res = self.updater.process(self.store, [turn], session_id=self.session_id)
        finally:
            self._pending_turn = None
        after = self.store.active_items(include_history=True)
        new_items = [i for i in after if i["item_id"] not in before]
        report = {
            "turn": self.turn_counter,
            "day": self.day,
            "item_ids": [i["item_id"] for i in new_items],
            "items": [{"item_id": i["item_id"], "text": i["text"], "src": i["src"]}
                      for i in new_items],
            "n_ops": res["n_ops"],
            "per_turn_ids": res["per_turn_ids"],
            "fabricated_rejected": res["fabricated_rejected"],
            "lock_blocked": res["lock_blocked"],
            "parse_ok": res["parse_ok"],
            "scripted_extraction": self.scripted,
        }
        self.history.append(report)
        return report
