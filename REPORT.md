# MemKernel Fork — Milestone 1 Report

Date: 2026-12-23
Item: aibox optimization program, item 20 (MemKernel fork build-out), milestone 1.
Base: MemKernel v1.0.0, pinned commit 6a2cb54a17871b983cef55abd5d460ded7db4325.
Native core: unmodified, from the prebuilt v1.0.0 CPU wheel. Python layer only; no C++ work.
Baseline commit in this repo: `7311140` (pristine clone, fresh git history).

## What was built

All new code lives in `fork/memkernel_fork/` (kept off the repo root so the
upstream source tree `memkernel/` never shadows the installed wheel on
`sys.path`; tests enforce this, see `tests_fork/conftest.py`).

### 1. MCP server — `fork/memkernel_fork/mcp_server.py`
Stdio MCP server implementing the JSON-RPC handshake (`initialize`,
`notifications/initialized`, `ping`, `tools/list`, `tools/call`) directly on
stdlib + memkernel — no extra package to install on the box. Protocol version
is negotiated by echoing the client's requested version. One process owns one
store. Tools:

| Tool | Backed by |
|---|---|
| `recall` | `MemoryService.recall` → `Store.read()` + lexical fallback |
| `ingest` | `MemoryService.ingest` → `Store.write_item()` / `supersede_items()`, explicit source rank |
| `brief` | `MemoryService.brief` (profile + recall, `SubagentBrief`-shaped) |
| `sleep` | `MemoryService.sleep` → `NightlyConsolidator.sleep()` |
| `status` | item counts (active/history/by src), pressure, usage, invariants check |
| `flush_turn` | `PerTurnFlushSession.add_turn` (deliverable 2, exposed so the headline behavior is provable through the MCP surface itself) |

Errors from the kernel surface unchanged as MCP tool errors
(`isError: true`, e.g. `SourceLockError: source lock blocked: ...`).

Run: `PYTHONPATH=fork python -m memkernel_fork.mcp_server [--capacity-kb 128] [--db store.npz]`

### 2. Per-turn flush session wrapper — `fork/memkernel_fork/flush.py`
`PerTurnFlushSession.add_turn(user, assistant=...)` drives the existing
`MicroBatchUpdater.process()` synchronously with a batch of exactly one turn.
The native updater writes each extracted fact as its own item, transactionally:
no merging into a summary item, no deferral to sleep. A fact flushed in turn 1
is recallable in turn 2 of the same live session (proven by tests below).

Seam, documented in the module: the session's native async queue is what
defers extraction upstream, so the wrapper schedules the *same* updater from
Python per turn instead of enqueueing. Updater, strict schema, provenance
checks, and the source-rank lock are all upstream native code; only the
scheduling changes.

Extraction backend is injectable. The default is a deterministic scripted
`MockLLMBackend` handler that returns one verbatim ADD op per sentence of the
turn (user sentences src=U, assistant sentences src=A), so upstream's
hard-literal provenance check passes on real literals. This is a plumbing
proof per the milestone rules; live-LLM extraction quality is a later
milestone and the backend swaps in unchanged (`llm=...`).

### 3. Deterministic ingestor — `fork/memkernel_fork/ingest.py`
`ingest_file(store, path, src=..., section_filter=..., limit=...)` + CLI
(`python -m memkernel_fork.ingest`). Parses Markdown (headings → section path;
bullets/checkboxes/numbered/KV/paragraph lines → one item each) or JSON
(`{"items": [...]}` or a list, per-item src/owner/tier/entities honored) and
writes each item via `write_item` with an explicit source rank. **Zero LLM
calls** — no LLM object is constructed in this path; the manifest records
`llm_calls: 0`.

Provenance: per item the manifest records `{item_id, origin: "file:line",
section, src, text}` plus the file's SHA-256; the section slug is also
attached in-store as an entity (28-byte cap) so items stay grouped under
entity expansion.

Demo (real file): `~/workspace/aibox-optimization-program/STATE.md`, section
"Phase 0", src=U, 512 KB store → **7 items**, invariants clean, store saved to
`demo/state_demo.npz`, manifest at `demo/state_demo.manifest.json`
(file SHA-256 `d94e8736ccf70127…`). Reloading the saved store and recalling
"uncensored-smart eval refusals coherence" returns the correct Phase 0 items
through the kernel `read` channel itself.

### 4. Service layer — `fork/memkernel_fork/service.py`
`MemoryService` is the shared core under the MCP server and the tests:
recall / ingest / brief / sleep / status / save / load over one
`MemKernelStore`, built on the deterministic CPU stack
(`cpu_hash`: CharTokenizer + HashEmbedder + LexReranker — upstream's own
CI stack, no GGUF, no GPU, no network).

## Test results

Fork tests (`tests_fork/`, 9 tests): **9 passed** on this VM and **9 passed**
on the aibox (own venv `~/mkfork-test/venv`, wheel installed there; CPU-only,
no production service touched, smoke dir `~/intake-memkernel` untouched).

- `test_mcp_server.py` (subprocess, real stdio handshake): initialize +
  tools/list OK; every tool called; **turn-1 `flush_turn` facts (2 separate
  items, no merged summary) recalled in turn 2 through the `recall` tool in
  the same live server process**; assistant-rank `ingest` with
  `supersede_ids` against a user-rank item returns `SourceLockError` as a
  tool error and the user fact survives; `sleep` returns a report with
  invariants clean; final status count = 4 items as expected.
- `test_flush_and_service.py` (4 tests): per-turn flush atomicity/separation
  and turn-2 recall in-process; second turn accumulates without merging;
  precedence lock via service ingest for both A and T ranks, U supersede
  allowed; brief/status/sleep.
- `test_ingest.py` (4 tests): Markdown parsing (sections, line numbers),
  zero-LLM manifest + provenance, ingested U facts protected by the lock,
  JSON per-item src, section filter.

Shipped suite baseline (box, tests copied out of the source tree and run
against the wheel, same method as Dec 22): **67 passed / 3 failed / 3
skipped** — identical to the Dec 22 baseline, with the same three
characterized HEAD-vs-wheel drift failures and no others:
1. `test_llama_backend.py::test_no_pytorch_import_in_memkernel_embed` (test-layout artifact)
2. `test_ops.py::test_sleep_style_uses_256_max_tokens` (`assert 96 == 256`)
3. `test_ops.py::test_spoken_chinese_numeral_provenance_equivalence`

No deviation. (The fork adds files only; the upstream `memkernel/` package is
byte-identical to the pristine clone, so regression was impossible by
construction — the run confirms it empirically anyway.)

### Run the fork tests
```
python3 -m venv .venv
.venv/bin/pip install "https://github.com/flufy3d/MemKernel/releases/download/v1.0.0/memkernel-1.0.0-cp312-cp312-linux_x86_64.whl" pytest
cd /tmp && /path/to/memkernel-fork/.venv/bin/python -m pytest /path/to/memkernel-fork/tests_fork -q
```

## API gaps found

1. **`build_subagent_brief` cannot adopt an external store.**
   `MemKernelSession` constructs its own store internally; there is no way to
   build a brief over a store you already own. `brief` here re-implements it
   from the same primitives (`build_profile_sections` + `read`) with the same
   output shape. Fork fix (later, small): a session constructor/factory that
   accepts an existing store.
2. **`read()` under-returns at small scale** (Dec 22 smoke weakness 1,
   re-confirmed as a design input here). `MemoryService.recall` merges read()
   hits with a deterministic lexical scan over `active_items()` and tags each
   hit with its channel (`read` vs `lexical_fallback`); the profile block is
   returned separately. In the fork tests the read channel carried most
   queries, but the fallback is what guarantees the turn-2 recall contract
   independent of gate tuning. Root-cause work (gate thresholds, embedding
   width) is milestone 2+ / C++ territory.
3. **No per-item provenance field.** The 28-byte ItemRec has no origin slot,
   so the ingestor's provenance lives in an external manifest (+ section
   entity in-store). A real fix needs a layout change (C++, deferred below).
4. **`supersede_items` slot behavior is underdocumented.** A supersede can
   reuse the target's item id and does not always materialize a separate
   history item (`supersedes` counter increments while `archived_history`
   stays 0 in the single-item case). Callers must not treat item_id as a
   stable identity across a supersede, nor assume a history item exists.
   Recorded here; tests assert observable text state, not ids.
5. **Sleep max-tokens drift** (already characterized Dec 22): HEAD tests
   expect 256, the v1.0.0 wheel produces 96 for `sleep_style`. Still open
   upstream; the fork's default sleep path uses `update_style_focus=False`
   and an empty-ops scripted backend, so milestone 1 does not depend on it.

## Milestone 2 — ordered next steps

1. **Host embed-seat integration (headline).** Point the retrieval stack at
   the aibox's existing embed/rerank seats (`openai_api` backend or the
   llama.cpp GGUFs at `~/models/rag/` on CPU) instead of the `cpu_hash`
   stack, and re-run the fork tests + a recall-quality probe against it.
   **Needs a clear-card window**: per the Dec 22 Phase 0 record, the box's
   embed/rerank seats cannot load while a big chat seat is resident (KV OOM;
   presets pin ngl 99 and the router fit aborts instead of evicting). Do not
   attempt this while a chat seat is loaded; schedule it for a window where
   the card can be cleared, and keep the `cpu_hash` path as the fallback.
2. **Live-LLM extraction quality pass.** Swap the flush wrapper's scripted
   backend for a real local seat (via the router, in a clear window or
   against an already-resident small seat with Darek's go-ahead) and measure
   extraction precision/recall per turn vs the scripted baseline; keep
   provenance rejection counts as the guard metric.
3. **Brief via a real session.** Close API gap 1 by adopting a store into
   `MemKernelSession` (Python-level factory if the native session allows, or
   drive brief from a session-owned store end to end) and diff its output
   against this milestone's re-implementation.
4. **Recall root-cause at small scale.** Tune `tau_gate`/`tau_rel` per
   store size and measure how often the lexical fallback is still needed;
   target: read channel alone satisfies the turn-2 recall contract.
5. **Persistence hardening for the MCP server.** Optional `--db` load exists;
   add save-on-write (or save-on-sleep) so a long-lived server process does
   not lose its store on restart, plus a two-process handoff test.

Deferred, with reasons:
- **Embedding width (128-dim int8 → configurable width / fp16 index): C++**
  — the packed layout math lives in `mk_store.hpp`; it cannot be changed
  from the Python layer without forking the native build.
- **Journal/WAL persistence (append-only journal + snapshot): C++** — save/
  load serializes whole-store `.npz` in `mk_npz.cpp`; crash-atomic journaling
  has to live in the native store, not in a Python wrapper, to be trustworthy.

## Milestone 2 (Dec 23, 2026): embed seat + live-LLM extraction

- Embed seat: `make_embed_store()` in fork/memkernel_fork/service.py wires the
  box's Qwen3-Embedding-0.6B seat through MemKernel's openai_api retrieval
  backend (capacity_kb / embed_dim parameters match the shipped config shape).
  Recall probe (fork/memkernel_fork/probe_recall.py; 24-item corpus with
  near-neighbor distractors, 10 gold queries) against a private embed server
  on the box: embed seat hit@8 9/10, mean gold rank 1.78, vs the shipped
  cpu_hash baseline 10/10 at mean rank 2.0. Integration works; at toy scale
  the embedder does not beat the hash baseline on hit rate but ranks gold
  items better. One embed miss: the GPU/VRAM question (gold: the 1070 Ti
  item).
- Live-LLM extraction: PerTurnFlushSession driven by the shipped
  OpenAICompatibleClient against a local Ornith-1.5-9B server, fixed 6-turn
  conversation carrying 14 ground-truth facts. Scripted baseline arm: recall
  1.0 (14/14), precision 0.556 (stores all 18 scripted items), parse_ok all,
  0 fabricated rejected, 0 lock blocked. Live arm: recall 0.9286 (13/14;
  missed "never use em dashes", a style rule the model treated as an
  instruction, not a fact), precision 0.875 (8 items stored), parse_ok all,
  0 fabricated rejected, 0 lock blocked. Recorded on the box as
  cfg=phase2-item20-m2-extraction in ~/logs/battery/results.jsonl.
- Tests: fork suite 11/11 on VM and box; shipped suite baseline unchanged
  (67 passed / 3 failed / 3 skipped, tests copied out of tree, run against
  the wheel, same method as milestone 1).
