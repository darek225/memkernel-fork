"""Recall-quality probe (milestone 2): cpu_hash vs embed-seat retrieval.

Builds a MemoryService over a fixed 24-item corpus of realistic memory facts
(with deliberate near-neighbor distractors), then runs 10 queries whose gold
item is known. Reports, per query, the gold item's rank in recall() hits and
which channel surfaced it (``read`` vs ``lexical_fallback``), plus aggregate
hit@8 / mean-rank / read-channel share per backend.

Usage:
    python -m memkernel_fork.probe_recall                 # cpu_hash only
    python -m memkernel_fork.probe_recall --embed-url http://127.0.0.1:19095/v1 \
        [--embed-model Qwen3-Embedding-0.6B-Q8_0]

The embed run needs a live OpenAI-compatible embeddings seat (on the aibox:
a llama-server running the Qwen3-Embedding GGUF with --embedding, in a
clear-card window). Without --embed-url the probe is CPU-only.
"""
from __future__ import annotations

import argparse
import json

from .service import MemoryService, make_cpu_store, make_embed_store

CORPUS = [
    "Darek's project Voltcraft is a 2D power-plant engineering game built in Godot with a C++ cellular simulation.",
    "The aibox runs a GTX 1070 Ti with 8 GB of VRAM and a Ryzen 7 1700X.",
    "The smart seat on the aibox is Qwen4-35B-A3B quantized as UD-Q4_K_M.",
    "Darek prefers terse technical reports with no preamble and no em dashes.",
    "The Create AI Agents Championship submission deadline is January 4, 2027.",
    "The Hiscox policy P106.242.359.1 can only be cancelled by the policyholder John Gazzola.",
    "Andola is closing out after December 2026; QuickBooks stays until taxes are filed.",
    "The fast seat on the aibox is Ornith-1.5-9B with an MTP draft head.",
    "Serena is the semantic code-retrieval MCP server wired into Codex on the aibox.",
    "MemKernel stores facts as items with source ranks U, T, A and a precedence lock.",
    "The DP4A forward-port targets llama.cpp base 8fc9d4a for Pascal sm_61.",
    "RAM on the aibox is 32 GB of mixed DDR4 running at 2800 MT/s.",
    "The 5700 XT is an RDNA1 card with 8 GB of GDDR6 at 448 GB/s.",
    "Darek lives in Matthews, North Carolina and his timezone is America/New_York.",
    "The poker bot is judged on pooled profit per 100 hands over at least 1000 hands.",
    "Experiment 13 launched on December 22 with a river pressure change.",
    "SubBoard's Managed plan costs $149 per month and the BYOK plan costs $39 per month.",
    "The SheerID Google AI Pro claim deadline is December 31, 2026.",
    "Bookvera pricing is Managed $149 per month, BYOK $39, with no free trial.",
    "The estate-sale LLC partners are Darek, Aaron, and Carter.",
    "The router seat is Qwen3.5-4B and decides which seat answers a request.",
    "Prompt caching on the smart seat cut a repeated 18k-token prefix from 78 seconds to 4.3 seconds.",
    "The -cmoe dynamic expert cache improved short-context decode by about 12 percent.",
    "Darek's dad Mikael has a GMKtec EVO-X5 Pro with a Ryzen AI Max+ 395.",
]

QUERIES = [
    ("which graphics card is in the aibox and how much memory does it have", 1),
    ("what model is the smart seat and what quantization does it use", 2),
    ("how does Darek want reports written", 3),
    ("when is the championship submission due", 4),
    ("who can cancel the Hiscox insurance policy", 5),
    ("how much does SubBoard charge per month", 16),
    ("what is Serena used for", 8),
    ("how fast is the memory on the 5700 XT", 12),
    ("what did the expert cache do to decode speed", 22),
    ("who are the estate sale partners", 19),
]


def run_probe(service: MemoryService) -> dict:
    """Ingest the corpus into the service's store and score the queries."""
    ids = []
    for text in CORPUS:
        ids.append(service.ingest(text, src="U")["item_id"])
    rows = []
    for query, gold_idx in QUERIES:
        gold_id = ids[gold_idx]
        rec = service.recall(query, max_items=8)
        rank, channel = None, None
        for i, h in enumerate(rec["hits"]):
            if h["item_id"] == gold_id:
                rank, channel = i + 1, h["channel"]
                break
        rows.append({"query": query, "gold_idx": gold_idx, "gold_id": gold_id,
                     "rank": rank, "channel": channel, "n_hits": rec["n_hits"],
                     "n_read_hits": rec["n_read_hits"]})
    hit = sum(1 for r in rows if r["rank"] is not None)
    read_gold = sum(1 for r in rows if r["channel"] == "read")
    ranks = [r["rank"] for r in rows if r["rank"] is not None]
    return {"rows": rows, "hit_at_8": hit, "n_queries": len(rows),
            "mean_rank": round(sum(ranks) / len(ranks), 2) if ranks else None,
            "gold_via_read_channel": read_gold}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed-url", default=None)
    ap.add_argument("--embed-model", default="Qwen3-Embedding-0.6B-Q8_0")
    ap.add_argument("--capacity-kb", type=int, default=512)
    args = ap.parse_args()
    out = {}
    out["cpu_hash"] = run_probe(MemoryService(make_cpu_store(args.capacity_kb)))
    if args.embed_url:
        store = make_embed_store(args.embed_url, model=args.embed_model,
                                 capacity_kb=args.capacity_kb)
        out["embed_seat"] = run_probe(MemoryService(store))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
