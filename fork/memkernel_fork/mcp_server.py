"""MCP server (stdio transport) over the MemKernel fork surface.

Implements the Model Context Protocol JSON-RPC handshake and tool dispatch
directly on stdlib + memkernel (no extra dependency to install on the box):
``initialize``, ``notifications/initialized``, ``ping``, ``tools/list`` and
``tools/call`` over newline-delimited JSON on stdin/stdout, protocol version
negotiated by echoing the client's requested version.

Tools:
- ``recall``     : MemoryService.recall (store.read + lexical fallback)
- ``ingest``     : MemoryService.ingest (direct write / supersede, explicit
                   source rank; SourceLockError surfaces as a tool error)
- ``brief``      : MemoryService.brief (subagent brief over this store)
- ``sleep``      : MemoryService.sleep (NightlyConsolidator trigger)
- ``status``     : MemoryService.status (counts, pressure, invariants)
- ``flush_turn`` : PerTurnFlushSession.add_turn (per-turn atomic extraction)

Run: ``python -m memkernel_fork.mcp_server [--capacity-kb 128] [--db path.npz]``
State is per-process: one server process owns one store for its lifetime.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Optional

from memkernel.store import SourceLockError

from .flush import PerTurnFlushSession
from .service import MemoryService

SERVER_NAME = "memkernel-fork"
SERVER_VERSION = "0.1.0"
DEFAULT_PROTOCOL = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "recall",
        "description": "Recall memory items relevant to a query (kernel read path plus deterministic lexical fallback; hits are tagged with the channel that produced them).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "max_items": {"type": "integer", "default": 8},
            },
            "required": ["query"],
        },
    },
    {
        "name": "ingest",
        "description": "Write one item directly with an explicit source rank (U=user, T=tool, A=assistant). With supersede_ids, the kernel source-rank precedence lock applies: a lower-rank source cannot supersede a higher-rank item (SourceLockError).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "src": {"type": "string", "enum": ["U", "T", "A"], "default": "U"},
                "owner": {"type": "string", "default": "user"},
                "tier": {"type": "string", "default": "durable"},
                "kind": {"type": "string", "default": "FACT"},
                "entities": {"type": "array", "items": {"type": "string"}, "default": []},
                "supersede_ids": {"type": "array", "items": {"type": "integer"}},
            },
            "required": ["text"],
        },
    },
    {
        "name": "brief",
        "description": "Build a subagent brief for a task: profile constraints plus recalled context from this store.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string"},
                "max_recalled": {"type": "integer", "default": 8},
            },
            "required": ["task"],
        },
    },
    {
        "name": "sleep",
        "description": "Trigger sleep consolidation (NightlyConsolidator) and return its report plus an invariants check.",
        "inputSchema": {"type": "object", "properties": {"day": {"type": "integer"}}},
    },
    {
        "name": "status",
        "description": "Store status: active/history item counts, counts by source rank, pressure, usage, invariants check.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "flush_turn",
        "description": "Per-turn flush: extract this chat turn's facts and write them immediately as separate atomic items (not merged, not deferred to sleep), so they are recallable from the next turn of the same live session.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "user": {"type": "string"},
                "assistant": {"type": "string", "default": ""},
            },
            "required": ["user"],
        },
    },
]


class McpServer:
    def __init__(self, *, capacity_kb: int = 128, db: Optional[str] = None):
        self.service = MemoryService(capacity_kb=capacity_kb)
        if db:
            self.service.load(db)
        self.flusher = PerTurnFlushSession(self.service.store)
        self.protocol_version = DEFAULT_PROTOCOL

    # ------------------------------------------------------------- tool calls
    def call_tool(self, name: str, args: dict[str, Any]) -> Any:
        if name == "recall":
            return self.service.recall(str(args["query"]),
                                       max_items=int(args.get("max_items", 8)))
        if name == "ingest":
            return self.service.ingest(
                str(args["text"]), src=str(args.get("src", "U")),
                owner=str(args.get("owner", "user")), tier=str(args.get("tier", "durable")),
                kind=str(args.get("kind", "FACT")),
                entities=list(args.get("entities", [])),
                supersede_ids=args.get("supersede_ids"),
            )
        if name == "brief":
            return self.service.brief(str(args["task"]),
                                      max_recalled=int(args.get("max_recalled", 8)))
        if name == "sleep":
            day = args.get("day")
            return self.service.sleep(day=None if day is None else int(day))
        if name == "status":
            return self.service.status()
        if name == "flush_turn":
            return self.flusher.add_turn(str(args["user"]),
                                         assistant=str(args.get("assistant", "")))
        raise ValueError(f"unknown tool {name!r}")

    # ------------------------------------------------------------ JSON-RPC in
    def handle(self, msg: dict[str, Any]) -> Optional[dict[str, Any]]:
        method = msg.get("method", "")
        mid = msg.get("id")
        if method.startswith("notifications/"):
            return None
        if method == "initialize":
            params = msg.get("params") or {}
            self.protocol_version = str(params.get("protocolVersion") or DEFAULT_PROTOCOL)
            return self._result(mid, {
                "protocolVersion": self.protocol_version,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            })
        if method == "ping":
            return self._result(mid, {})
        if method == "tools/list":
            return self._result(mid, {"tools": TOOLS})
        if method == "tools/call":
            params = msg.get("params") or {}
            name = str(params.get("name", ""))
            args = params.get("arguments") or {}
            try:
                out = self.call_tool(name, args)
                return self._result(mid, {
                    "content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}],
                    "isError": False,
                })
            except SourceLockError as exc:
                return self._result(mid, {
                    "content": [{"type": "text",
                                 "text": f"SourceLockError: {exc}"}],
                    "isError": True,
                })
            except Exception as exc:
                return self._result(mid, {
                    "content": [{"type": "text",
                                 "text": f"{type(exc).__name__}: {exc}"}],
                    "isError": True,
                })
        return self._error(mid, -32601, f"method not found: {method}")

    @staticmethod
    def _result(mid: Any, result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    @staticmethod
    def _error(mid: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}}

    def serve(self, instream=None, outstream=None) -> None:
        instream = instream or sys.stdin
        outstream = outstream or sys.stdout
        for line in instream:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            resp = self.handle(msg)
            if resp is not None:
                outstream.write(json.dumps(resp, ensure_ascii=False) + "\n")
                outstream.flush()


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="memkernel_fork.mcp_server")
    ap.add_argument("--capacity-kb", type=int, default=128)
    ap.add_argument("--db", default=None, help="load store .npz at startup")
    args = ap.parse_args(argv)
    McpServer(capacity_kb=args.capacity_kb, db=args.db).serve()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
