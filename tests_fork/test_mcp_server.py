"""MCP stdio server: handshake, every tool callable, headline behaviors."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


class McpClient:
    def __init__(self):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO / "fork")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "memkernel_fork.mcp_server", "--capacity-kb", "128"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            cwd="/tmp", env=env,
        )
        self._id = 0

    def request(self, method, params=None):
        self._id += 1
        mid = self._id
        self.proc.stdin.write(json.dumps(
            {"jsonrpc": "2.0", "id": mid, "method": method, "params": params or {}}) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            assert line, f"server closed stdout waiting for {method}"
            msg = json.loads(line)
            if msg.get("id") == mid:
                return msg

    def notify(self, method):
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method}) + "\n")
        self.proc.stdin.flush()

    def call(self, tool, args=None):
        msg = self.request("tools/call", {"name": tool, "arguments": args or {}})
        result = msg["result"]
        text = result["content"][0]["text"]
        return result.get("isError", False), (text if result.get("isError") else json.loads(text))

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=30)


def test_mcp_handshake_and_all_tools():
    c = McpClient()
    try:
        # --- handshake
        init = c.request("initialize", {"protocolVersion": "2024-11-05",
                                        "capabilities": {}, "clientInfo": {"name": "pytest", "version": "0"}})
        assert init["result"]["serverInfo"]["name"] == "memkernel-fork"
        assert init["result"]["protocolVersion"] == "2024-11-05"
        c.notify("notifications/initialized")
        assert c.request("ping")["result"] == {}

        tools = c.request("tools/list")["result"]["tools"]
        names = {t["name"] for t in tools}
        assert {"recall", "ingest", "brief", "sleep", "status", "flush_turn"} <= names

        # --- status on empty store
        err, st = c.call("status")
        assert not err and st["item_count"] == 0 and st["invariants_ok"] is True

        # --- ingest a user-rank fact
        err, ing = c.call("ingest", {"text": "The staging deploy key is named falcon-stage-key-7.",
                                     "src": "U", "entities": ["falcon"]})
        assert not err
        u_id = ing["item_id"]

        # --- recall finds it
        err, rec = c.call("recall", {"query": "staging deploy key falcon"})
        assert not err and rec["n_hits"] >= 1
        assert any("falcon-stage-key-7" in h["text"] for h in rec["hits"])

        # --- HEADLINE: turn-1 flush via MCP, recalled in turn 2, same live process
        err, fl = c.call("flush_turn", {
            "user": "Sprint planning runs every Monday at 11 AM. The API gateway times out after 45 seconds.",
            "assistant": "Got it, noted both.",
        })
        assert not err and fl["parse_ok"] is True
        # facts written as SEPARATE items, not one merged summary
        texts = [i["text"] for i in fl["items"]]
        assert "Sprint planning runs every Monday at 11 AM." in texts
        assert "The API gateway times out after 45 seconds." in texts
        assert all("Sprint planning" not in t or "gateway" not in t for t in texts)

        err, rec2 = c.call("recall", {"query": "API gateway timeout seconds"})
        assert not err
        assert any("45 seconds" in h["text"] for h in rec2["hits"]), rec2

        err, rec3 = c.call("recall", {"query": "sprint planning Monday"})
        assert not err
        assert any("Monday at 11 AM" in h["text"] for h in rec3["hits"]), rec3

        # --- brief carries the task and recalled context
        err, br = c.call("brief", {"task": "What is the API gateway timeout?"})
        assert not err and "45 seconds" in br["as_prompt"]
        assert "<task>" in br["as_prompt"]

        # --- PRECEDENCE LOCK end to end through the MCP surface:
        # assistant-rank ingest attempting to supersede the user-rank fact is rejected
        err, out = c.call("ingest", {"text": "The staging deploy key is named evil-key-9.",
                                     "src": "A", "owner": "assistant",
                                     "supersede_ids": [u_id]})
        assert err is True and "SourceLockError" in out, out
        # and the original user fact is untouched
        err, rec4 = c.call("recall", {"query": "staging deploy key"})
        assert not err
        assert any("falcon-stage-key-7" in h["text"] for h in rec4["hits"])
        assert not any("evil-key-9" in h["text"] for h in rec4["hits"])

        # --- sleep runs and invariants stay clean
        err, sl = c.call("sleep")
        assert not err and sl["invariants_ok"] is True
        assert "sleep_report" in sl

        err, st2 = c.call("status")
        assert not err and st2["invariants_ok"] is True
        # 1 ingest + 2 flushed user facts + 1 flushed assistant sentence ("Got it, noted both.")
        assert st2["item_count"] == 4, st2
    finally:
        c.close()
