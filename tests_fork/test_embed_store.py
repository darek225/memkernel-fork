"""Milestone 2: embed-seat provider wiring (stub seat, no GPU, no network).

A stub OpenAI-compatible embeddings server (bag-of-words hashed vectors,
1024-dim) stands in for the aibox embed seat. Proves:
- make_embed_store builds a working store through the openai_api stack;
- ingest + recall surface the right fact through the seat embeddings;
- the milestone-1 headline behavior (per-turn flush, turn-2 recall) holds
  unchanged over the embed-backed store.
The live-seat run on the box is the probe in memkernel_fork.probe_recall.
"""
import hashlib
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from memkernel_fork.flush import PerTurnFlushSession
from memkernel_fork.service import MemoryService, make_embed_store

DIM = 1024


def _vec(text: str) -> list[float]:
    v = np.zeros(DIM, dtype=np.float64)
    for w in re.split(r"[^a-z0-9]+", text.lower()):
        if len(w) >= 3:
            h = int(hashlib.sha1(w.encode()).hexdigest()[:8], 16)
            v[h % DIM] += 1.0
    n = float(np.linalg.norm(v))
    return (v / n if n else v).tolist()


class _StubSeat(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802 - http.server API
        assert self.path.endswith("/embeddings"), self.path
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        texts = body["input"]
        if isinstance(texts, str):
            texts = [texts]
        data = [{"index": i, "embedding": _vec(t)} for i, t in enumerate(texts)]
        raw = json.dumps({"data": data}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *a):  # silence
        pass


@pytest.fixture()
def stub_seat():
    srv = HTTPServer(("127.0.0.1", 0), _StubSeat)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


def test_embed_store_ingest_and_recall(stub_seat):
    svc = MemoryService(make_embed_store(stub_seat, model="stub-embed",
                                         capacity_kb=512))
    svc.ingest("The aibox runs a GTX 1070 Ti with 8 GB of VRAM.", src="U")
    gold = svc.ingest("The smart seat is Qwen4-35B-A3B quantized as UD-Q4_K_M.", src="U")
    svc.ingest("Darek prefers terse technical reports.", src="U")
    rec = svc.recall("what model is the smart seat and what quantization", max_items=8)
    ids = [h["item_id"] for h in rec["hits"]]
    assert gold["item_id"] in ids
    # the seat-backed read channel (not only the lexical fallback) must fire
    assert rec["n_read_hits"] >= 1


def test_embed_store_turn2_recall(stub_seat):
    store = make_embed_store(stub_seat, model="stub-embed", capacity_kb=512)
    sess = PerTurnFlushSession(store)
    sess.add_turn("The calibration rig is named Beacon. It lives in the Porto lab.")
    svc = MemoryService(store)
    rec = svc.recall("what is the calibration rig named", max_items=8)
    texts = [h["text"] for h in rec["hits"]]
    assert any("Beacon" in t for t in texts)
