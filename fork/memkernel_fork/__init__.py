"""memkernel_fork: milestone-1 fork surface for MemKernel (ADOPT-AND-FORK).

Adds, at the Python level only (native core unchanged, from the v1.0.0 wheel):
- service.MemoryService   : recall / ingest / brief / sleep / status
- flush.PerTurnFlushSession: per-turn atomic fact extraction (fixes the
  deferred, merging session extraction measured in the Dec 22 intake smoke)
- ingest.ingest_file      : deterministic zero-LLM structured ingestor
- mcp_server.McpServer    : MCP stdio server over the above
"""
from .flush import PerTurnFlushSession
from .ingest import ingest_file, parse_markdown, parse_state_file
from .service import MemoryService, make_cpu_store

__version__ = "0.1.0"
__all__ = ["MemoryService", "PerTurnFlushSession", "ingest_file",
           "make_cpu_store", "parse_markdown", "parse_state_file", "__version__"]
