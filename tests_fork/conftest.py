"""Test bootstrap for the fork tests.

Two path hazards are handled here:
1. The repo root contains the upstream *source* tree ``memkernel/`` (no
   compiled ``_native``), which shadows the installed v1.0.0 wheel if the repo
   root lands on sys.path. It is removed; the wheel in site-packages is the
   native core for every fork test.
2. The fork package lives in ``fork/``; that dir is added to sys.path.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FORK_DIR = REPO / "fork"

for p in list(sys.path):
    try:
        resolved = Path(p or ".").resolve()
    except OSError:
        continue
    if resolved == REPO:
        sys.path.remove(p)
if str(FORK_DIR) not in sys.path:
    sys.path.insert(0, str(FORK_DIR))

import memkernel  # noqa: E402

assert "site-packages" in memkernel.__file__, (
    f"fork tests must run against the installed wheel, got {memkernel.__file__}"
)
