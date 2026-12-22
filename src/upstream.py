"""Resolve the pinned vendor checkout used by MemoryAgentBench's bare imports."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "memory_agent_benchmark"
REVISION = "538026089d1a8a8eff05121d0db89b388f360eba"


def enable_upstream() -> None:
    """Make the vendor modules available without changing the working directory."""
    if not (VENDOR / "conversation_creator.py").is_file():
        raise FileNotFoundError(f"Missing MemoryAgentBench checkout at {VENDOR}. See README.md.")
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
