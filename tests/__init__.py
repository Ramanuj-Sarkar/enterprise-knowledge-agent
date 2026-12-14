"""Shared setup for the test suite.

Run from the repo root:
    python -m unittest discover -s tests -t .
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for folder in ("api", "eval", "vectorstore", "ingestion", "agent"):
    sys.path.insert(0, str(ROOT / folder))

# Keep the tests offline, whatever is exported in the shell.
for name in list(os.environ):
    if name.startswith("OTEL_"):
        del os.environ[name]
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["HF_HUB_OFFLINE"] = "1"
