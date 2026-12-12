"""Settings, all read from environment variables (a local .env file is loaded if present)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_dotenv()


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


MAX_LLM_CALLS = int(env("MAX_LLM_CALLS_PER_CASE", "10"))      # hard cap from the brief
TOOL_RETRIES = int(env("TOOL_RETRIES", "2"))                  # retries after the first failed attempt
TOOL_TIMEOUT_S = float(env("TOOL_TIMEOUT_S", "20"))
LLM_TIMEOUT_S = float(env("LLM_TIMEOUT_S", "120"))
LLM_RETRIES = int(env("LLM_RETRIES", "1"))
