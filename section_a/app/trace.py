"""Per-case JSONL trace. One line per step: step, agent, event, tool, args, status, latency_ms."""
from __future__ import annotations

import json
from pathlib import Path

EVENTS = {"plan", "delegate", "tool_call", "tool_result", "final", "error"}


class Tracer:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(path, "w", encoding="utf-8")
        self.step = 0
        self.events: list[dict] = []

    def log(self, agent: str, event: str, tool: str | None = None, args=None, status: str = "ok",
            latency_ms: float = 0, detail=None) -> None:
        assert event in EVENTS, event
        self.step += 1
        rec = {"step": self.step, "agent": agent, "event": event, "tool": tool, "args": args,
               "status": status, "latency_ms": round(float(latency_ms), 1)}
        if detail is not None:
            rec["detail"] = detail
        self.events.append(rec)
        self._f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()
