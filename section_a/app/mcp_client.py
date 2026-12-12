"""ToolHub: starts the three MCP servers over stdio and calls their tools with retries."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from contextlib import AsyncExitStack

from mcp import Client, StdioServerParameters

from app import config
from app.trace import Tracer

SERVERS = {"invoice_store": "servers.invoice_store", "erp_db": "servers.erp_db", "ap_rules": "servers.ap_rules"}


class ToolFailure(RuntimeError):
    """A tool still failed after all retries."""

    def __init__(self, tool: str, reason: str):
        super().__init__(f"tool {tool} failed after retries: {reason}")
        self.tool, self.reason = tool, reason


class ToolHub:
    def __init__(self):
        self._stack = AsyncExitStack()
        self.clients: dict[str, Client] = {}
        self.tools: dict[str, dict] = {}       # tool name -> {server, description, schema}
        self.fault: dict | None = None         # test hook: {"tool": name, "mode": "always" | "once"}
        self._fault_hits = 0

    async def __aenter__(self) -> "ToolHub":
        env = dict(os.environ)
        env["PYTHONPATH"] = str(config.ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        self._errlog = open(os.devnull, "w")
        for name, module in SERVERS.items():
            params = StdioServerParameters(command=sys.executable, args=["-m", module], env=env, cwd=str(config.ROOT))
            client = await self._stack.enter_async_context(Client(params, read_timeout_seconds=config.TOOL_TIMEOUT_S))
            self.clients[name] = client
            listed = await client.list_tools()
            for t in listed.tools:
                schema = getattr(t, "input_schema", None) or getattr(t, "inputSchema", None) or {}
                self.tools[t.name] = {"server": name, "description": (t.description or "").strip(), "schema": schema}
        return self

    async def __aexit__(self, *exc) -> None:
        try:
            await self._stack.aclose()
        except Exception:
            pass

    def set_fault(self, fault: dict | None) -> None:
        self.fault, self._fault_hits = fault, 0

    def catalogue(self, servers: list[str]) -> str:
        """Human-readable tool list (built from what the servers advertise) for the agent prompts."""
        out = []
        for name, t in self.tools.items():
            if t["server"] not in servers:
                continue
            props = t["schema"].get("properties", {})
            req = set(t["schema"].get("required", []))
            sig = ", ".join(f"{p}{'' if p in req else '?'}: {v.get('type', 'any')}" for p, v in props.items())
            out.append(f"- {name}({sig})  [server {t['server']}]\n    {' '.join(t['description'].split())}")
        return "\n".join(out)

    @staticmethod
    def _parse(result) -> dict:
        sc = getattr(result, "structured_content", None) or getattr(result, "structuredContent", None)
        if isinstance(sc, dict) and not getattr(result, "is_error", False):
            return sc.get("result", sc) if set(sc.keys()) == {"result"} else sc
        text = " ".join(getattr(c, "text", "") for c in (result.content or []))
        try:
            val = json.loads(text)
            return val if isinstance(val, dict) else {"result": val}
        except Exception:
            return {"text": text}

    async def call(self, tool: str, args: dict, tracer: Tracer, agent: str) -> dict:
        """Call a tool. Transient failures are retried; a wrong-argument error is returned to the agent."""
        if tool not in self.tools:
            tracer.log(agent, "error", tool, args, "unknown_tool")
            return {"error": f"unknown tool '{tool}'. Known tools: {sorted(self.tools)}", "retryable": False}
        client = self.clients[self.tools[tool]["server"]]
        last = ""
        for attempt in range(1, config.TOOL_RETRIES + 2):
            tracer.log(agent, "tool_call", tool, args, "started" if attempt == 1 else f"retry_{attempt - 1}")
            t0 = time.perf_counter()
            try:
                if self.fault and self.fault.get("tool") == tool and (self.fault.get("mode") == "always" or self._fault_hits == 0):
                    self._fault_hits += 1
                    raise ConnectionError("injected fault: tool backend unavailable")
                res = await asyncio.wait_for(client.call_tool(tool, args), timeout=config.TOOL_TIMEOUT_S)
                ms = (time.perf_counter() - t0) * 1000
                data = self._parse(res)
                if getattr(res, "is_error", False) or getattr(res, "isError", False):
                    text = data.get("text") or json.dumps(data)
                    if "validation error" in text or "rejected arguments" in text or "Unknown tool" in text:
                        tracer.log(agent, "tool_result", tool, args, "bad_arguments", ms, detail=text[:300])
                        return {"error": text[:400], "retryable": False}
                    raise RuntimeError(text[:300])
                tracer.log(agent, "tool_result", tool, args, "ok", ms)
                return data
            except Exception as e:  # noqa: BLE001 - one failure must never crash the run
                last = f"{type(e).__name__}: {e}"
                tracer.log(agent, "error", tool, args, "tool_failed", (time.perf_counter() - t0) * 1000, detail=last[:300])
                await asyncio.sleep(0.2 * attempt)
        raise ToolFailure(tool, last)
