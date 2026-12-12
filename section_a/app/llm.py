"""OpenAI-compatible chat client (stdlib only) with a hard per-case call budget.

Settings: LLM_BASE_URL (e.g. https://api.openai.com/v1 or http://localhost:11434/v1),
LLM_API_KEY, LLM_MODEL. LLM_BASE_URL=mock://heuristic uses the offline stand-in in
app/mock_llm.py so that tests can run with no network and no key.
"""
from __future__ import annotations

import asyncio
import json
import time
import urllib.error
import urllib.request

from app import config


class BudgetExceeded(RuntimeError):
    pass


class LLMError(RuntimeError):
    pass


class LLMBudget:
    """Counts every request sent to the model for one case."""

    def __init__(self, max_calls: int = config.MAX_LLM_CALLS):
        self.max_calls, self.used = max_calls, 0

    @property
    def remaining(self) -> int:
        return self.max_calls - self.used

    def take(self) -> None:
        if self.used >= self.max_calls:
            raise BudgetExceeded(f"LLM call budget of {self.max_calls} per case is used up")
        self.used += 1


class LLMClient:
    def __init__(self):
        self.base_url = config.env("LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
        self.api_key = config.env("LLM_API_KEY", "none")
        self.model = config.env("LLM_MODEL", "qwen2.5:7b")
        self.json_mode = True          # switched off automatically if the server rejects response_format
        self.mock = None
        if self.base_url.startswith("mock://"):
            from app.mock_llm import MockLLM
            self.mock = MockLLM()
            self.model = "mock-heuristic"

    def _post(self, messages: list[dict]) -> str:
        body = {"model": self.model, "messages": messages, "temperature": 0}
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(self.base_url + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(req, timeout=config.LLM_TIMEOUT_S) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        msg = data["choices"][0]["message"]
        return msg.get("content") or msg.get("reasoning_content") or ""

    async def chat(self, messages: list[dict], budget: LLMBudget) -> tuple[str, float]:
        """Send one chat request. Returns (text, latency_ms). Every attempt costs one budget unit."""
        last = None
        for attempt in range(config.LLM_RETRIES + 1):
            budget.take()
            t0 = time.perf_counter()
            try:
                if self.mock:
                    return self.mock.reply(messages), (time.perf_counter() - t0) * 1000
                text = await asyncio.to_thread(self._post, messages)
                return text, (time.perf_counter() - t0) * 1000
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:300]
                last = f"HTTP {e.code}: {detail}"
                if e.code == 400 and self.json_mode:      # server does not know response_format
                    self.json_mode = False
                elif e.code in (401, 403, 404):
                    break
            except BudgetExceeded:
                raise
            except Exception as e:  # timeouts, connection errors, bad payloads
                last = f"{type(e).__name__}: {e}"
            await asyncio.sleep(0.5 * (attempt + 1))
        raise LLMError(f"LLM request failed: {last}")
