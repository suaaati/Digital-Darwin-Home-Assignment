"""ToolAgent: a small LLM loop. Each turn the model sees its goal, the shared notes and the tools
its MCP servers advertise, and answers with JSON: either tool calls it wants, or a final result.
Which tools are called, in which order and with which arguments is decided by the model."""
from __future__ import annotations

from dataclasses import dataclass

from app.jsonutil import compact, extract_json
from app.llm import BudgetExceeded, LLMBudget, LLMClient, LLMError
from app.mcp_client import ToolFailure, ToolHub
from app.notes import CaseNotes
from app.trace import Tracer

PROTOCOL = """Reply with ONE JSON object and nothing else.
To use tools:   {"thought": "<one short sentence>", "actions": [{"tool": "<tool name>", "args": {...}}, ...]}
To finish:      {"thought": "<one short sentence>", "final": {...}}
Rules:
- You may put several tool calls in "actions"; they run in the order given.
- Only use tools from the list. Choose them yourself from their descriptions.
- "args" is a JSON object. An argument value may be the string "$notes.<path>" to copy a value from STATE.notes
  exactly, for example "$notes.po.po_id" or "$notes.grns[0]" (only paths you can see in STATE.notes). Use this for
  numbers and long values instead of re-typing them. If a value is not in STATE.notes yet, get it in one turn and
  use it in the next.
- "final" does not call any tool. Give "final" only when no tool call is needed any more.
- Never invent facts. If the data is not available, say so in "final"."""


@dataclass
class Ctx:
    hub: ToolHub
    llm: LLMClient
    budget: LLMBudget
    tracer: Tracer
    notes: CaseNotes


class ToolAgent:
    name = "agent"
    servers: list[str] = []
    max_turns = 3
    role = ""
    final_help = ""
    last_turn = "This is your LAST turn: finish now."

    # ---- hooks for subclasses -------------------------------------------------------
    def view(self, notes: CaseNotes) -> dict:
        return {}

    def missing(self, notes: CaseNotes) -> list[str]:
        return []

    def done(self, notes: CaseNotes) -> bool:
        return False

    def accept_final(self, final: dict, notes: CaseNotes) -> tuple[dict | None, str | None]:
        """Return (result, None) to finish or (None, problem) to send the problem back to the model."""
        return {"status": "ok"}, None

    def after_tools(self, notes: CaseNotes) -> None:
        pass

    def hint(self, notes: CaseNotes) -> str:
        """One line about where the work stands, built from the notes (never names a tool)."""
        return ""

    # ---- the loop -------------------------------------------------------------------
    def _prompt(self, msg: dict, notes: CaseNotes, last: list, turn: int, turns: int, ctx: Ctx) -> list[dict]:
        state = {"agent": self.name, "handoff": msg, "notes": self.view(notes), "last_tool_results": last,
                 "still_missing": self.missing(notes), "turn": turn, "turns_left_after_this": turns - turn}
        user = (f"TOOLS YOU CAN USE\n{ctx.hub.catalogue(self.servers)}\n\n{PROTOCOL}\n\n"
                f"FORMAT OF \"final\" FOR YOU\n{self.final_help}\n\n"
                + (f"WHERE YOU STAND: {self.hint(notes)}\n\n" if self.hint(notes) else "")
                + (self.last_turn + "\n\n" if turn == turns else "")
                + f"### STATE (JSON)\n{compact(state, 14000)}\n### END STATE")
        return [{"role": "system", "content": self.role}, {"role": "user", "content": user}]

    async def run(self, msg: dict, ctx: Ctx, reserve: int = 0) -> dict:
        notes, tracer = ctx.notes, ctx.tracer
        last: list = []
        seen_calls: set[str] = set()
        turns = max(1, min(self.max_turns, ctx.budget.remaining - reserve))
        for turn in range(1, turns + 1):
            if self.done(notes):
                break
            try:
                text, ms = await ctx.llm.chat(self._prompt(msg, notes, last, turn, turns, ctx), ctx.budget)
            except (LLMError, BudgetExceeded) as e:
                tracer.log(self.name, "error", None, None, "llm_failed", detail=str(e))
                return {"status": "failed", "reason": str(e)}
            try:
                obj = extract_json(text)
            except ValueError as e:
                tracer.log(self.name, "error", None, None, "bad_llm_json", ms, detail=str(text)[:300])
                last = [{"error": f"Your reply was not valid JSON ({e}). Reply with one JSON object."}]
                continue
            actions = obj.get("actions") or []
            tracer.log(self.name, "plan", None, {"turn": turn, "actions": [a.get("tool") for a in actions if isinstance(a, dict)],
                                                 "final": "final" in obj}, "ok", ms, detail=str(obj.get("thought", ""))[:300])
            last = []
            for act in actions if isinstance(actions, list) else []:
                tool = str((act or {}).get("tool", "")).split(".")[-1].strip()
                raw_args = (act or {}).get("args") or {}
                view = self.view(notes)
                required = set((ctx.hub.tools.get(tool) or {}).get("schema", {}).get("required", []))
                blocking: list = []
                dropped: list = []
                if isinstance(raw_args, dict):          # resolve "$notes..." references argument by argument
                    args = {}
                    for k, v in raw_args.items():
                        miss: list = []
                        val = notes.resolve_refs(v, view, miss)
                        if miss:                        # a reference that does not exist: fatal only for a required argument
                            (blocking if k in required else dropped).extend(miss)
                        elif val is not None:
                            args[k] = val
                else:
                    args = notes.resolve_refs(raw_args, view, blocking)
                if blocking or not isinstance(args, dict):
                    tracer.log(self.name, "error", tool, raw_args, "bad_reference", detail=blocking)
                    last.append({"tool": tool, "args": raw_args, "error": f"These references do not exist (yet) in STATE.notes: {blocking}. "
                                 f"STATE.notes has: {sorted(view)}. Use a path exactly as it appears there, or type the value."})
                    continue
                args = {k: v for k, v in args.items() if v is not None}
                if tool not in ctx.hub.tools or ctx.hub.tools[tool]["server"] not in self.servers:
                    tracer.log(self.name, "error", tool, args, "tool_not_allowed")
                    last.append({"tool": tool, "error": "this tool is not in your tool list"})
                    continue
                key = tool + compact(args)
                if key in seen_calls:           # the model repeated a call it already made: do not run it again
                    last.append({"tool": tool, "args": raw_args, "note": "You already made this exact call. Its result is in STATE.notes; do not repeat it."})
                    continue
                try:
                    res = await ctx.hub.call(tool, args, tracer, self.name)
                except ToolFailure as e:
                    return {"status": "failed", "reason": str(e)}
                if not (isinstance(res, dict) and res.get("error")):
                    seen_calls.add(key)
                notes.digest(tool, args, res)
                shown = dict(res)
                if "text" in shown and shown.get("text"):
                    shown["text"] = "(full text is in STATE.notes.invoice_text)"
                entry = {"tool": tool, "args": raw_args, "result": shown}
                if dropped:
                    entry["note"] = f"optional arguments with unknown references were left out: {dropped}"
                last.append(entry)
            self.after_tools(notes)
            if "final" in obj and not actions:
                result, problem = self.accept_final(obj.get("final") or {}, notes)
                if result is not None:
                    return result
                last = [{"error": problem}]
        if self.done(notes):
            return {"status": "ok"}
        return {"status": "failed", "reason": f"{self.name} could not finish; still missing: {', '.join(self.missing(notes)) or 'final result'}"}
