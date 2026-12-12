# Section A - Multi-agent invoice matching with MCP (Vridhi Components)

An orchestrator agent and three sub-agents match a supplier invoice with its purchase order (PO) and
goods-receipt notes (GRN), check the GST details, list exception codes (E01-E07) and work out the
amount to pay. If the request is unclear the system asks a question; if the answer is not available it
abstains with a reason. It never guesses.

## 1. Install (Python 3.11)

```bash
cd section_a
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # mcp==2.3.0 (+ pytest for the tests)
cp .env.example .env                     # then fill in the values
```

The LLM client uses only the Python standard library, so no OpenAI package is needed.

| Variable | Meaning |
|---|---|
| `LLM_BASE_URL` | OpenAI-compatible endpoint, e.g. `https://api.openai.com/v1` or `http://localhost:11434/v1` (Ollama) |
| `LLM_API_KEY` | API key (any text for Ollama) |
| `LLM_MODEL` | model name, e.g. `gpt-4o-mini`, `qwen2.5:14b` |
| `DATA_DB` | path of the SQLite file (default `data/vridhi.db`) |
| `DOCS_DIR` | folder with `<invoice_id>.txt` files (default `data/docs`) |
| `GSTIN_CHECKSUM` | `auto` (default), `on` or `off` - see "Assumptions" |

## 2. Run

```bash
export DATA_DB=data/vridhi.db DOCS_DIR=data/docs
python -m app.run --input data/cases.jsonl --output out/
```

Output:

- `out/results.jsonl` - one line per case: `case_id`, `status` (`answered` / `abstained` / `needs_clarification`),
  `final_answer` (`match_status`, `exception_codes`, `payable_amount_inr`, `tax_type`, `gstin_valid`,
  `exception_note`), `citations`. Extra keys for debugging: `llm_calls`, `sub_agents_called`, `tools_called`,
  `latency_ms`, and `reason` or `clarification_question`.
- `out/traces/<case_id>.jsonl` - one line per step: `step`, `agent`, `event`, `tool`, `args`, `status`,
  `latency_ms` (plus an optional `detail`). Events: `plan`, `delegate`, `tool_call`, `tool_result`, `final`, `error`.

For `abstained` and `needs_clarification` the answer fields are `null` and `exception_note` holds the reason
or the question.

## 3. Test

```bash
make test        # 12 unit + end-to-end tests, offline
make eval        # 20 test cases with YOUR model (LLM_* variables) -> eval/results.json
make eval-mock   # the same 20 cases with the offline stand-in model -> eval/results_mock.json
```

`make eval` writes `eval/results.json` with: `answer_accuracy`, `correct_abstained`, `sub_agent_accuracy`,
`tool_choice_accuracy`, `citation_accuracy`, per-field accuracy, LLM calls per case and a per-case table.
The exact definition of each metric is in the docstring of `eval/run_eval.py`.

**About the offline stand-in model.** `LLM_BASE_URL=mock://heuristic` swaps the LLM for `app/mock_llm.py`, a
rule-based stand-in that reads the same prompts and answers in the same JSON protocol. It lets the tests run
with no network and no key, and makes the runtime (MCP calls, retries, budget, trace) testable in a
repeatable way. It is not a language model, so its scores say that the plumbing and the rules are right,
not how well a real model reads scans. Every results file records which model produced the numbers in
`llm_model`; see section 8 for the results that are checked in (a real model and the stand-in).

## 4. Design

```
                       +-------------------- orchestrator ---------------------+
 request text  ---->   | 1 plan (LLM)   2 delegate (JSON hand-off)   3 combine |  ---> results.jsonl
                       +------+------------------+-------------------+---------+       traces/<case>.jsonl
                              |                  |                   |
                       extractor_agent     matcher_agent      compliance_agent        <- each is an LLM tool loop
                              |                  |                   |    \
                        invoice_store         erp_db             ap_rules  invoice_store   <- MCP servers (stdio)
                    invoice_list            po_get             validate_gstin
                    invoice_get_text        po_lines           check_line_tolerance
                    vendor_search           grn_by_po          classify_exception
                                            grn_lines
                              \________ shared case notes (blackboard) ________/
```

**Orchestrator (`app/agents/orchestrator.py`).** One LLM call reads the request and returns a plan:
`process_invoice` (with the invoice id / supplier invoice number / vendor it found in the request and the
sub-agents to use), `clarify` (with the question) or `cannot_answer` (with the reason). It then delegates in
dependency order, stops early when a sub-agent reports `need_clarification`, `not_found` or a failure, and
finally combines the results into `final_answer` and `citations`.

**Sub-agents (`app/agents/`).** Each one is the same small loop (`base.py`): the model sees its goal, the
shared notes, what is still missing and the tool list **as advertised by its MCP servers at start-up**
(`list_tools`), and replies with JSON - either the tool calls it wants (several per turn are allowed) or a final
result. Which tool, in which order and with which arguments is the model's choice; there is no table that maps
cases to tools. A tool outside the agent's servers is refused and reported back to the model.

- `extractor_agent` (invoice_store): finds the invoice (by id, or by vendor + invoice number), reads the scanned
  text and extracts header fields and lines. It must have read the text with a tool before its extraction is accepted.
- `matcher_agent` (erp_db): collects PO header, PO lines, GRNs and received quantities. Invoice lines are then
  paired with PO lines by item text (tolerant to scan errors), falling back to line position.
- `compliance_agent` (ap_rules + invoice_store): validates the GSTIN, reads the vendor master (blocked flag,
  state), counts duplicates in the register and asks the rules server for the decision.

**MCP servers (`servers/`).** Three stdio servers written with `mcp` 2.x (`MCPServer`). All business rules live in
`servers/rules_core.py` behind the `ap_rules` server, so the amount to pay is always computed by the rules tool,
never by the model.

**Working together.** Agents exchange JSON hand-off messages `{"from", "to", "goal", "inputs"}` (logged as
`delegate` events, both directions) and share one notes object per case (`app/notes.py`). Every tool result is
written into the notes, and a tool argument may be the string `"$notes.<path>"` (for example `"$notes.po.po_id"`
or `"$notes.grns[0]"`) to copy a fact from the notes exactly. This removes most copying mistakes with numbers.
A reference that does not exist is reported back to the model if the argument is required and left out if it is
optional.

**Keeping a small model on track** (added after running a 4B open model, see section 8). Each turn the prompt
carries one line, "where you stand", built from the notes (for example "the invoice text is already in the
notes, do not fetch it again" or "these facts are still null: ..."). It never names a tool. An identical tool call
that was already made in the same hand-off is not executed twice. Wrong arguments, unknown references and a
"final" that comes too early are answered with a short, specific message instead of a generic error.

**Guard against invented facts.** Before answering, the orchestrator compares the arguments the compliance agent
gave to `classify_exception` with the facts in the notes (all of which came from tool results). If they differ, the
work is sent back once with the reason; if they still differ, the case is `abstained` instead of reporting an
amount that is not backed by data.

**Errors and limits.**

- A failed tool call is retried (`TOOL_RETRIES`, default 2, with a short back-off). If it still fails the case ends
  as `abstained` with the reason. Wrong arguments are not retried; the error text goes back to the model.
- Every case runs inside a `try/except`; a bad input line or any crash gives an `abstained` line and the run continues.
- At most 10 LLM requests per case (`LLMBudget`, counted per request including retries). The agents keep a
  reserve for the agents after them (turn limits: extractor 4, matcher 4, compliance 4). A normal case uses
  6-7 calls with a model that batches tool calls and 7-9 with the small model of section 8.

## 5. Rules implemented (`servers/rules_core.py`)

| Code | Rule |
|---|---|
| E01 | invoice unit price outside +/-2% of the PO price (exactly 2% is allowed) |
| E02 | invoiced quantity > received quantity (sum over all GRNs of the PO line) |
| E03 | no GRN found (also when the PO itself does not exist) |
| E04 | supplier in state 27 must charge CGST+SGST, any other state IGST |
| E05 | invalid GSTIN |
| E06 | same invoice number more than once for the vendor in the financial year |
| E07 | vendor is blocked |

Amount to pay: 0 if E03, E05, E06 or E07 applies. Otherwise, per line,
`min(invoiced qty, received qty) x min(invoice price, PO price)`, plus GST at the rate printed on the invoice,
rounded to 2 decimals (decimal arithmetic, half-up). `match_status`: `not_matched` if no PO or no GRN,
`partial` if any line has E01 or E02, else `matched`.

## 6. Assumptions (where the brief leaves a choice)

1. **`tax_type`** is the tax type the invoice actually charges. If that is wrong for the supplier's state, E04 is
   raised and the note says what was expected.
2. **Supplier state** comes from `vendors.state_code`.
3. **GSTIN check.** The GSTIN printed on the invoice is validated (the vendor-master GSTIN if none is printed):
   15 characters, the standard pattern, a real state code and the mod-36 check character. Because your data is
   made up, the check-character rule is applied automatically only if the vendor master shows that the data set
   uses real check characters (at least half of the well-formed GSTINs pass); otherwise only the format is
   checked. Force it with `GSTIN_CHECKSUM=on|off`. A printed GSTIN that differs from a valid master GSTIN only
   by scan look-alikes (O/0, I/1, S/5, B/8) is treated as a scan error, not as E05.
4. **E06** is raised for every invoice whose (vendor, invoice number, FY) appears more than once in the register,
   because the register has no date to tell the original from the copy.
5. **E03 with a PO but no GRN:** prices are still checked (E01 can appear), E02 is not raised, payment is held.
6. **An invoice line with no matching PO line** gets E01 and is not paid.
7. **citations** are the invoice id, the PO id and the GRN ids that were used.

## 7. Data (`data/`)

`python data/generate_data.py` (seed 2026) creates everything:

- `vridhi.db` - 1,254 rows: 60 vendors, 132 POs, 458 PO lines, 120 GRNs, 419 GRN lines, 65 invoices, in the
  exact schema of the brief.
- `docs/` - 64 invoice texts in 4 layouts with English, Hindi and mixed labels, scan noise in labels and item
  names (O/0, l/1, rn/m, stray marks), several date and money formats, PO numbers written three ways.
- `ground_truth.json` - the expected answer for every invoice, computed inside the generator from the scenario
  (not by the agents).
- `eval_cases.jsonl` - 20 test cases with expected answers: 15 answerable (clean, E01, E02, E01+E02, E03, missing
  PO, E04, E05, E06, E07, E02+E04, a 1.5% price difference that must pass, two GRNs for one PO, a Hinglish
  request, an invoice found by vendor name + invoice number), 2 unclear (several invoices fit; nothing named)
  and 3 that cannot be answered (unknown invoice id, scanned text missing, a tool that keeps failing).
- `cases.jsonl` - the same requests in the plain input format.

A test case may carry `"fault": {"tool": "<name>", "mode": "always" | "once"}`. This test hook makes the tool hub
fail calls to that tool so that retry and abstain behaviour can be tested. Normal input never has it.

## 8. Results that are checked in

**`eval/results.json` - a real open model.** Produced by `make eval` with **Qwen/Qwen3-4B** (4 billion parameters,
fp16) on a free Colab T4, served through `tools/local_llm_server.py` as an OpenAI-compatible endpoint. I used a
small open model on purpose: if the agents work with a 4B model, they should work with whatever model you run.

| Metric | Qwen3-4B (`eval/results.json`) | Offline stand-in (`eval/results_mock.json`) |
|---|---|---|
| Answer accuracy (15 answerable cases) | **1.00** (15 / 15) | 1.00 |
| Correct abstained / clarification (5 cases) | **5 / 5** | 5 / 5 |
| Sub-agent accuracy | 0.95 | 1.00 |
| Tool-choice accuracy | 0.95 | 1.00 |
| Citation accuracy | 1.00 | 1.00 |
| LLM calls per case | mean 6.9, max 9 (limit 10) | mean 6.0, max 9 |
| Time per case | about 50 s on the T4 | under 0.1 s |

The one miss in the sub-agent and tool-choice columns is T16 ("Please check the invoice from <vendor>"). The
expected path is to let extractor_agent look the vendor up and report that several invoices fit. The model asked
"which invoice?" directly at the planning step instead. The status (`needs_clarification`) is right; the path is
shorter than the one I wrote down as expected.

What the first run with this model looked like, and what I changed (all in `app/agents/`, `app/notes.py` and
`servers/invoice_store.py`; none of it is specific to a case):

- First run (stopped after 9 cases): 3 answered correctly, 6 abstained because the call budget ran out. No wrong
  amounts: when the agents could not finish, the system abstained.
- The model fetched the same invoice text three times: added the "where you stand" line and the repeated-call guard.
- It wrote references such as `$notes.grns[0]` and `$notes.vendor_master.gstin`: index syntax is now supported,
  references are resolved against exactly what the agent is shown, and a bad reference gives a clear message.
- It answered `"final"` when it meant "call the classification tool": the wording now keeps the two apart.
- It passed the financial year as `2026-2027`: the invoice store now treats that the same as `2026-27`.

**`eval/results_mock.json`** is the same evaluation with the offline stand-in (`make eval-mock`); its traces are in
`eval/out_results_mock/`. `tests/test_pipeline.py` also runs all 64 invoices of the data set against the ground
truth with the stand-in.

To reproduce the real-model run on Colab (T4):

```bash
pip install -r requirements.txt
python tools/local_llm_server.py --model Qwen/Qwen3-4B --port 8001 &      # wait for "serving ..."
LLM_BASE_URL=http://127.0.0.1:8001/v1 LLM_API_KEY=none LLM_MODEL=Qwen/Qwen3-4B make eval
```

## 9. Files

```
app/run.py               entry point (python -m app.run --input ... --output ...)
app/agents/              orchestrator.py, base.py (LLM tool loop), extractor.py, matcher.py, compliance.py
app/mcp_client.py        starts the 3 servers over stdio, tool list, calls with retry + trace
app/notes.py             hand-off message, shared notes, line pairing
app/llm.py               OpenAI-compatible client + call budget        app/mock_llm.py  offline stand-in
app/trace.py             JSONL trace                                    app/jsonutil.py  lenient JSON reading
servers/                 invoice_store.py, erp_db.py, ap_rules.py, rules_core.py
data/                    generate_data.py, vridhi.db, docs/, eval_cases.jsonl, cases.jsonl, ground_truth.json
eval/run_eval.py         make eval                                      tests/  pytest
tools/local_llm_server.py  optional: serve a Hugging Face model as an OpenAI-compatible endpoint (for Colab)
```
