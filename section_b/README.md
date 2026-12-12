# Section B - Fine-tuning a small language model for GST invoice header extraction

**Task.** Input: the text of an invoice header from a scan (80-200 words, scan errors, mixed Hindi and English
labels). Output: one JSON object with `doc_type`, `payment_mode`, `vendor_name`, `gstin`, `invoice_date`
(YYYY-MM-DD) and `total_inr` (number); `null` for a field that is not in the text.

**Model.** [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) fine-tuned with LoRA on a free Colab T4 (fp16).

**Fine-tuned model on Hugging Face:** https://huggingface.co/<your-hf-username>/qwen3-0.6b-gst-invoice-header

## 1. Results

Both models were run on the same rows with the same prompt and greedy decoding, on a free Colab T4.

| Metric | Base Qwen3-0.6B | Fine-tuned | Base | Fine-tuned |
|---|---|---|---|---|
| | **Test set, 300 rows** | | **Stress set, 200 rows** | |
| Valid JSON, strict (the whole reply is one JSON object) | 0.7% | **100%** | 0.0% | **100%** |
| Valid JSON, lenient (an object can be cut out of the reply) | 95.7% | **100%** | 91.0% | **100%** |
| Field F1, micro (six fields pooled) | 0.642 | **0.999** | 0.586 | **0.982** |
| Field F1, macro (mean of six fields) | 0.621 | **0.999** | 0.563 | **0.982** |
| Exact match (all six fields right) | 2.7% | **99.3%** | 0.0% | **88.0%** |

Field F1 per field:

| Field | Base, test | Fine-tuned, test | Base, stress | Fine-tuned, stress |
|---|---|---|---|---|
| doc_type | 0.864 | 1.000 | 0.703 | 0.940 |
| payment_mode | 0.615 | 1.000 | 0.564 | 0.986 |
| vendor_name | 0.765 | 1.000 | 0.755 | 0.984 |
| gstin | 0.925 | 1.000 | 0.886 | 0.997 |
| invoice_date | 0.297 | 0.995 | 0.199 | 0.995 |
| total_inr | 0.261 | 1.000 | 0.273 | 0.992 |

- **Test set** (`data/test.jsonl`): same generator as the training data, with 10 vendor name stems that never occur
  in training.
- **Stress set** (`data/stress.jsonl`): made to be harder and never used in training. Every label wording is
  replaced by one the model has not seen (`Vendor Name`, `GST Regn No`, `Raised On`, `Net Amount`, `Settled via ...`,
  new titles) and the scan noise is higher than anywhere in the training data. It is my estimate of what happens on
  headers from a different source.

What the numbers say:

- The base model already finds many values (micro F1 0.64) but almost never gets a whole row right (2.7% exact
  match). It wraps the JSON in a ```` ```json ```` fence, so the strict valid-JSON share is near zero. It leaves dates as
  printed (`"03/10/26"`), drops the decimal point of amounts (`3225417.77` becomes `"322541777"`), and fills in a
  value where `null` is expected (for example the buyer's GSTIN when the seller's is missing).
- After fine-tuning every reply is a bare JSON object in the exact schema. On the test set 298 of 300 rows are
  fully right.
- The test set shares its generator with the training set, so 99.3% shows that the model learned this format; it is
  an upper bound. The stress set is the more honest number: 88% exact match, with `doc_type` the weakest field
  (0.94) because an unseen title wording is the hardest thing to recover.

Training took 30 minutes on the T4 (650 optimizer steps). Training loss on the answer tokens falls from 0.32 to
about 0.0002; validation loss from 0.0076 at step 50 to 0.0005, flat after step 300. Loss curve (`loss_curve.png`;
numbers in `results/loss_log_sampled.json`, the full per-step log is written by `train.py`):

![loss curve](loss_curve.png)

## 2. Install

```bash
cd section_b
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` lists the exact versions of the Colab T4 runtime the results were produced on (Python 3.13 there;
the code itself only needs Python 3.11 or newer and has no version-specific syntax). `predict.py` and `evaluate.py`
also run on CPU.

## 3. Run

```bash
# predictions from the Hugging Face model (or a local folder)
python predict.py --model-dir <your-hf-username>/qwen3-0.6b-gst-invoice-header --input data/test.jsonl --output preds.jsonl

# scores
python evaluate.py --gold data/test.jsonl --pred preds.jsonl
```

`predict.py` writes one line per input row, in the same order: `{"id": "...", "output": {...}}` with exactly the six
fields. `--model-dir` can be a merged model or a LoRA adapter folder/repo (the base model is then loaded from the
adapter config). The `output` key in the input file is optional. A reply that is not valid JSON becomes a row of
`null`s, so the output file always has the right shape. After parsing, the output is forced into the schema
(only the six keys, only allowed labels, GSTIN without spaces, date pattern, number type).

## 4. How the models were tested (commands)

Everything below is in `finetune_colab.ipynb` (Runtime > T4 GPU). The exact commands:

```bash
# 0. unit tests for the from-scratch LoRA layer
python -m pytest -q tests/test_scratch.py

# 1. base model, no fine-tuning
python predict.py --model-dir Qwen/Qwen3-0.6B --input data/test.jsonl --output runs/base_preds.jsonl --raw-out runs/base_raw.jsonl
python evaluate.py --gold data/test.jsonl --pred runs/base_preds.jsonl --raw runs/base_raw.jsonl --out runs/base_metrics.json

# 2. fine-tune (writes runs/qwen3-0.6b-gst/{adapter,merged,loss_log.json,loss_curve.png})
python train.py --base Qwen/Qwen3-0.6B --train data/train.jsonl --val data/val.jsonl --out runs/qwen3-0.6b-gst

# 3. fine-tuned model
python predict.py --model-dir runs/qwen3-0.6b-gst/merged --input data/test.jsonl --output runs/ft_preds.jsonl --raw-out runs/ft_raw.jsonl
python evaluate.py --gold data/test.jsonl --pred runs/ft_preds.jsonl --raw runs/ft_raw.jsonl --out runs/ft_metrics.json --errors 5

# 4. the same check against the uploaded model
python predict.py --model-dir <your-hf-username>/qwen3-0.6b-gst-invoice-header --input data/test.jsonl --output runs/hub_preds.jsonl
python evaluate.py --gold data/test.jsonl --pred runs/hub_preds.jsonl
```

The same two prediction + evaluation commands were run with `data/stress.jsonl` for the stress set. The numbers of
this run are saved in `results/metrics_summary.json`.

**Metric definitions** (`evaluate.py`):

- *Valid JSON:* strict = the whole reply is one JSON object; lenient = a JSON object can be cut out of the reply
  (for example from inside a code fence). Field scores use the lenient parse for both models, so the base model is
  not punished twice for its code fence.
- *Field F1:* per field, TP = gold has a value and the prediction equals it; FP = a value was predicted but it is
  wrong, or gold is `null`; FN = gold has a value and the prediction is wrong or `null`. Micro F1 pools the six fields.
- *Exact match:* all six fields right, including `null` where gold is `null`.
- *Comparison:* labels and dates exact; `vendor_name` ignoring case and repeated spaces; GSTIN ignoring spaces;
  `total_inr` within 0.01.

## 5. Training set-up

| Item | Value |
|---|---|
| Base model | Qwen/Qwen3-0.6B (thinking switched off in the chat template) |
| Method | LoRA, r = 16, alpha = 32, dropout 0.05, on q, k, v, o, gate, up, down projections (10.1 M trainable parameters, 1.67%) |
| Precision | fp16 mixed precision (autocast + GradScaler) with fp32 master weights; no bf16 (T4) |
| Data | 2,600 training rows, 300 validation rows |
| Schedule | 2 epochs, batch 4 x 2 gradient accumulation, AdamW, lr 2e-4, 5% warm-up then cosine, gradient clipping 1.0 |
| Loss | cross-entropy on the answer tokens only (prompt tokens masked) |
| Prompt | one fixed system prompt with the schema (`common.py`), the header text as the user turn, the JSON as the answer |

Two things I had to solve to fit the T4: (1) the LM head has a 151k-token vocabulary, so computing logits for every
prompt position needs several GB; `train.py` applies the head only to the answer positions. (2) Hindi text makes
long sequences (up to 920 tokens), so batches are built from rows of similar length and kept at 4 rows with
gradient accumulation.

## 6. The data set and how it was made

`python data/make_dataset.py` (seed fixed, no LLM involved) writes `data/train.jsonl` (2,600 rows),
`data/val.jsonl` (300), `data/test.jsonl` (300) and the evaluation-only `data/stress.jsonl` (200) in the required format
`{"id": "...", "input": "<text>", "output": {...}}`.

Each row starts from a hidden "truth" record (document type, payment mode, vendor, GSTIN with a correct check
character, date, total). The record is then rendered as a scanned header:

- **Layouts and labels:** title at the top or after the seller block, lines in different orders, two lines scanned
  onto one row, or the whole header as one running paragraph; labels in English, Hindi or both
  (for example `Invoice Date / चालान दिनांक`, `कुल योग`, `भुगतान का तरीका: नकद`); 6 to 11 title wordings per document
  type, including common misspellings (`PERFORMA INVOICE`, `DELIVERY CHALAN`).
- **Value formats:** 11 date formats (numeric, month names in English and Hindi, 2-digit years, Devanagari digits);
  amounts with Indian or western comma grouping, `Rs.`, `₹`, `INR`, `रु.`, `/-`; GSTIN sometimes printed in groups.
- **Distractors:** a buyer name and buyer GSTIN, due / order / LR / e-way-bill dates, taxable value, tax amounts,
  freight, discount, bank account, PAN, IRN.
- **Missing fields:** each field is left out of some rows and is then `null` in the label (5% to 30% depending on
  the field; delivery challans usually have no total, bills of supply often no GSTIN). When the title is left out,
  the number and date labels are made neutral so that nothing else gives the document type away.
- **Scan noise:** look-alike character swaps in ordinary words (O/0, l/1, S/5, B/8, rn/m ...), doubled spaces and
  stray marks, at 5 noise levels. Values that the label copies (vendor name, GSTIN) are not corrupted, so the
  label is always recoverable from the text.
- **Two styles:** rows 1-1600 of train (and 1-200 of val/test) use the first set of wordings; the remaining rows
  ("wide" style) add more label wordings (`Supplier:`, `GSTIN of Supplier`, `Date of Issue`, `Pay Mode - ...`,
  `Total Invoice Value` ...), noise in titles, discount lines before the total and all-capital scans.
- **Held-out names:** 10 vendor name stems appear only in validation and test.

Label conventions: `vendor_name` is the seller's name as printed (without `M/s`); `gstin` is the seller's, without
spaces; `invoice_date` is the document's own date; `total_inr` is the grand total.

**Checks.**

- Automatic, on all 3,200 train / val / test rows: the labelled GSTIN and vendor name occur in the text (ignoring spacing), the digits
  of the total and the year of the date occur in the text, word count is 80-200 (actual range 86-199), no duplicate
  inputs across the three files.
- By hand: `data/hand_check_140.jsonl` holds a random sample of 140 rows (80 train, 30 val, 30 test; 100 from the
  first style, 40 from the wide style). Every row was read against its label, field by field, including the `null`
  fields. Result: no wrong label. Two things found and fixed in the generator during the first pass: a title-less
  row could still reveal its type through a label such as `Credit Note No`, and the wording `UPI ID: ...` did not
  really state how the payment was made (changed to `Paid to UPI ID: ...`). One known oddity left in: a distractor
  due date can be earlier than the document date.

## 7. Five examples the fine-tuned model got wrong

The fine-tuned model has only 2 wrong rows on the test set, so examples 3-5 come from the stress set (24 wrong rows of 200).

**1. `test-00065`, invoice_date: gold `2026-03-20`, predicted `2026-03-03`**

    Credit Note No: 5649    CN Date - Mar 20, 2026

The date is written month-first (`Mar 20, 2026`). Only one of my 11 date formats puts the month first, so the model
has seen it least. It kept year and month but produced the day from the month number. More month-first rows in
training would fix this.

**2. `test-00104`, invoice_date: gold `null`, predicted `2026-07-20`**

    PO Dafe : 2026-07-20

This header has no document date at all. The only date belongs to the purchase order, and scan noise turned `Date`
into `Dafe`. The model should have answered `null` but took the one date it could find. The rule "an order date is
not the document date" was learned from clean labels; with a damaged label word it fell back to "any date".

**3. `stress-00027`, doc_type: gold `delivery_challan`, predicted `bill_of_supply`** (the same title is behind all 11 doc_type errors on the stress set)

    माल सुपुर्दगी चालान
    Challon No:  3786

The title is only in Hindi, in a wording that never occurs in training (`माल सुपुर्दगी चालान`; training has
`सुपुर्दगी चालान` only next to the English title), and the one English hint is damaged (`Challon No`). The model has
no real knowledge of what the Hindi phrase means, it matched surface patterns. Titles are the field where new
wordings hurt most; more Hindi-only title variants are needed.

**4. `stress-00005`, payment_mode: gold `credit`, predicted `null`** (same error in 4 stress rows)

    उधार पर बिक्री    G0ods once s0ld will not be token back.

"उधार पर बिक्री" means "sold on credit". In training, `उधार` always appears in a line that also has a payment label
(`भुगतान: उधार`, `उधार / Credit`). Without a label word the model did not treat the phrase as a payment mode.

**5. `stress-00093`, vendor_name: gold `Himalaya Computers`, predicted `Narne - Himalaya Computers`**

    Vendor  Narne - Himalaya Computers

Scan noise turned the unseen label `Vendor Name` into `Vendor  Narne`. The model knew `Vendor`-like words are labels
but could not tell that `Narne` was the rest of the label, so it copied it into the name. It copies well; it does
not understand damaged words it has never seen.

Other errors on the stress set: a total returned as `null` when its label was both unseen and damaged
(`Tofo1 Due`, 3 rows), and a buyer GSTIN returned when the seller's was missing (1 row).

## 8. From-scratch part: `scratch.py`

`LoRALinear(base, r, alpha)` in 46 lines of plain PyTorch: frozen `base`, parameters `lora_A` (r x in_features,
Kaiming-uniform) and `lora_B` (out_features x r, zeros), `forward(x) = base(x) + (alpha / r) * x @ A.T @ B.T`,
no dropout. `merge()` adds the update to `base.weight` and sets a flag, so a merged layer returns `base(x)` only
and a second `merge()` does nothing; `unmerge()` subtracts it again.

`tests/test_scratch.py` (8 tests, all pass): shapes and initial values, frozen base, identity at start, the
forward formula with extra leading dimensions, output unchanged within 1e-5 after `merge()` and `unmerge()`,
double `merge()` / `unmerge()`, gradients only on the adapter, no-bias and float64 layers, bad rank, and the
parameter count of Q1.

```bash
python -m pytest -q tests/test_scratch.py
```

## 9. Limits

- The data is synthetic and comes from one generator. On headers from a different source the model meets label
  wordings it was not trained on; the stress set (88% exact match against 99.3%) shows the size of that drop for
  one such shift, and a real shift can be larger.
- Vendor names are never corrupted by scan noise in my data. If a scan damages the name, the model will copy the
  damaged form.
- Dates are read as day-month-year when written with numbers; a US-style date would be read wrongly.

## 10. Files

```
common.py            prompt, output parsing, schema clean-up, field comparison
train.py             LoRA fine-tuning (plain PyTorch loop, fp16)          predict.py   batch prediction
evaluate.py          metrics                                             scratch.py   LoRALinear from scratch
finetune_colab.ipynb the whole run on Colab                              answers.md   Q1-Q4 with working
data/                make_dataset.py, train/val/test.jsonl, stress.jsonl, hand_check_140.jsonl
results/             metrics_summary.json, loss_log_sampled.json          MODEL_CARD.md  card uploaded with the model
tests/test_scratch.py
```
