---
license: apache-2.0
base_model: Qwen/Qwen3-0.6B
library_name: transformers
pipeline_tag: text-generation
language: [en, hi]
tags: [lora, gst, invoice, information-extraction, json]
---

# Qwen3-0.6B fine-tuned for GST invoice header extraction

LoRA fine-tune of [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), merged into the base weights (fp16).
The LoRA adapter alone is in `lora_adapter/`.

**Task.** Input: the scanned header text of an Indian GST document (80-200 words, scan errors, mixed Hindi and
English labels). Output: one JSON object with `doc_type`, `payment_mode`, `vendor_name`, `gstin`, `invoice_date`
(YYYY-MM-DD) and `total_inr` (number); `null` for a field that is not in the text.

**Training.** 2,600 synthetic rows, 2 epochs, LoRA r=16, alpha=32 on q, k, v, o, gate, up, down projections,
lr 2e-4 cosine, fp16 mixed precision on a free Colab T4. Loss is computed on the answer tokens only.

**Use.** The model expects the exact system prompt used in training (see `common.py` in the code repository):

```bash
python predict.py --model-dir <this repo id> --input test.jsonl --output preds.jsonl
```

All training data is made up. The model is a home-assignment artefact, not a production extractor.
