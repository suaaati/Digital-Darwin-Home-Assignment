"""Optional helper: a tiny OpenAI-compatible /v1/chat/completions server around a Hugging Face model.

Used to run `make eval` against a real open model on a Colab T4 when no hosted endpoint or Ollama is at hand:

    pip install torch transformers            # not in requirements.txt: only this helper needs them
    python tools/local_llm_server.py --model Qwen/Qwen3-4B --port 8001 &
    LLM_BASE_URL=http://127.0.0.1:8001/v1 LLM_API_KEY=none LLM_MODEL=Qwen/Qwen3-4B make eval
"""
import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-4B")
ap.add_argument("--port", type=int, default=8001)
ap.add_argument("--max-new-tokens", type=int, default=900)
args = ap.parse_args()
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16).to("cuda").eval()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        try:
            prompt = tok.apply_chat_template(body["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except Exception:
            prompt = tok.apply_chat_template(body["messages"], tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        t0 = time.time()
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False)
        text = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"{enc['input_ids'].shape[1]} in, {out.shape[1] - enc['input_ids'].shape[1]} out, {time.time() - t0:.1f}s", flush=True)
        data = json.dumps({"id": "local", "object": "chat.completion", "model": args.model,
                           "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


print("serving", args.model, "on port", args.port, flush=True)
HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
