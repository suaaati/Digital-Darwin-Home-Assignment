PY ?= python
OUT ?= out
export DATA_DB ?= data/vridhi.db
export DOCS_DIR ?= data/docs

.PHONY: install data run eval eval-mock test clean

install:
	$(PY) -m pip install -r requirements.txt

data:            ## regenerate the made-up database, invoice texts and test cases
	$(PY) data/generate_data.py

run:             ## run the sample cases with the model from LLM_BASE_URL / LLM_API_KEY / LLM_MODEL
	$(PY) -m app.run --input data/cases.jsonl --output $(OUT)/

eval:            ## run the 20 test cases and write eval/results.json
	$(PY) -m eval.run_eval --cases data/eval_cases.jsonl --output eval/

eval-mock:       ## same, with the offline stand-in model (no network, no key) -> eval/results_mock.json
	LLM_BASE_URL=mock://heuristic $(PY) -m eval.run_eval --cases data/eval_cases.jsonl --output eval/ --name results_mock.json

test:            ## unit tests (rules, servers, runtime) - offline
	LLM_BASE_URL=mock://heuristic $(PY) -m pytest -q tests

clean:
	rm -rf $(OUT) eval/out .pytest_cache
