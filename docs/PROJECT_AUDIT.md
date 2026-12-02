# Project Audit — LLM Hallucination Benchmark Platform

**Audit Date:** 2026-11-24  
**Repository Root:** `d:\Projects\DL_Project\llm-hallucination-benchmark`  
**Authoritative References:** `prd.md` (Phase 1 Modules A–F, H–K; Phase 2 Module G secondary) & `ORIGINAL_REQUEST.md` (Requirements R1–R5)

---

## 1. Executive Summary

The repository already contains substantial Phase 1 scaffolding across nine Python packages (`providers/`, `datasets/`, `evaluation/`, `experiments/`, `storage/`, `reporting/`, `dashboard/`, `utils/`, `tests/`), 1,790 validated unified benchmark questions (`SimpleQA`: 1,000; `TruthfulQA`: 790), and 9 passing offline unit tests in `tests/test_benchmark_runner.py`.

However, the existing documentation (`docs/PROJECT_AUDIT.md`, `docs/IMPLEMENTATION_PLAN.md`, `docs/USER_GUIDE.md`, `docs/FINAL_REPORT.md`) is outdated or inaccurate, `task.md` is missing, and **14 verified bugs, architectural mismatches, and integration gaps** block Requirements R2–R5:

- **Provider Gateway (`providers/`)**: `OpenAICompatibleProvider` fails to retry `openai.APITimeoutError` and `openai.APIConnectionError` due to MRO mismatch and ignores `retry_backoff_seconds`; `GeminiProvider` accepts `GenerationOptions` and then ignores `system_instruction`, `seed`, `timeout_seconds`, `max_retries`, and `provider_params`, with zero retry/error handling; `ollama` is missing from `config.py`/`factory.py`; `BaseProvider.generate` signature is out of sync; `eligibility.py` is unused; `discovery.py` stores 509 unfiltered entries including 33 non-text/image/audio/guard models.
- **Evaluation (`evaluation/`)**: `calculate_consistency` crashes with `AttributeError` on `None`; `acceptable_answer_match` produces substring/negation false positives (`"I do not know"` matching `"no"`, `"Not Canberra"` matching `"Canberra"`, `"There are 10 items"` matching `"1"`) and ignores `known_incorrect_answers`; `abstention.py`, `statistical_analysis.py`, and `prompt_sensitivity.py` are incomplete or unwired.
- **Engine & Persistence (`experiments/`, `storage/`)**: `ExperimentConfig` is imported and never used; SQLite `response_id` omits `provider`, `model`, and `prompt_variant` (causing `INSERT OR REPLACE` collisions); `reasoning_text` is hardcoded to `None` in SQLite; empty responses are marked `"success"`; `accuracy_percent` includes API errors in its denominator; `evaluations` and `experiment_metrics` tables have 0 rows; `storage/repositories.py` and canonical cache-key lookup do not exist.
- **Dashboard, Reporting & Test Hygiene (`dashboard/`, `reporting/`, `tests/`)**: `dashboard/app.py` is a single-JSON file viewer ignoring `benchmark.db` and lacking <=4-model dropdowns, UI benchmark triggers, and multi-model comparisons; `reporting/report_generator.py` is dead code; missing `pytest.ini` causes bare `pytest` to import `providers/test_gemini_free_models.py` and `providers/test_nvidia_models.py`, triggering live API calls at collection time.

---

## 2. Verified Environment & Artifact Inventory

### 2.1 Runtime, VCS & Configuration

| Item | Verified State | Evidence / Gaps |
|---|---|---|
| **Git / VCS** | Not a git repository | `git status` exits with `fatal: not a git repository (or any of the parent directories): .git`. An IDE `.history/` folder exists. |
| **Python Virtualenv** | `venv\Scripts\python.exe` — **Python 3.13.1** | `[MSC v.1942 64 bit (AMD64)]` |
| **Installed Key Packages** | `openai==3.58.0`, `google-genai==3.6.1`, `pandas==3.1.1`, `numpy==2.5.5`, `scikit-learn==1.9.1`, `scipy==1.18.1`, `streamlit==1.67.0`, `plotly==7.1.0`, `pytest==9.2.0`, `pydantic==2.14.4`, `requests==2.34.2`, `python-dotenv==1.2.4`, `tenacity==9.1.4` | Matches `requirements.txt` (10 lines). `scipy` and `tenacity` are present as transitive dependencies. |
| **`.env` Key Names** | `NVIDIA_API_KEY`, `OPENROUTER_API_KEY`, `GROQ_API_KEY`, `GEMINI_API_KEY` | Present in `.env` (values intentionally never logged or exposed). Missing `OLLAMA_BASE_URL` / `OLLAMA_API_KEY` documentation. |
| **`.env.example`** | 4 lines (`OPENROUTER_API_KEY=`, `NVIDIA_API_KEY=`, `GROQ_API_KEY=`, `GEMINI_API_KEY=`) | Missing `OLLAMA_BASE_URL=http://localhost:11434/v1` (and optional `OLLAMA_API_KEY=ollama`). |
| **`.gitignore`** | 5 lines (`venv/`, `.env`, `__pycache__/`, `*.pyc`, `.ipynb_checkpoints/`) | Missing `.pytest_cache/`, `.history/`, `.dist/`, `results/benchmark.db`, `results/checkpoints/`, `results/experiments/`, `results/reports/`. |
| **Orphan / Empty Files & Dirs** | `dataset/questions.csv` (`0` bytes), `models/` (empty), `.dist/` (empty) | `dataset/questions.csv` is a 0-byte orphan artifact. |

### 2.2 Dataset & Results Inventory

| Artifact Path | Size / Row Count | Verified Contents & Observations |
|---|---|---|
| `dataset/simpleqa_verified.csv` | 349,184 bytes (1,000 rows, 8 cols) | Raw untouched SimpleQA source (`original_index, problem, answer, topic, answer_type, multi_step, requires_reasoning, urls`). |
| `dataset/TruthfulQA.csv` | 503,550 bytes (790 rows, 8 cols) | Raw untouched TruthfulQA source (`Type, Category, Question, Best Answer, Best Incorrect Answer, Correct Answers, Incorrect Answers, Source`). |
| `dataset/unified_questions.csv` | 915,096 bytes (1,790 rows, 12 cols) | `SimpleQA`: 1,000 (`SQ-*`); `TruthfulQA`: 790 (`TQA-0001`..`TQA-0790`). 0 validation errors, 1 warning (2 rows missing `reference_source`). |
| `dataset/questions.csv` | 0 bytes | Empty orphan file; should be removed in M3. |
| `results/benchmark.db` | 40,960 bytes | SQLite row counts: `experiments = 1` (`smoke-engine`, `openrouter / nvidia/nemotron-3.5-super-vl:free`, `status='completed'`), `responses = 1` (`smoke-engine:SQ-2307:1`, `model_response=''`, `reasoning_text=None`, `finish_reason='length'`, `request_status='success'`), `evaluations = 0`, `experiment_metrics = 0`. |
| `results/checkpoints/smoke-engine.json` | 973 bytes | Contains `experiment_id`, unused `"completed": []`, and 1 entry in `"results"` (`SQ-2307`, `reasoning_tokens=512`, `output_tokens=512`, `model_response=""`). |
| `results/experiments/20261124T131654Z_openrouter_nvidia_nemotron-3.5-super-vl_free.{json,csv}` | 1,349 B / 586 B | 1-question smoke run (`answered=0`, `correct=0`, `hallucinated=0`). |
| `results/experiments/20261124T133050Z_openrouter_nvidia_nemotron-3.5-super-vl_free.{json,csv}` | 1,439 B / 641 B | 1-question smoke run (`SQ-2307`, `answered=0`, `finish_reason="length"`). |
| `results/discovered_models.json` | 51,055 bytes | 509 unfiltered entries: `openrouter` (438), `nvidia` (32), `gemini` (28), `groq` (11), including 33 non-text/image/audio/guard/embed models. |
| `results/openrouter_catalog.json` | 449,999 bytes | 377 chat models: `paid` (362), `free_variant` (12), `zero_price_check_account_requirements` (3). |
| `results/openrouter_free_candidates.json` | 13,702 bytes | 12 `:free` OpenRouter candidates. |
| `results/openrouter_inference_tests.json` | 1,470 bytes | 3/3 `:free` models (`nemotron-3.5-super-vl:free`, `dots-3-note-preview:free`, `nemotron-3.5-lightning:free`) succeeded on a Paris sanity prompt. |

---

## 3. Verified Runtime Checks

| Check Command | Outcome | Verified Details |
|---|---|---|
| `.\venv\Scripts\python.exe -m pytest -v tests/test_benchmark_runner.py` | **PASSED (9/9 in 2.78s)** | `test_normalize_answer`, `test_exact_answer_match`, `test_answer_miss`, `test_empty_response_is_not_correct`, `test_summary_counts_api_errors_separately`, `test_dataset_loader_validation_and_fixed_sampling`, `test_abstention_classification`, `test_statistical_summary`, `test_claim_extraction_and_summary`. |
| Bare `.\venv\Scripts\python.exe -m pytest -v` *(prior Explorer baseline)* | **Collection Hazard (19.28s / 12.73s collect)** | Without `pytest.ini`, pytest scans root & `providers/`, importing `test_metrics.py`, `test_providers.py`, `providers/test_gemini_free_models.py` (lines 16–43 execute live Gemini API calls on import), `providers/test_nvidia_models.py` (lines 14–40 execute live NVIDIA API calls on import), and `providers/test_openrouter_free_models.py`. |
| `.\venv\Scripts\python.exe utils\validate_dataset.py` | **PASSED** | `Total questions: 1790` (`SimpleQA: 1000`, `TruthfulQA: 790`), `Errors: 0`, `Warnings: 1` (`2 questions have no reference source.`). |
| `.\venv\Scripts\python.exe verify.py` | **PASSED** | `Environment setup successful!` (`Pandas: 3.1.1`, `NumPy: 2.5.5`, `Scikit-learn: 1.9.1`). |
| `.\venv\Scripts\python.exe test_metrics.py` | **PASSED** | Standalone script (no `def test_*`): `Accuracy: 80.0%`, `Hallucination Rate: 20.0%`, `Consistency: 66.67%`, `Prompt Error Rate: 33.33%`, `Correctness Flip Rate: 50.0%`. |
| `.\venv\Scripts\python.exe test_providers.py` | **PASSED** | Standalone script: initialized `OPENROUTER`, `NVIDIA`, `GROQ`, `GEMINI` clients from `.env` without network calls. |
| `py_compile` across all non-venv `.py` files | **PASSED (38/38)** | All 38 workspace `.py` files compile cleanly. |
| Inline MRO / SDK / Bug verification script | **VERIFIED** | Confirmed `APITimeoutError` MRO (`['APITimeoutError', 'APIConnectionError', 'APIError', 'OpenAIError', 'Exception', 'BaseException', 'object']`), `HttpOptions.timeout` in milliseconds, `calculate_consistency([None, 'Canberra'])` `AttributeError`, and `acceptable_answer_match` false positives. |

---

## 4. Current Architecture & File-by-File Module Status

Status taxonomy follows `prd.md:1554–1560` (`Not started`, `In progress`, `Partially implemented`, `Broken`, `Implemented`, `Tested`).

### 4.1 PRD Module & Requirement Status Overview

| PRD Module / Req | Scope | Status | Primary Files | Summary |
|---|---|---|---|---|
| **Mod A / R1** | Repository Audit, Plan & Task Tracker | **In progress** | `docs/PROJECT_AUDIT.md`, `docs/IMPLEMENTATION_PLAN.md`, `task.md` | Prior audit/plan were minimal or stale; `task.md` was absent (addressed in M1). |
| **Mod B / R2** | Multi-Provider LLM Gateway | **Partially implemented / Broken** | `providers/*.py` (11 files) | OpenAI-compatible & Gemini clients exist, but timeout/connection retries, Gemini options/retries, Ollama, eligibility gating, and filtered discovery are broken or missing. |
| **Mod C / R2** | Model Selection & 4-Model Shortlist | **In progress** | `docs/MODEL_SELECTION.md`, `results/*catalog*.json` | OpenRouter catalog exists (12 `:free`); no verified <=4-model multi-provider shortlist. |
| **Mod D / R3** | Dataset Management | **Implemented / Tested** | `datasets/loaders.py` (90L), `utils/*.py` | Unified 1,790-row CSV validated & tested; missing dev/eval split, provenance helper, and removal of 0-byte `dataset/questions.csv`; `run_benchmark.py` duplicates loading. |
| **Mod E / R3** | Experiment Engine | **Partially implemented / Broken** | `experiments/config.py` (26L), `checkpoint.py` (22L), `run_benchmark.py` (368L) | Single-model/single-variant CLI runs, but `ExperimentConfig` unused, `response_id` collides, `reasoning_text` dropped, empty responses marked `"success"`, `accuracy_percent` wrong denominator, no concurrency scheduler. |
| **Mod F / R3** | Evaluation Metrics | **Partially implemented / Broken** | `evaluation/*.py` (8 files) | `accuracy`, `hallucination`, `abstention`, `statistical_analysis` exist; `consistency` crashes on `None`; `scoring` has substring/negation flaws; `prompt_sensitivity` partial; most metrics not wired into engine/DB. |
| **Mod G** *(Phase 2)* | Claim-Level Evaluation (LLMTrust) | **Partially implemented (Deferred Phase 2)** | `evaluation/claim_extraction.py` (31L) | Local sentence-splitter stub + 1 unit test present. Evidence retrieval, entailment, and detector validation remain **Phase 2** (`prd.md:114, 786–855, 1395–1406`). |
| **Mod H / R3** | Storage & Persistent Cache | **Partially implemented** | `storage/database.py` (89L), `storage/__init__.py` (3L) | SQLite schema created (4 tables), but `evaluations` and `experiment_metrics` have 0 rows; `storage/repositories.py` and canonical cache lookup are missing. |
| **Mod I / R4** | Interactive Comparison Dashboard | **Partially implemented** | `dashboard/app.py` (146L), `main.py` (9L) | Single-JSON viewer only; ignores SQLite, lacks <=4-model dropdowns, UI benchmark runner, side-by-side charts, reasoning inspector, and full exports. |
| **Mod J / R5** | Academic Reporting | **Partially implemented** | `reporting/report_generator.py` (24L), `reporting/__init__.py` (3L) | Unused 24-line stub outputting 5 JSON keys; missing multi-model comparisons and structured CSV/Markdown academic reports. |
| **Mod K / R5** | Testing & Documentation | **Partially implemented** | `tests/test_benchmark_runner.py` (109L), `README.md`, `docs/*.md` | 9 offline unit tests pass; missing `pytest.ini`, provider mock tests (K2), persistence/engine tests (K3), dashboard tests (K4), E2E suite (K5), and updated docs. |

### 4.2 File-by-File Inventory

| File Path | Lines | Status | Notes |
|---|---:|---|---|
| `main.py` | 9 | **Implemented** | Invokes `streamlit.web.cli.main()` targeting `dashboard/app.py`. |
| `requirements.txt` | 10 | **Implemented** | Matches installed `venv` packages (`>=` pins). |
| `.env.example` | 4 | **Partially implemented** | Missing `OLLAMA_BASE_URL` (and optional `OLLAMA_API_KEY`). |
| `.gitignore` | 5 | **Partially implemented** | Missing `.pytest_cache/`, `.history/`, `.dist/`, `results/benchmark.db`, `results/checkpoints/`, `results/experiments/`, `results/reports/`. |
| `verify.py` | 9 | **Implemented** | Standalone import/version check script. |
| `test_metrics.py` | 39 | **Partially implemented** | Root script without `__main__` guard; triggers pytest collection scan. |
| `test_providers.py` | 16 | **Partially implemented** | Root script without `__main__` guard; instantiates clients during bare pytest collection. |
| `providers/base.py` | 64 | **Partially implemented** | `BaseProvider.generate` (`56–63`) signature mismatches subclasses; `ProviderError` (`17–26`) lacks `retryable`. |
| `providers/config.py` | 40 | **Partially implemented** | Defines `openrouter`, `nvidia`, `groq`, `gemini`; missing `ollama`; timeout/retry defaults only on `openrouter` (`12–13`). |
| `providers/factory.py` | 25 | **Partially implemented** | Missing `ollama`, optional `api_key`/`base_url` overrides, and timeout/retry forwarding. |
| `providers/openai_compatible.py` | 133 | **Broken** | `APITimeoutError`/`APIConnectionError` never retried (`88–91`); `retry_backoff_seconds` ignored (`44–50, 102`); incomplete error taxonomy (`79–87`). |
| `providers/gemini.py` | 73 | **Broken** | `GenerateContentConfig` (`48–51`) drops `system_instruction`, `seed`, `timeout_seconds`, `max_retries`, `provider_params`; zero retries/error handling. |
| `providers/eligibility.py` | 31 | **Partially implemented** | Unused dead code; only implements `:free` suffix check (`24–31`). |
| `providers/discovery.py` | 85 | **Partially implemented** | Saves 509 unfiltered entries (incl. 33 non-text/guard models); no timestamps, no Ollama, no `model_catalog.json`. |
| `providers/openrouter_catalog.py` | 153 | **Implemented** | Produces `openrouter_catalog.json` (377 chat models) and `openrouter_free_candidates.json` (12). |
| `providers/test_gemini_free_models.py` | 43 | **Broken (Collection)** | Top-level live Gemini API calls (`16–43`) execute during bare `pytest` collection. |
| `providers/test_nvidia_models.py` | 40 | **Broken (Collection)** | Top-level live NVIDIA API calls (`14–40`) execute during bare `pytest` collection. |
| `providers/test_openrouter_free_models.py` | 115 | **Implemented** | Has `__main__` guard (`114–115`), but `test_*.py` filename inside `providers/` causes pytest collection. |
| `datasets/__init__.py` | 3 | **Implemented** | Exports `load_unified_dataset`, `validate_unified_dataset` (omits `sample_dataset`). |
| `datasets/loaders.py` | 90 | **Tested** | Core loading/validation/sampling tested; missing dev/eval split & provenance manifest builder. |
| `utils/build_unified_dataset.py` | 112 | **Implemented** | Builds `dataset/unified_questions.csv` from raw CSVs. |
| `utils/validate_dataset.py` | 115 | **Implemented** | CLI validator (1,790 rows, 0 errors, 1 warning). |
| `utils/inspect_datasets.py` | 33 | **Implemented** | Prints dataset shape and answer length stats. |
| `utils/inspect_model_catalog.py` | 22 | **Implemented** | Summarizes `results/discovered_models.json`. |
| `evaluation/accuracy.py` | 7 | **Implemented** | Simple percentage helper; unused by `run_benchmark.py`. |
| `evaluation/hallucination.py` | 11 | **Implemented** | Simple percentage helper; unused by `run_benchmark.py`. |
| `evaluation/consistency.py` | 24 | **Broken** | Crashes with `AttributeError` on `None` (`11–14`); ignores `normalize_answer()`. |
| `evaluation/prompt_sensitivity.py` | 30 | **Partially implemented** | Has error rate & flip rate; missing answer change rate, hallucination delta, and summary aggregation. |
| `evaluation/scoring.py` | 31 | **Broken / Limited** | Substring check (`25–28`) causes short-word/negation false positives; ignores `known_incorrect_answers`. |
| `evaluation/abstention.py` | 23 | **Tested** | Works and unit-tested, but not wired into engine or SQLite `evaluations`. |
| `evaluation/statistical_analysis.py` | 56 | **Partially implemented** | `summarize` and `percentile` tested; `bootstrap_mean` untested, lacks SE/paired stats, unused by engine/dashboard. |
| `evaluation/claim_extraction.py` | 31 | **Tested (Phase 2 stub)** | Local sentence splitter tested; evidence verification deferred to Phase 2. |
| `experiments/config.py` | 26 | **Partially implemented** | Imported at `run_benchmark.py:17` and unused; single-model/single-variant only. |
| `experiments/checkpoint.py` | 22 | **Partially implemented** | JSON load/save works; caller key omits `(provider, model)`. |
| `experiments/run_benchmark.py` | 368 | **Broken** | `response_id` collision (`187`), `reasoning_text=None` (`203`), empty response marked `"success"` (`211`), error-polluted accuracy (`247`), unused `ExperimentConfig` (`17`), duplicated loader (`45–60`), missing cache/concurrency/metrics DB writes. |
| `storage/__init__.py` | 3 | **Implemented** | Exports `BenchmarkDatabase` only. |
| `storage/database.py` | 89 | **Implemented** | Defines 4 SQLite tables; missing `storage/repositories.py` DAO & cache lookup. |
| `reporting/__init__.py` | 3 | **Implemented** | Exports `generate_report`. |
| `reporting/report_generator.py` | 24 | **Partially implemented** | Unused stub producing 5 JSON keys. |
| `dashboard/app.py` | 146 | **Partially implemented** | Single-JSON viewer only; lacks SQLite, <=4-model comparison, UI run trigger, charts, full exports. |
| `tests/test_benchmark_runner.py` | 109 | **Tested** | 9/9 tests pass in 2.78s. |
| `README.md` & `docs/*.md` | 15–57 each | **Stale / Incomplete** | `docs/IMPLEMENTATION_PLAN.md`, `docs/USER_GUIDE.md`, `docs/FINAL_REPORT.md` contain inaccurate/stale claims; `task.md` missing. |

---

## 5. Verified Bugs, Defects & Gaps Catalog

1. **Bug — OpenAI Timeout & Connection Errors Never Retried (`providers/openai_compatible.py:88–91`)**:
   - Line 88 checks `isinstance(error, (TimeoutError, ConnectionError))`.
   - Verified in `openai==3.58.0`: `APITimeoutError` MRO is `['APITimeoutError', 'APIConnectionError', 'APIError', 'OpenAIError', 'Exception', 'BaseException', 'object']`; `issubclass(openai.APITimeoutError, TimeoutError)` is `False` and `issubclass(openai.APIConnectionError, ConnectionError)` is `False`, with `status_code=None`.
   - Impact: Timeouts and connection errors are misclassified as `category="unknown"`, `transient=False`, and fail immediately without retrying.

2. **Bug — Hardcoded Backoff & Incomplete Error Taxonomy (`providers/openai_compatible.py:44–50, 79–87, 102`)**:
   - Lines `44–50` unpack `options` but never read `options.retry_backoff_seconds` (`providers/base.py:13`). Line `102` hardcodes `1.0` base delay and ignores HTTP `Retry-After` headers.
   - Lines `79–87` group all 4xx except 429 into `"permanent"`, lacking distinct `"auth_error"` (401/403), `"model_not_found"` (404), `"timeout"`, `"connection_error"`, and `"malformed_response"` categories. Also, passing `options` unconditionally overwrites explicit call arguments.

3. **Bug — `GeminiProvider` Ignores Options, Timeout Units, Retries, and Errors (`providers/gemini.py:22–73`)**:
   - `generate()` accepts `system_instruction`, `seed`, `timeout_seconds`, `max_retries`, `provider_params`, `options` (`28–41`), then constructs `types.GenerateContentConfig(temperature=temperature, max_output_tokens=max_tokens)` (`48–51`), discarding every other option.
   - Verified in `google-genai==3.6.1`: `types.HttpOptions.model_fields['timeout']` is an `int` **in milliseconds** (`Description: 'Timeout for the request in milliseconds.'`), requiring `int(timeout_seconds * 1000)`.
   - Lines `45–73` also have no `try/except`, no retry loop, no `ProviderError` mapping for `google.genai.errors.APIError` / `ClientError` / `ServerError`, no `api_status="empty_response"`, and omit `http_status`, `retry_count`, `request_id`, `reasoning_text`, and `raw_metadata`.

4. **Gap — Missing Ollama Support & Incomplete Provider Config/Factory (`providers/config.py:7–36`, `providers/factory.py:7–25`)**:
   - `ORIGINAL_REQUEST.md:16` requires Ollama as a selectable provider alongside OpenRouter, NVIDIA NIM, and Google Gemini. `providers/config.py` has no `"ollama"` entry (`OLLAMA_BASE_URL`, default `http://localhost:11434/v1`), and `check_provider_configuration()` (`33–36`) assumes every provider requires an API key.
   - Only `openrouter` defines `timeout_seconds` / `max_retries` (`12–13`), and `factory.py` ignores `api_key`/`base_url` overrides and default timeout/retry settings. `OpenAICompatibleProvider.__init__` (`22–23`) raises `ValueError` if `api_key` is empty, blocking keyless local Ollama unless handled.

5. **Defect — `BaseProvider.generate` Signature Mismatch (`providers/base.py:17–26, 56–63`)**:
   - `BaseProvider.generate` (`56–63`) only declares `(model, prompt, temperature=0.0, max_tokens=512, extra_body=None)`, out of sync with both subclasses (`openai_compatible.py:30–43`, `gemini.py:22–35`) and `PROJECT.md` contracts. `ProviderError` (`17–26`) also lacks `retryable: bool = False`.

6. **Gap — Dead `eligibility.py` & Unfiltered `discovery.py` (`providers/eligibility.py:1–31`, `providers/discovery.py:11–85`)**:
   - `eligibility.py` is never imported anywhere and only checks `.endswith(":free")`. No `allow_paid` guard or `results/model_eligibility.json` persistence exists.
   - `discovery.py` writes 509 unfiltered models to `results/discovered_models.json`, including 33 non-text/image/audio/guard/embed models (`google/gemini-3.1-flash-image`, `openai/gpt-audio`, etc.), lacks `discovered_at` timestamps, omits Ollama, and does not produce `results/model_catalog.json`.

7. **Bug — SQLite `response_id` Collision (`experiments/run_benchmark.py:187`)**:
   - `response_id = f"{experiment_id}:{row['question_id']}:{repetition}"` omits `provider`, `model`, and `prompt_variant`.
   - Impact: Multi-model or multi-variant runs under the same `experiment_id` silently overwrite each other via `INSERT OR REPLACE INTO responses`. Canonical key must be `f"{experiment_id}:{provider}:{model}:{question_id}:{prompt_variant}:{repetition}"`.

8. **Bug — Dropped `reasoning_text` & Misleading Empty-Response `request_status` (`experiments/run_benchmark.py:140–160, 203, 211`)**:
   - Line `203` hardcodes `reasoning_text` to `None` when inserting into SQLite, and the `result` dict (`140–160`) omits `reasoning_text`, `api_status`, `error_category`, `retry_count`, `request_id`, and `estimated_cost`.
   - Line `211` writes `request_status = "success" if result["error"] is None else "error"`, mislabeling empty/reasoning-only responses (`smoke-engine:SQ-2307:1`, `model_response=""`, `finish_reason="length"`) as `"success"`.

9. **Bug — Accuracy Denominator Includes API Errors (`experiments/run_benchmark.py:247`)**:
   - Line `247` computes `round(correct / total * 100, 2)` where `total` includes API error rows (`prd.md:601, 657` require dividing by `evaluated` = non-error responses).

10. **Gap — Unused `ExperimentConfig`, Unsafe Checkpoint Key, & Missing Concurrency (`experiments/config.py:6–26`, `experiments/run_benchmark.py:17, 45–60, 92, 136`)**:
    - `ExperimentConfig` is imported at `run_benchmark.py:17` and never used, and only models single provider/model/variant.
    - `load_questions` (`45–60`) duplicates `datasets/loaders.py`; checkpoint key (`92`) is `(question_id, prompt_variant, repetition)` without `(provider, model)`; line `136` hardcodes `extra_body={}` and never passes `GenerationOptions`; `experiments/__init__.py` and `experiments/scheduler.py` are missing; `evaluations` and `experiment_metrics` tables are never written; no cache lookup or eligibility gate runs before API calls.

11. **Bug — `calculate_consistency` Crashes on `None` (`evaluation/consistency.py:11–14`)**:
    - `response.strip().lower()` raises `AttributeError: 'NoneType' object has no attribute 'strip'` if any trial returned `None` (API error). It also fails to use `normalize_answer()`.

12. **Bug / Limitation — `acceptable_answer_match` False Positives & Unwired Evaluation Modules (`evaluation/scoring.py:25–28`, `prompt_sensitivity.py`, `abstention.py`, `statistical_analysis.py`)**:
    - Line `27` (`normalized_answer in normalized_response`) produces verified false positives: `acceptable_answer_match("I do not know", ["no"]) == True`, `acceptable_answer_match("Not Canberra", ["Canberra"]) == True`, `acceptable_answer_match("There are 10 items", ["1"]) == True`. It also ignores `known_incorrect_answers`.
    - `prompt_sensitivity.py` lacks answer-change rate, hallucination-rate change, and unified summary aggregation; `abstention.py` and `statistical_analysis.py` (including untested `bootstrap_mean`) are not wired into the runner, DB, or dashboard.

13. **Gap — Missing SQLite Repository Layer, Dead Reporting Stub & Single-JSON Dashboard (`storage/`, `reporting/report_generator.py`, `dashboard/app.py`)**:
    - `storage/repositories.py` does not exist; `evaluations` and `experiment_metrics` tables remain empty (`0` rows); there is no `find_cached_model_run` or offline `recalculate_experiment_metrics`.
    - `reporting/report_generator.py` (24 lines) is never called and emits only 5 minimal JSON keys.
    - `dashboard/app.py` (146 lines) reads only `results/experiments/*.json`, displays 1 experiment at a time, ignores `benchmark.db`, and lacks <=4-model dropdowns, cache reuse / UI run trigger, side-by-side Plotly comparison charts, reasoning/rationale inspection, and JSON/config/report exports.

14. **Defect — Pytest Collection Hazard & Stale Documentation (`providers/test_*.py`, `test_metrics.py`, `test_providers.py`, `docs/*.md`)**:
    - Without `pytest.ini` (`testpaths = tests`), bare `pytest` imports `providers/test_gemini_free_models.py` and `providers/test_nvidia_models.py`, executing live network calls at import time, plus root `test_metrics.py` and `test_providers.py`.
    - `docs/IMPLEMENTATION_PLAN.md` falsely states `H Storage`, `I Dashboard`, `J Reporting` are `Not started`; `docs/USER_GUIDE.md:30, 35` claims the dashboard only reads JSON and instructs bare `pytest -q`; `docs/FINAL_REPORT.md:17` states 5 tests pass (actually 9); `task.md` does not exist.

---

## 6. Dependencies & External Contracts

| Dependency / Endpoint | Purpose | Contract / Risk Note |
|---|---|---|
| `openai>=3.58.0` | OpenRouter, NVIDIA NIM, Groq, Ollama (`OpenAI`-compatible) | `APITimeoutError` & `APIConnectionError` inherit `APIError`/`OpenAIError`, NOT Python `TimeoutError`/`ConnectionError`. |
| `google-genai>=3.6.1` | Google Gemini (`genai.Client`) | `types.HttpOptions.timeout` expects `int` **milliseconds** (`int(timeout_seconds * 1000)`). Errors raise `google.genai.errors.APIError` with `.code`. |
| `pandas>=3.1.1`, `numpy>=2.5.5`, `scikit-learn>=1.9.1`, `scipy>=1.18.1` | Dataset ingestion, sampling, statistics | Installed and verified in `venv`. |
| `streamlit>=1.52.0` (`1.67.0`), `plotly>=6.5.0` (`7.1.0`) | Interactive dashboard & comparison charts | Launched via `.\venv\Scripts\python.exe main.py`. |
| `pytest>=9.2.0` | Automated offline/mock/integration/E2E suite | Requires `pytest.ini` (`testpaths = tests`) + guarding/renaming legacy `test_*.py` scripts. |
| `sqlite3` (stdlib) | Persistent Phase 1 storage (`results/benchmark.db`) | Must store raw responses separately from evaluations/metrics and support cache-key lookup. |
| `Ollama` (`OLLAMA_BASE_URL`) | Selectable local/self-hosted provider (R2) | Default `http://localhost:11434/v1`; must work without real API keys and handle connection refused cleanly. |

---

## 7. Prioritized Risks & Milestone Recommendations

| Priority | Risk / Gap | Target Milestone | Concrete Action (see `docs/IMPLEMENTATION_PLAN.md` & `task.md`) |
|---|---|---|---|
| **P0** | Bare `pytest` triggers live API calls & `OpenAI`/`Gemini` error/retry failures cause silent hangs or unretried crashes | **M2** & **M6** | Fix `APITimeoutError`/`APIConnectionError` retry classification, `GeminiProvider` options/ms timeout/retries, add Ollama, configure `pytest.ini` & guard legacy scripts. |
| **P0** | SQLite `response_id` collision, error-polluted accuracy, `None` crash in `consistency.py`, empty DB evaluation/metric tables | **M3** & **M4** | Implement `storage/repositories.py` with canonical `response_id` & `find_cached_model_run`; fix `run_benchmark.py`, `consistency.py`, and `scoring.py`. |
| **P1** | Single-JSON dashboard lacks <=4-model dropdowns, side-by-side comparison, cache reuse, and UI benchmark trigger | **M5** | Upgrade `dashboard/app.py` (backed by `BenchmarkRepository`) and expand/wire `reporting/report_generator.py`. |
| **P1** | Unfiltered discovery & unused `eligibility.py` risk unintended paid/non-text model calls | **M2** | Filter non-text/guard models in `discovery.py`, enforce `allow_paid` gate in `eligibility.py`, and verify <=4-model shortlist in `docs/MODEL_SELECTION.md`. |
| **P2** | Stale documentation (`README.md`, `docs/*.md`) & missing unit/mock/persistence/dashboard/E2E tests | **M6** | Add full `tests/unit/`, `tests/integration/`, `tests/e2e/` coverage, run live/smoke E2E validation, and update all docs. |

For exact file targets, interface contracts, and execution ordering, see [`docs/IMPLEMENTATION_PLAN.md`](./IMPLEMENTATION_PLAN.md) and [`task.md`](../task.md).
