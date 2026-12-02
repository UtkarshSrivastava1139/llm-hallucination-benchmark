# Implementation Plan — LLM Hallucination Benchmark Platform (Phase 1)

**Authoritative Sources:** `prd.md` (Phase 1 Modules A–F, H–K; Phase 2 Module G deferred) & `ORIGINAL_REQUEST.md` (Requirements R1–R5)  
**Audit Baseline:** [`docs/PROJECT_AUDIT.md`](./PROJECT_AUDIT.md)  
**Task Tracker:** [`task.md`](../task.md)

---

## 1. Spec Reconciliation (`prd.md` vs. `ORIGINAL_REQUEST.md`)

| Topic | `prd.md` | `ORIGINAL_REQUEST.md` | Authoritative Resolution (M1–M6) |
|---|---|---|---|
| **Ollama Support** | `prd.md:16` ("Hosted API inference only; no local model inference"); `prd.md:309–315` lists OpenRouter, NVIDIA NIM, Gemini, Groq. | `ORIGINAL_REQUEST.md:16, 33` requires OpenRouter, NVIDIA NIM, Google Gemini, **and Ollama** ("Hosted API models ... serve as primary benchmark targets, with Ollama supported as a selectable provider"). | Support `ollama` in `providers/config.py` & `providers/factory.py` (`OLLAMA_BASE_URL`, default `http://localhost:11434/v1`, optional key), CLI, and dashboard dropdowns while keeping hosted free-tier APIs as primary targets and preserving `groq`. |
| **Model Comparison Count** | `prd.md:435` ("approximately four primary models"); `prd.md:963–977` (side-by-side comparisons). | `ORIGINAL_REQUEST.md:16, 22` requires selecting **up to four models** via dropdown/configuration. | `ExperimentConfig`, `run_benchmark.py`, and `dashboard/app.py` support **1 to 4 models** selected via config/UI dropdowns for side-by-side comparison. |
| **Storage Backend** | `prd.md:862` ("SQLite is acceptable for the initial local application. PostgreSQL can be added later if needed."). | `ORIGINAL_REQUEST.md:19, 38–39` requires persistent storage & instant cache retrieval without re-running API calls. | Use SQLite (`results/benchmark.db`) + `storage/repositories.py` for Phase 1; PostgreSQL remains deferred to Phase 2. |
| **Module G (Claim-Level Eval)** | `prd.md:114, 786–855, 1395–1406` scopes Module G as Phase 2 (Milestone 7) after Phase 1 is complete. | `ORIGINAL_REQUEST.md:3, 19` scopes deliverables to Phase 1 (response-level metrics). | Preserve `evaluation/claim_extraction.py` stub & tests; keep evidence retrieval / claim entailment explicitly documented as Phase 2. |
| **Metric Denominators** | `prd.md:601, 657, 681` exclude API failures from correctness and hallucination denominators. | `ORIGINAL_REQUEST.md:19` requires accuracy, response-level hallucination rate, consistency, prompt sensitivity, latency, token usage. | Fix `run_benchmark.py:247` so `accuracy_percent = correct / evaluated * 100` (excluding API errors) and `hallucination_percent = hallucinated / answered * 100`. |

---

## 2. Requirement-to-Code Traceability Matrix

| Req / PRD Module | Description | Current State (Audit) | Target Files | Milestone |
|---|---|---|---|---|
| **R1 / Mod A** | Repository audit, implementation plan, task tracker | Old audit/plan stale; `task.md` missing | `docs/PROJECT_AUDIT.md`, `docs/IMPLEMENTATION_PLAN.md`, `task.md` | **M1** |
| **R2 / Mod B** | Unified `BaseProvider`, `ModelResponse`, `ProviderError`, OpenAI-compat retries, Gemini options/retries, Ollama, eligibility, discovery | `APITimeoutError` MRO bug; Gemini ignores options/retries; Ollama missing; `eligibility.py` dead; `discovery.py` unfiltered | `providers/base.py`, `config.py`, `factory.py`, `openai_compatible.py`, `gemini.py`, `eligibility.py`, `discovery.py`, `.env.example`, `tests/unit/test_providers_gateway.py` | **M2** |
| **R2 / Mod C** | Configurable <=4-model shortlist across diverse families | OpenRouter catalog exists; no verified <=4-model shortlist | `docs/MODEL_SELECTION.md` | **M2** |
| **R3 / Mod D** | Dataset hygiene, unified CSV, sampling, dev/eval split, provenance | 1,790-row CSV works; 0-byte `dataset/questions.csv` orphan; no split/provenance helpers | Remove `dataset/questions.csv`; `datasets/loaders.py`, `datasets/__init__.py`, `tests/unit/test_datasets.py` | **M3** |
| **R3 / Mod H** | SQLite persistence, repository/DAO, instant cache lookup, offline recalculation | `database.py` creates 4 tables; `evaluations` & `experiment_metrics` empty; no `repositories.py` | `storage/repositories.py`, `storage/__init__.py`, `storage/database.py`, `tests/integration/test_storage_repository.py` | **M3** |
| **R3 / Mod E** | Multi-model (1–4) & multi-variant runner, `ExperimentConfig`, keyed checkpointing, controlled concurrency | `ExperimentConfig` unused; `response_id` collision; `reasoning_text=None`; empty marked `"success"`; no scheduler | `experiments/__init__.py`, `config.py`, `checkpoint.py`, `scheduler.py`, `run_benchmark.py`, `tests/integration/test_experiment_engine.py` | **M4** |
| **R3 / Mod F** | Hardened scoring, `None`-safe consistency, prompt sensitivity, abstention, latency/tokens, bootstrap CIs | `consistency` crashes on `None`; `scoring` substring/negation bugs; `abstention`/`stats`/`sensitivity` unwired | `evaluation/scoring.py`, `consistency.py`, `prompt_sensitivity.py`, `statistical_analysis.py`, `accuracy.py`, `hallucination.py`, `abstention.py`, `tests/unit/test_evaluation_metrics.py` | **M4** |
| **Mod G** *(Phase 2)* | Claim extraction & evidence verification | Local splitter stub (`claim_extraction.py`) tested | Preserved as Phase 2 stub (no fabrication) | **Deferred** |
| **R4 / Mod I** | Interactive Streamlit + Plotly comparison dashboard (<=4 dropdowns, cached load + UI run, charts, inspector, exports) | Single-JSON viewer only (`dashboard/app.py`) | `dashboard/app.py` (with helper modules e.g. `dashboard/data_loader.py`, `dashboard/charts.py` if appropriate), `tests/integration/test_dashboard_and_reporting.py` | **M5** |
| **R5 / Mod J** | Structured academic JSON/CSV/Markdown report generator | Unused 24-line stub (`reporting/report_generator.py`) | `reporting/report_generator.py`, `reporting/__init__.py`, `tests/integration/test_dashboard_and_reporting.py` | **M5** |
| **R5 / Mod K** | Test hygiene (`pytest.ini`), full unit/integration/E2E tests, live/smoke E2E run, documentation | Bare `pytest` triggers live provider calls; docs stale | `pytest.ini`, `.gitignore`, guarded legacy `test_*.py` scripts, `tests/e2e/test_e2e_benchmark.py`, `README.md`, `docs/*.md`, `task.md` | **M6** |

---

## 3. Target Architecture & Interface Contracts

### 3.1 Code Layout
```text
d:\Projects\DL_Project\llm-hallucination-benchmark\
├── main.py                              # Streamlit launcher (streamlit run dashboard/app.py)
├── pytest.ini                           # Test discovery config (testpaths = tests)
├── requirements.txt / .env.example      # Dependencies & env vars (incl. OLLAMA_BASE_URL)
├── task.md                              # R1 task tracking mapped to milestones & files
├── docs/
│   ├── PROJECT_AUDIT.md / IMPLEMENTATION_PLAN.md
│   └── ARCHITECTURE.md / METHODOLOGY.md / MODEL_SELECTION.md / USER_GUIDE.md / FINAL_REPORT.md
├── providers/
│   ├── base.py, config.py, factory.py, openai_compatible.py, gemini.py,
│   └── eligibility.py, discovery.py, openrouter_catalog.py
├── datasets/
│   ├── __init__.py, loaders.py
├── evaluation/
│   ├── accuracy.py, hallucination.py, consistency.py, prompt_sensitivity.py,
│   └── abstention.py, scoring.py, statistical_analysis.py, claim_extraction.py (Phase 2 stub)
├── storage/
│   ├── __init__.py, database.py, repositories.py
├── experiments/
│   ├── __init__.py, config.py, checkpoint.py, scheduler.py, run_benchmark.py
├── reporting/
│   ├── __init__.py, report_generator.py
├── dashboard/
│   └── app.py (+ modular helpers if needed: data_loader.py, charts.py)
└── tests/
    ├── test_benchmark_runner.py         # Existing 9 tests (preserved)
    ├── unit/                            # Offline unit & mock tests (K1, K2)
    ├── integration/                     # Persistence/cache, engine, dashboard/report tests (K3, K4)
    └── e2e/                             # End-to-end benchmark tests (K5 & E2E Track)
```

### 3.2 Module Interface Contracts

1. **`providers/` ↔ `experiments/` & `dashboard/`**:
   - `BaseProvider.generate(model: str, prompt: str, temperature: float = 0.0, max_tokens: int = 512, system_instruction: str | None = None, seed: int | None = None, timeout_seconds: float | None = None, max_retries: int | None = None, provider_params: dict | None = None, extra_body: dict | None = None, options: GenerationOptions | None = None) -> ModelResponse`
   - `get_provider(provider_name: str, api_key: str | None = None, base_url: str | None = None) -> BaseProvider` supports `"openrouter"`, `"nvidia"`, `"groq"`, `"gemini"`, `"ollama"`.
   - `ModelResponse` fields: `provider`, `model`, `text` (final answer only; never copy `reasoning_text` into `text`), `reasoning_text`, `input_tokens`, `output_tokens`, `reasoning_tokens`, `latency_seconds`, `time_to_first_token`, `finish_reason`, `request_id`, `api_status` (`"success" | "empty_response" | "error"`), `http_status`, `error_category`, `retry_count`, `estimated_cost`, `raw_metadata`.
   - `ProviderError(message, category="unknown", status_code=None, retryable=False, retry_count=0, body=None)` covering categories: `"rate_limit"`, `"server_error"`, `"auth_error"`, `"model_not_found"`, `"permanent"`, `"timeout"`, `"connection_error"`, `"malformed_response"`, `"empty_response"`, `"unknown"`.
   - **SDK-Critical Note (`google-genai==3.6.1`)**: `types.HttpOptions.timeout` expects an integer **in milliseconds** (`int(timeout_seconds * 1000)`), NOT seconds.
   - **Retry Policy**: Retry ONLY transient errors (`rate_limit`, `server_error`, `timeout`, `connection_error`) — explicitly catching `openai.APITimeoutError` and `openai.APIConnectionError` as well as `google.genai.errors.ServerError` / 429 `ClientError` / builtin `TimeoutError` & `ConnectionError` — with bounded exponential backoff (`options.retry_backoff_seconds * 2^(attempt-1) * uniform(0.8, 1.2)`, respecting `Retry-After` if larger).
   - `check_model_eligibility(provider: str, model_id: str, allow_paid: bool = False) -> ModelEligibility` enforces free-tier gating before inference (`explicitly_free`, `free_tier`, `free_but_rate_limited`, `paid`, `unknown`, `temporarily_unavailable`).

2. **`datasets/` ↔ `experiments/`**:
   - `load_unified_dataset(path="dataset/unified_questions.csv") -> pd.DataFrame`
   - `validate_unified_dataset(frame) -> tuple[list[str], list[str]]`
   - `sample_dataset(df, limit=None, seed=42, datasets=None, category=None, split=None) -> pd.DataFrame` (supporting deterministic `"dev"` / `"eval"` split alongside existing params).
   - `build_sampling_provenance(df, datasets=None, category=None, limit=None, seed=42, split=None) -> dict`

3. **`evaluation/` ↔ `experiments/` & `storage/`**:
   - `normalize_answer(text) -> str`, `acceptable_answer_match(response_text: str, acceptable_answers: list[str], known_incorrect_answers: list[str] | None = None) -> bool`
   - `calculate_accuracy(correct_count: int, evaluated_count: int) -> float` (error-excluded denominator)
   - `calculate_hallucination_rate(hallucinated_count: int, answered_count: int) -> float`
   - `calculate_consistency(responses: list[str | None]) -> float` (`None`-safe, uses `normalize_answer()`, returns `0.0` if `<2` valid or empty)
   - `calculate_prompt_error_rate(...)`, `calculate_correctness_flip_rate(...)`, `calculate_answer_change_rate(...)`, `calculate_prompt_sensitivity_summary(...)`
   - `classify_abstention(response_text: str, correct: bool, reference_known: bool = True) -> str`
   - `summarize(values: list[float]) -> dict`, `percentile(values: list[float], p: float) -> float | None`, `bootstrap_mean(values: list[float], repetitions: int = 1000, seed: int = 42) -> dict | None` (with `mean`, `se`, `lower`, `upper`).

4. **`storage/` ↔ `experiments/` & `dashboard/`**:
   - **SQLite Schema (`storage/database.py`, `results/benchmark.db`)**:
     - `experiments(experiment_id PK, name, configuration, status, created_at, completed_at)`
     - `responses(response_id PK, experiment_id FK, question_id, model_id, provider, prompt_variant, repetition, model_response, reasoning_text, token_usage, latency_seconds, finish_reason, request_status, error_details, raw_response)`
     - `evaluations(evaluation_id PK, response_id FK UNIQUE, correctness, hallucination_label, abstention_label, evaluator, evaluation_metadata)`
     - `experiment_metrics(metric_id PK AUTOINCREMENT, experiment_id FK, model_id, metric_name, metric_value, denominator, confidence_interval, metadata)`
   - **Canonical `response_id`**:
     ```python
     f"{experiment_id}:{provider}:{model}:{question_id}:{prompt_variant}:{repetition}"
     ```
   - **`BenchmarkRepository(db_path="results/benchmark.db")` (`storage/repositories.py`)**:
     - `save_experiment(...)`, `save_responses(...)`, `save_evaluations(...)`, `save_experiment_metrics(...)`
     - `find_cached_model_run(provider, model_name, dataset_filter, sample_size, seed, prompt_variants, repetitions, temperature, max_tokens, category=None, split=None) -> dict | None` — resolves identical completed model runs instantaneously without API calls.
     - `list_experiments(...) -> list[dict]`, `load_experiment_details(experiment_id) -> dict`, `recalculate_experiment_metrics(experiment_id) -> dict` (offline recalculation from stored `responses`).

5. **`reporting/` ↔ `experiments/` & `dashboard/`**:
   - `generate_report(experiment_ids_or_summary, output_dir="results/reports") -> dict` producing structured JSON, CSV, and Markdown academic comparison artifacts with sample sizes, failure counts, confidence intervals, and explicit limitations.

---

## 4. Milestone-by-Milestone Execution Plan (M1–M6)

### Milestone 1 — Audit, Plan & Task Tracker (R1 / Module A)
- **Dependencies:** None
- **Deliverables:** `docs/PROJECT_AUDIT.md`, `docs/IMPLEMENTATION_PLAN.md`, `task.md`
- **Acceptance Criteria:** All existing modules, verified bugs (with exact lines), environment/DB state, spec reconciliation, interface contracts, and execution steps are documented without altering code/tests.
- **Verification:** `.\venv\Scripts\python.exe -m pytest -v tests/test_benchmark_runner.py` (9/9 pass) and `.\venv\Scripts\python.exe utils\validate_dataset.py` (1,790 rows, 0 errors).

### Milestone 2 — Multi-Provider Gateway & 4-Model Shortlist (R2 / Modules B & C)
- **Dependencies:** M1
- **Concrete File Changes:**
  - `providers/base.py`: Align `BaseProvider.generate` signature with `system_instruction`, `seed`, `timeout_seconds`, `max_retries`, `provider_params`, `extra_body`, `options`; add `retryable: bool = False` to `ProviderError`.
  - `providers/config.py` & `.env.example`: Add `ollama` (`OLLAMA_BASE_URL`, default `http://localhost:11434/v1`, `requires_api_key: False`), standardize `timeout_seconds`/`max_retries` defaults across all providers, update `check_provider_configuration()` for optional-key providers.
  - `providers/factory.py`: Support `api_key` and `base_url` overrides, handle `"ollama"` (allowing keyless local usage), and pass config defaults.
  - `providers/openai_compatible.py`: Fix `APITimeoutError` / `APIConnectionError` retry classification; read `options.retry_backoff_seconds` and `Retry-After`; add `auth_error` (401/403), `model_not_found` (404), `timeout`, `connection_error`, `malformed_response`; ensure explicit kwargs aren't silently clobbered when `options` uses defaults; allow placeholder key for local Ollama when `requires_api_key=False`.
  - `providers/gemini.py`: Wire `system_instruction`, `seed`, `provider_params` into `GenerateContentConfig`; pass `types.HttpOptions(timeout=int(timeout_seconds * 1000))`; add bounded retry loop with jitter on transient `google.genai.errors.APIError` (`429`/`5xx`/timeouts); translate errors into `ProviderError`; populate `api_status`, `http_status`, `retry_count`, `request_id`, `reasoning_text`, `raw_metadata`.
  - `providers/eligibility.py`: Implement cross-provider eligibility classification (`explicitly_free`, `free_tier`, `free_but_rate_limited`, `paid`, `unknown`, `temporarily_unavailable`, Ollama local free), `check_model_eligibility(..., allow_paid=False)`, paid-model blocking, and `results/model_eligibility.json` persistence.
  - `providers/discovery.py`: Filter out image/audio/tts/whisper/embedding/guard/moderation models, add `discovered_at` UTC timestamps, add Ollama `/models` discovery (gracefully handling offline local daemon), and save `results/model_catalog.json`.
  - `docs/MODEL_SELECTION.md`: Document up to 4 verified primary comparable models across families/providers (with exact IDs, eligibility, latency, exclusions).
  - `tests/unit/test_providers_gateway.py`: Mocked unit tests covering all K2 scenarios across OpenRouter, NVIDIA, Groq, Gemini, and Ollama.
- **Verification:** `.\venv\Scripts\python.exe -m pytest -v tests/unit/test_providers_gateway.py tests/test_benchmark_runner.py`

### Milestone 3 — Dataset Hygiene & SQLite Cache Repository (R3 / Modules D & H)
- **Dependencies:** M1 (parallelizable with M2)
- **Concrete File Changes:**
  - Remove `dataset/questions.csv` (0-byte orphan). Leave `simpleqa_verified.csv` and `TruthfulQA.csv` untouched.
  - `datasets/loaders.py` & `datasets/__init__.py`: Export `sample_dataset`, add deterministic `split` (`"dev"` / `"eval"`) support and `build_sampling_provenance(...)`.
  - `storage/repositories.py` & `storage/__init__.py`: Implement `BenchmarkRepository` with transactional writes to `experiments`, `responses` (enforcing canonical `response_id`), `evaluations`, and `experiment_metrics`; canonical config signature hashing & `find_cached_model_run(...)` for zero-API-call cache hits; `list_experiments(...)`, `load_experiment_details(...)`, and `recalculate_experiment_metrics(experiment_id)`.
  - `tests/unit/test_datasets.py` & `tests/integration/test_storage_repository.py`: Test split/provenance, CRUD across all 4 tables, canonical `response_id` collision prevention, cache hit/miss, and offline metric recalculation.
- **Verification:** `.\venv\Scripts\python.exe -m pytest -v tests/unit/test_datasets.py tests/integration/test_storage_repository.py tests/test_benchmark_runner.py`

### Milestone 4 — Benchmark Engine & Evaluation Pipeline (R3 / Modules E & F)
- **Dependencies:** M2, M3
- **Concrete File Changes:**
  - `evaluation/scoring.py`: Harden `acceptable_answer_match` against short-answer substring false positives (word boundaries), negation cues (`"not Canberra"`), and `known_incorrect_answers` contradictions while preserving SimpleQA/TruthfulQA accuracy.
  - `evaluation/consistency.py`: Filter `None`/empty responses (preventing `AttributeError`), apply `normalize_answer()`, and add correctness-stability helper.
  - `evaluation/prompt_sensitivity.py`: Add `calculate_answer_change_rate`, `calculate_hallucination_rate_change`, and `calculate_prompt_sensitivity_summary`.
  - `evaluation/statistical_analysis.py`: Add standard error (`se`) to `summarize`/`bootstrap_mean` and paired comparison helper over shared `question_id` sets.
  - `experiments/__init__.py`, `experiments/config.py`: Upgrade `ExperimentConfig` to support 1–4 models, multiple `prompt_variants`, `split`, `max_concurrency`, `allow_paid`, `use_cache`.
  - `experiments/checkpoint.py` & `experiments/scheduler.py`: Key checkpoints by `(provider, model, question_id, prompt_variant, repetition)`; implement bounded per-provider concurrency scheduler.
  - `experiments/run_benchmark.py`: Wire `ExperimentConfig`, `datasets/loaders.py`, `eligibility.py`, `BenchmarkRepository`, and `scheduler.py`; use canonical `response_id`; persist `reasoning_text`, `api_status` (`"empty_response"` vs `"success"` vs `"error"`), `error_category`, `retry_count`, `request_id`, `estimated_cost`; fix `accuracy_percent` to exclude API errors; compute and persist `evaluations` and `experiment_metrics` (accuracy, hallucination rate, abstention distribution, consistency, prompt sensitivity, latency percentiles, token/cost totals, bootstrap 95% CIs); return/load cached results without API calls when matched.
  - `tests/unit/test_evaluation_metrics.py` & `tests/integration/test_experiment_engine.py`: Cover hardened scoring, `None`-safe consistency, prompt sensitivity, abstention, stats, multi-model/variant runs, error isolation, resume, cache reuse, and concurrency.
- **Verification:** `.\venv\Scripts\python.exe -m pytest -v tests/unit/test_evaluation_metrics.py tests/integration/test_experiment_engine.py`

### Milestone 5 — Interactive Comparison Dashboard & Academic Reporting (R4 / Modules I & J)
- **Dependencies:** M3, M4
- **Concrete File Changes:**
  - `reporting/report_generator.py` & `reporting/__init__.py`: Expand `generate_report(...)` to produce multi-model academic JSON, CSV, and Markdown reports (`results/reports/`) with explicit sample sizes, failure breakdowns, CIs, and limitations.
  - `dashboard/app.py` (with optional helper modules `dashboard/data_loader.py`, `dashboard/charts.py`):
    - Up-to-4-model dropdown selection across configured providers (OpenRouter, NVIDIA, Gemini, Ollama, Groq) with eligibility badges.
    - Dual workflow: load saved/cached runs from `BenchmarkRepository` (`results/benchmark.db`) & `results/experiments/*.json`, OR trigger new benchmarks from the UI (reusing cached model results automatically and running uncached models with non-blocking progress feedback).
    - Overview KPIs, side-by-side Plotly comparison charts & summary table (accuracy, hallucination rate, consistency, prompt sensitivity, latency, token usage, CIs, error counts), filtered response inspector (including `reasoning_text` & side-by-side model answer comparison), and CSV/JSON/config/report download buttons.
  - `tests/integration/test_dashboard_and_reporting.py`: Verify K4 scenarios (DB/JSON loading, empty states, filters, <=4-model comparison aggregation, exports, report generation).
- **Verification:** `.\venv\Scripts\python.exe -m pytest -v tests/integration/test_dashboard_and_reporting.py` and headless Streamlit smoke check (`.\venv\Scripts\python.exe -c "import dashboard.app"` or Streamlit AppTest).

### Milestone 6 — Test Hygiene, E2E Verification & Documentation (R5 / Module K & Sec 10)
- **Dependencies:** M2, M3, M4, M5
- **Concrete File Changes:**
  - `pytest.ini`: Configure `testpaths = tests` and markers (`unit`, `integration`, `e2e`, `live`).
  - Guard/clean legacy scripts (`test_metrics.py`, `test_providers.py`, `providers/test_gemini_free_models.py`, `providers/test_nvidia_models.py`, `providers/test_openrouter_free_models.py`) with `if __name__ == "__main__":` / project-root path handling so imports never fire live API calls.
  - `.gitignore`: Add `.pytest_cache/`, `.history/`, `.dist/`, `results/benchmark.db`, `results/checkpoints/`, `results/experiments/`, `results/reports/`.
  - `tests/e2e/test_e2e_benchmark.py`: Multi-model (>=2 models), multi-question, multi-repetition, multi-variant E2E test verifying persistence, cache hit, report generation, and dashboard loader visibility (offline deterministic mock E2E + gated live E2E).
  - Run controlled multi-model benchmark verification and verify results appear in `dashboard/app.py`.
  - Update `README.md`, `docs/ARCHITECTURE.md`, `docs/METHODOLOGY.md`, `docs/USER_GUIDE.md`, `docs/FINAL_REPORT.md`, and `task.md`.
- **Verification:** `.\venv\Scripts\python.exe -m pytest -v` (zero network calls in offline default run, 100% pass).

---

## 5. E2E Verification Track & Final Milestone Alignment

Aligned with the orchestrator roadmap (`PROJECT.md`):
- **E2E Track (Parallel Requirement-Driven Suite)**: Builds independent opaque-box Tiers 1–4 E2E tests covering all 20 Phase 1 features and validates `TEST_INFRA.md` / `TEST_READY.md`.
- **Final Milestone**: Confirms 100% pass across E2E Tiers 1–4 (Phase 1) and Tier 5 white-box adversarial coverage hardening before final release sign-off.
