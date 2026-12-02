# LLMTrust FastAPI Migration Task Tracker

**Authoritative specification:** `prd2.md`
**Phase audit:** `docs/FRONTEND_MIGRATION_AUDIT.md`

Execution rule: complete one phase and all of its tasks, run its verification command, and mark it complete before starting the next phase. Do not alter benchmark methodology.

## Phase 1 — Audit
- [x] **P1-1** Audit existing frontend, provider gateway, datasets, experiment engine, evaluation, storage, reporting, exports, and configuration.
- [x] **P1-2** Document feature mapping and compatibility risks in `docs/FRONTEND_MIGRATION_AUDIT.md`.
- [x] **P1-3** Baseline dataset, test, and dashboard startup behavior.
- **P1 verification:** `.\venv\Scripts\python.exe utils\validate_dataset.py`

## Phase 2 — FastAPI Foundation
- [x] **P2-1** Add FastAPI, Uvicorn, Jinja2, and multipart dependencies to `requirements.txt`.
- [x] **P2-2** Create `web/app.py` with project root setup and `/health` health endpoint.
- [x] **P2-3** Create modular route and service packages under `web/routes/` and `web/services/`.
- [x] **P2-4** Add dashboard, experiment, model, dataset, response, analytics, and report API endpoints.
- [x] **P2-5** Add request validation and sanitized JSON error responses.
- [x] **P2-6** Add startup support through `python web/app.py` or `uvicorn web.app:app`.

## Phase 3 — Design System
- [x] **P3-1** Create Jinja2 base layout and application shell with sidebar/top navigation.
- [x] **P3-2** Create design tokens and reusable CSS components in `web/static/css/main.css`, `components.css`, and `pages.css`.
- [x] **P3-3** Implement light theme, responsive desktop/mobile layout, Lucide icons, loading, empty, and error states.
- [x] **P3-4** Remove emojis and generic Streamlit-style presentation from the migrated UI.

## Phase 4 — Feature Migration
- [x] **P4-1** Implement Overview from actual repository and database aggregates.
- [x] **P4-2** Implement experiment list, details, and progress interfaces; creation and resume are completed in Phase 6.
- [x] **P4-3** Implement Models provider status, discovered catalog, filtering metadata, and verified availability.
- [x] **P4-4** Implement Datasets registry and existing dataset-selection behavior.
- [x] **P4-5** Implement Response Explorer search, pagination, and response detail views.
- [x] **P4-6** Implement Hallucination Analysis for response-level and implemented claim/evidence findings.
- [x] **P4-7** Implement Reports listing and CSV/JSON export downloads.
- [x] **P4-8** Implement Settings for provider status, defaults, and theme preferences without exposing secrets.

## Phase 5 — Charts and Analytics
- [x] **P5-1** Add Plotly.js chart utilities and consistent model color mapping.
- [x] **P5-2** Connect accuracy and hallucination charts plus overview metric data to API data.
- [x] **P5-3** Implement dataset-wise and experiment-history views where persisted data supports them.
- [x] **P5-4** Implement empty, missing, and all-error states for charts.

## Phase 6 — Long-Running Integration
- [x] **P6-1** Add a background experiment runner with a persistent experiment status.
- [x] **P6-2** Implement create, progress, detail, and resume API workflows.
- [x] **P6-3** Prevent duplicate active execution for the same experiment.
- [x] **P6-4** Expose progress, completed questions, failures, and checkpoint state.
- [x] **P6-5** Reuse existing benchmark checkpoint and SQLite persistence behavior.

## Phase 7 — Testing and Regression
- [x] **P7-1** Add FastAPI endpoint tests with a network-isolated provider fixture.
- [x] **P7-2** Add frontend navigation and server-rendered route checks.
- [x] **P7-3** Fix genuine implementation gaps exposed by the existing offline suite without changing evaluation formulas.
- [x] **P7-4** Run original and migrated paths against the shared stored responses and verify metric behavior.
- [x] **P7-5** Complete responsive, loading, empty, error, pagination, search, and download smoke checks.

## Phase 8 — Documentation and Handover
- [x] **P8-1** Update `README.md` with FastAPI setup and startup commands.
- [x] **P8-2** Update `requirements.txt` and environment documentation.
- [x] **P8-3** Update `docs/ARCHITECTURE.md` with web, API, service, experiment, and storage boundaries.
- [x] **P8-4** Document API routes and migration compatibility.
- [x] **P8-5** Preserve the existing Streamlit entry point as a clearly separated legacy fallback.

## Milestone 1 — LLM benchmark foundation and task migration

- [x] **M1-1** Repository audit and 14-gap baseline documented in `docs/PROJECT_AUDIT.md`.
- [x] **M1-2** Requirements reconciliation and implementation plan preserved in `docs/IMPLEMENTATION_PLAN.md`.
- [x] **M1-3** Milestone task tracking and R1-R5 traceability preserved.
- [x] **M1-4** Baseline offline dataset validation and benchmark runner tests.

## Milestone 2 — Provider gateway

- [x] **M2-1** Unified provider base contracts and provider errors.
- [x] **M2-2** OpenAI-compatible provider retry and error handling.
- [x] **M2-3** Gemini provider configuration and bounded retry.
- [x] **M2-4** Ollama and provider configuration.
- [x] **M2-5** Cross-provider free-tier eligibility.
- [x] **M2-6** Model discovery and catalog persistence.
- [x] **M2-7** Up-to-four comparable model selection.
- [x] **M2-8** Offline provider gateway tests.

## Milestone 3 — Data and storage

- [x] **M3-1** Dataset hygiene and unified CSV source.
- [x] **M3-2** Deterministic sampling and split provenance.
- [x] **M3-3** SQLite repository and caching APIs.
- [x] **M3-4** Dataset and storage integration tests.

## Milestone 4 — Benchmark engine

- [x] **M4-1** Hard-coded answer matching guards.
- [x] **M4-2** Consistency normalization.
- [x] **M4-3** Prompt sensitivity helpers.
- [x] **M4-4** Statistical analysis helpers.
- [x] **M4-5** Experiment configuration and checkpoint support.
- [x] **M4-6** Benchmark execution and persistence.
- [ ] **M4-7** Evaluation and experiment-engine test expansion.

## Milestone 5 — Dashboard and reporting

- [x] **M5-1** Existing report generation.
- [x] **M5-2** Up-to-four model comparison dashboard.
- [ ] **M5-3** Dashboard and reporting integration test expansion.

## Milestone 6 — Test and documentation hygiene

- [x] **M6-1** Offline test discovery and live-test marker.
- [x] **M6-2** Generated data and environment ignore rules.
- [ ] **M6-3** Dedicated E2E benchmark test suite.
- [x] **M6-4** Project setup and usage documentation.

Requirements R1, R2, R3, R4, R5 are mapped across the milestones above. Run `pytest` for the complete offline verification suite.
- **P8 verification:** Clean environment setup, `uvicorn web.app:app --host 127.0.0.1 --port 8000`, and documented startup instructions.

## Mission — Fully Functional Analytics-Driven Research Platform

Execution rule: complete one phase at a time, verify it, and mark it complete before starting the next phase.

## Phase A — Product Workflow Audit
- [x] **A-1** Audit every navigation page against real user workflows and identify non-functional controls.
- [x] **A-2** Audit experiment creation, progress polling, resume, model discovery, response drill-down, analytics, reports, and settings.
- [x] **A-3** Define API and UI acceptance tests for all critical workflows.

## Phase B — Experiment Execution Productization
- [x] **B-1** Support up to four models in one experiment without orphaned experiment IDs.
- [x] **B-2** Preserve and expose all existing configuration fields: dataset, category, split, seed, prompt variants, repetitions, temperature, tokens, system instruction, provider parameters, cache, and concurrency.
- [x] **B-3** Add live progress polling and completed/failure counts.
- [x] **B-4** Prevent duplicate submissions and provide retry/resume actions.
- [x] **B-5** Add exact experiment detail and checkpoint visibility.

## Phase C — Response Explorer
- [x] **C-1** Add server-side search and classification filters.
- [x] **C-2** Add true pagination and stable page-size controls.
- [x] **C-3** Add structured response detail view with reference, output, reasoning, latency, tokens, status, and evaluation metadata.
- [x] **C-4** Add model, provider, prompt variant, and hallucination filters.

## Phase D — Analytics Workspace
- [x] **D-1** Replace static comparison placeholders with real accuracy, hallucination, consistency, latency, token, and abstention visualizations.
- [x] **D-2** Add dataset-wise analytics and experiment history trends.
- [x] **D-3** Add model-wise and response-level hallucination filtering.
- [x] **D-4** Use consistent model colors across charts and tables.
- [x] **D-5** Handle empty, all-error, missing-metric, and partial-data states.
- **D verification:** API analytics tests plus chart smoke tests.

## Phase E — Models, Reports, and Settings
- [x] **E-1** Add live model discovery and eligibility refresh endpoints.
- [x] **E-2** Show only verified provider/model/catalog information.
- [x] **E-3** Add complete report downloads and report metadata.
- [x] **E-4** Persist safe application preferences in browser storage or server-side defaults.
- [x] **E-5** Never expose provider API keys.
- **E verification:** `.\venv\Scripts\python.exe -m pytest tests\api\test_fastapi_routes.py -q` (17 passed); JavaScript syntax checks and route compile passed.

## Phase F — Quality and Handover
- [x] **F-1** Run frontend route, API, unit, integration, and offline suite validation.
- [ ] **F-2** Run responsive browser smoke checks. Browser automation was unavailable; HTTP route/assets checks and responsive CSS breakpoint checks passed.
- [x] **F-3** Update architecture, README, task tracker, and API handover.
- [x] **F-4** Provide the verified primary FastAPI startup command.
- **F verification:** `.\venv\Scripts\python.exe -m pytest -q` (317 passed); all frontend JavaScript files parse; all page/API smoke routes and primary CSS/JS assets returned HTTP 200; `/health` returned `{"status":"ok","service":"llmtrust"}`.
