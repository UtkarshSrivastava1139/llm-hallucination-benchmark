# Frontend Functional Audit

**Audit date:** 2026-11-25  
**Primary application:** FastAPI and vanilla-JavaScript workspace (`web/`), identified as the primary presentation frontend in `README.md`. The Streamlit dashboard remains a legacy fallback.

## Data and API flow

The primary path is:

`web/templates` + `web/static/js` → FastAPI routers in `web/routes` → `DashboardService` / `ExperimentService` and `BenchmarkRepository` → `results/benchmark.db`.

The repository persists experiments, responses, evaluations, and per-model metrics. `BenchmarkRepository.recalculate_experiment_metrics` can derive evaluation rows and metrics from stored responses and the unified dataset, but this audit did not run it or modify benchmark records.

Read-only inspection found **10 experiments, 171 responses, 0 persisted evaluation-table rows, and 0 persisted experiment-metric rows**. The response JSON does contain legacy persisted `correct` and `hallucinated` booleans for all 171 rows, along with question and dataset context. Those existing labels can be aggregated for non-error, non-empty responses; they must not be re-inferred, and their methodology has not been independently validated. Accuracy and hallucination rates must be unavailable when no eligible stored labels exist, never shown as zero by default.

## Findings at initial audit

| Page | Feature | Status at audit | Verified issue / finding | Required fix | Priority |
|---|---|---|---|---|---|
| Overview | Summary KPIs | Partially working | `/api/dashboard` averages metric rows without weighting by sample size and substitutes `0` when none exist; it only considers 100 recent experiments and ignores legacy labels in response JSON. | Aggregate existing labels from records, expose denominators and coverage, and use an unavailable state when no eligible labels exist. | P0 |
| Overview | Reliability chart | Broken | Trend records use persisted metric names that do not consistently match the frontend; missing values are converted to `0`. | Return consistently named, nullable metric values and do not plot unavailable values as zero. | P1 |
| Overview | Recent experiment navigation | Partially working | Experiment names link to the list, not the selected experiment detail. | Link to the corresponding experiment detail view. | P2 |
| Experiments | Search and status filter | Partially working | Search input is sent as the `model` filter, so it searches model identifiers rather than experiment names or IDs. | Implement search over experiment name, ID, provider, and model. | P1 |
| Experiments | Create experiment | Partially working | Model and dataset choices are hardcoded/manual rather than populated from available registry and dataset data. | Populate selectors from the existing APIs and make invalid configuration errors visible. | P1 |
| Experiments | Detail view | Partially working | Detail only shows status, response/evaluation counts, and raw configuration; it omits per-model metrics, coverage, and response links. | Add persisted analytics and links into filtered response results; preserve missing-data states. | P1 |
| Experiments | Resume and progress | Broken | `pollExperiment` is declared inside the load function's `try` block but called by handlers outside it; resume ignores HTTP failures and has no visible error feedback. | Move polling to shared scope and handle request failures explicitly. | P1 |
| Models | Providers/catalog/eligibility | Partially working | Provider status and model catalog APIs exist and the page has discovery actions. The experiment form does not use this catalog. | Reuse the registry for model selection and retain visible discovery errors. | P2 |
| Comparison | Model/experiment selection | Missing | The page selects up to four experiments, not models within a compatible experiment; it has no dataset selector or common-question selector. | Select one experiment and dataset, then select eligible models with matching coverage and disclose sample sizes. | P0 |
| Comparison | Metrics/charts | Broken | The browser calculates metrics independently and uses incorrect persisted metric keys; absent values become zero. | Return model-level metrics from a centralized backend service, with numerators, denominators, and nulls for unavailable metrics. | P0 |
| Comparison | Response-level inspection | Missing | No selected-question view compares answers, labels, latency, or tokens across models. | Add a shared-question inspector backed by persisted responses and evaluations. | P1 |
| Datasets | Registry/counts | Working | `/api/datasets` loads the unified dataset and returns real counts, categories, validation errors, and warnings. | Keep dataset metadata and experiment outcome analytics clearly distinct. | — |
| Datasets | Outcome chart | Partially working | Analytics bucket by `raw_response.dataset`, which can be absent, and divide by answered requests rather than evaluated labels. Missing rates become zero. | Resolve dataset from question metadata and calculate outcomes only from eligible evaluation labels. | P1 |
| Responses | Search/filter/pagination | Partially working | The backend supports correctness and hallucination filters, but the UI exposes neither; the search excludes question text. | Expose evaluation filters and search question/reference text; retain pagination. | P1 |
| Responses | Detail modal | Partially working | It shows the response and raw evaluation JSON but not ground truth, question text, token usage, evaluation explanation, or related responses from the same question. | Enrich response details using dataset question metadata and add model-to-model context. | P1 |
| Hallucination analysis | Experiment selector and findings | Broken | Each load replaces the selector options before reading its current value, so a selected experiment is lost. No denominator, unclassified count, or evaluation coverage is shown. | Preserve selection; separate errors, unclassified responses, and classified labels; show denominator and coverage. | P1 |
| Hallucination analysis | Claim-level information | Missing | UI description references claim-level metadata, but the endpoint only returns response-level findings. | Rename the description to match available data; do not imply claim analysis is available. | P2 |
| Reports | JSON/CSV/Markdown downloads | Partially working | Download links are backed by report endpoints; no frontend action invokes the implemented report-generation POST endpoint, and the listed result scope is capped at 100. | Validate export parity and expose generation only if it has a meaningful user-visible result. | P2 |
| Settings | Local experiment defaults | Working | Temperature and repetitions persist in browser local storage and are read when creating experiments. | Validate settings before saving and display save feedback. | P2 |
| Settings | Provider status | Working | Provider API returns configuration state only; tests confirm keys are not returned. | Preserve this safe projection. | — |
| Streamlit fallback | History, comparison, exports | Partially working | Legacy interface combines JSON artifacts and SQLite rows; broad exception suppression can hide repository failures, and unevaluated rows are represented as incorrect in its generated payload. | Treat as secondary; align it with persisted evaluation semantics before claiming parity. | P2 |

## API and storage mapping

| Capability | API / implementation | Finding at audit |
|---|---|---|
| Dashboard | `GET /api/dashboard`, `GET /api/analytics/trends` | Dashboard aggregation is an unweighted mean of metric rows and defaults absent values to zero. |
| Experiments | `/api/experiments` and `ExperimentService` | List/detail/progress/resume routes exist; the UI has a polling scope bug and incomplete detail. |
| Model registry | `/api/models/providers`, `/catalog`, `/eligibility`, `/discovery` | Safe projected responses and discovery actions exist; form selection is disconnected from the registry. |
| Comparison | `GET /api/analytics/comparison` | Returns experiment detail payloads, not an experiment/model/dataset comparison contract. |
| Datasets | `GET /api/datasets`, `GET /api/analytics/datasets` | Registry is data-backed; outcomes use an unsafe answered-count denominator and may lose dataset identity. |
| Responses | `/api/responses` | Filters and pagination exist; question metadata is not joined, and UI omits available evaluation filters. |
| Analysis | `GET /api/analytics/hallucinations` | Returns response-level findings only; missing evaluations are not represented with explicit coverage. |
| Reports | `/api/reports` and per-experiment JSON/CSV/Markdown routes | Exports are persisted-data-backed; the page does not use the report-generation POST route. |
| Storage | `BenchmarkRepository` / SQLite | The database has no evaluation-table or metric rows, but existing response JSON contains legacy correctness/hallucination labels; aggregate only those persisted values and exclude errors/empty responses. |

## Remediation and current status

| Area | Outcome |
|---|---|
| Analytics and overview | Centralized read-only aggregation now uses persisted labels only, excludes errors and empty responses, reports numerators/denominators and coverage, and returns unavailable metrics instead of zero defaults. The overview includes evaluated-response and data-quality counts. |
| Comparison | Selectable model runs can come from different experiments. Metrics and response inspection are restricted to shared question IDs; per-model errors, empty responses, and eligible-answer denominators are visible. A browser run compared two models across 14 common questions, with 13 eligible answers per model. |
| Methodologies | A dedicated report page explains the primary experiment workflow, sampling, prompt variants, rule-based evaluation, metric formulas/denominators, reproducibility, and implementation limitations. |
| Experiments and responses | Progress is shown immediately on submission and then polls saved-response/evaluation counts. Experiment details provide dataset/prompt filters, metric denominators and coverage, outcome/latency/token/robustness charts, response inspection, and JSON export. The form explains that seed controls repeatability while sample size controls question count. |
| Model selection and catalog | Experiment model suggestions and the Models catalog show free-eligible entries by default. A single “Show all models” checkbox on each page includes paid and unverified catalog entries; browser checks confirmed both filters expand and the experiment's existing free-inference policy remains unchanged. |
| Datasets and hallucination analysis | Dataset outcomes use shared label aggregation. The hallucination selector retained its chosen experiment and displayed its response-level results and coverage. Copy no longer implies claim-level analysis is available. |
| Reports and secondary pages | Reports, models, datasets, and settings pages loaded. JSON and CSV exports returned successfully. The report-generation POST action is not surfaced in the UI; settings defaults have no explicit save confirmation or validation feedback. |
| Scope preserved | No provider inference calls were made; no stored evaluation labels or evaluation methodology were changed. The Streamlit fallback was not brought to parity. |

## Validation performed

- Reviewed all nine FastAPI navigation pages, their templates, page scripts, API routers, dashboard/experiment services, repository persistence/aggregation code, and the legacy Streamlit entry point.
- Inspected SQLite counts and response-label coverage read-only; no benchmark records were changed.
- Read-only SQLite counts remain 10 experiments and 171 responses, with 0 formal evaluation-table rows and 0 experiment-metric rows.
- Ran focused analytics, progress, FastAPI route, and FastAPI foundation tests with dotenv loading disabled: **27 passed**, including the Methodologies route/navigation regression test.
- Checked all 11 frontend JavaScript files with `node --check`; the shared browser page was unreachable during the latest progress/analysis UI update, so its final visual rendering remains to be rechecked.
- Verified the free-first model picker and catalog toggles in the browser, including a provider with both free-eligible and other catalog entries.
- Verified the progress panel renders saved responses against the planned total; a focused unit test confirms a seed alone does not reduce planned question count.
- Verified the Methodologies page route and navigation through the focused FastAPI regression test. The browser was not available for a visual check of this page.
- Exercised dashboard, experiment search, response filters/details, model comparison, dataset, hallucination analysis, reports, models, and settings pages in the browser. The tested pages returned HTTP 200 without JavaScript page errors or console errors.
- Compared two model runs over 14 common question IDs; 13 eligible answers per model contributed to accuracy and hallucination rates. The overview reported 56 eligible labels across 171 responses (32.75% coverage), 19.64% accuracy, and 80.36% hallucination rate.
- Verified JSON and CSV report responses; no report-generation POST or Markdown export was invoked because those actions write generated report files.
- The local app and tests ran with dotenv loading disabled. `.env` and `.env.example` were not opened; no live provider inference calls were made.

## Implementation status and remaining work

1. **Complete — P0:** Centralized stored-label aggregation, denominators/coverage, and unavailable states.
2. **Complete — P0:** Multi-run model comparison on compatible shared questions, including question-level inspection.
3. **Complete — P1:** Experiment search/detail/progress and response inspection/filters.
4. **Complete — P1:** Dataset analytics and hallucination-analysis selection/coverage.
5. **Partial — P2:** Registry-backed setup and JSON/CSV exports work; settings save feedback, a report-generation action, and legacy Streamlit parity remain.
