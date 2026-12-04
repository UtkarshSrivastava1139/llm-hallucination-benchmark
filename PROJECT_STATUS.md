# Project Status

**Status:** Critical analytics and core frontend workflows implemented and verified.

## Completed

- Centralized read-only analytics aggregate existing stored labels, exclude failed and empty responses, report denominators/coverage, and return unavailable values rather than fabricated zeroes.
- Overview, dataset, and hallucination analysis use consistent stored-label aggregation and disclose coverage.
- Comparison supports model runs across experiments, restricts results to shared question IDs, and provides per-model metrics, coverage, charts, and question-level response inspection.
- The Methodologies tab documents the active benchmark pipeline, dataset selection, prompt conditions, grader behavior, formula/denominator definitions, reproducibility controls, and limitations; the technical methodology guide is aligned with the implementation.
- Experiment model choices and the model catalog show free-eligible entries by default, with a single “Show all models” checkbox on each page; unverified and paid entries remain subject to the existing free-inference policy.
- Experiment creation now distinguishes sample size from seed, estimates planned response count, shows a starting state immediately on submission, and polls live saved-response/evaluation counts.
- Experiment detail pages provide filterable, per-model analysis with metric denominators and coverage, response outcome, accuracy/hallucination, latency, token usage, consistency, and prompt-sensitivity charts, plus response inspection and JSON export.
- Experiment search/detail/progress, model/dataset selectors, response filters/details, and hallucination-analysis selection were exercised in the browser.
- JSON and CSV report exports returned successfully. Previously exercised reports, models, datasets, settings, and other navigation pages loaded without page or console errors.
- `docs/FRONTEND_FUNCTIONAL_AUDIT.md` records audit findings, remediation, validation, and remaining limitations.

## Validation

- Targeted tests: **27 passed** (`test_analytics_service.py`, experiment progress, FastAPI routes, and FastAPI foundation), including the Methodologies route/navigation regression.
- JavaScript syntax: **11 files checked** with `node --check`.
- Browser model-picker checks confirmed the unchecked state shows only free-eligible entries and checking “Show all models” expands both the experiment suggestions and Models catalog.
- Progress count estimation is covered by a unit test confirming sample size—not seed—controls the number of selected questions.
- All 11 frontend JavaScript files pass `node --check`. The Methodologies route and navigation pass the regression test, but its visual rendering still needs a browser check because the shared browser tab was unreachable.
- Browser comparison: two compatible model runs compared across 14 shared questions; 13 eligible answers per model were included in accuracy and hallucination denominators, with the remaining response excluded and accounted for in coverage.
- Browser dashboard: 10 experiments, 171 responses, 56 eligible labels, 32.75% label coverage, 19.64% accuracy, and 80.36% hallucination rate from existing stored labels.
- No live provider inference calls were made. Tests and the local app ran with dotenv loading disabled; `.env` and `.env.example` were not opened.

## Remaining limitations

- **Implemented & verified:** Deterministic-v2 grading (`evaluation/scoring.py`) with `SQ-4100` negation/abbreviation handling, `SQ-2022`/alphanumeric identifier protection, word-boundary `known_incorrect_answers`, versioned `evaluation_history` and `metric_history`, offline re-evaluation of the 50-question Nemotron and Gemini runs, provider retry/backoff (`RetryInfo` and `Retry-After`), permanent vs transient error classification, failed-request resume, `completed_with_errors` terminal status, and `RequestRateLimiter`.
- **Implemented but not independently validated / not enabled by default:** `evaluation/llm_judge.py` (tested with mocks; disabled by default) and `evaluation/claim_extraction.py` (local sentence-splitter stub without evidence retrieval or entailment).
- **Partially implemented:** `experiments/scheduler.py` implements `max_concurrency` and `per_provider_concurrency`, but `experiments/run_benchmark.py` executes requests sequentially and enforces only `RequestRateLimiter` RPM limits.
- **Planned future work:** Claim-level hallucination verification with evidence retrieval, optional independent LLM-judge validation, and wiring `max_concurrency` / `per_provider_concurrency` into the benchmark runner.
- Consistency and prompt-sensitivity values remain unavailable (`None`) when repeated question/prompt groups are absent.
- The settings page stores local defaults without explicit save confirmation, and the legacy Streamlit fallback (`dashboard/app.py`) is kept only for backward compatibility.
