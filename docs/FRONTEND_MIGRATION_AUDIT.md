# Frontend Migration Audit

## Scope

This audit maps the existing LLM Hallucination Benchmark implementation for the FastAPI and vanilla-frontend migration defined by `prd2.md`. The migration must not alter benchmark methodology or replace the existing business logic.

## Existing Entry Points

- [main.py](/D:/Projects/DL_Project/llm-hallucination-benchmark/main.py) launches the Streamlit dashboard.
- [dashboard/app.py](/D:/Projects/DL_Project/llm-hallucination-benchmark/dashboard/app.py) contains the current five-tab frontend.
- [experiments/run_benchmark.py](/D:/Projects/DL_Project/llm-hallucination-benchmark/experiments/run_benchmark.py) contains the CLI benchmark runner.

## Existing Core Modules

| Area | Existing implementation | Migration treatment |
|---|---|---|
| Providers | `providers/` | Reuse unchanged through factory, discovery, and eligibility modules |
| Datasets | `datasets/loaders.py`, `dataset/unified_questions.csv` | Reuse and expose read-only metadata |
| Experiments | `experiments/run_benchmark.py`, `scheduler.py`, `checkpoint.py`, `config.py` | Reuse via a web service and background task |
| Evaluation | `evaluation/` | Reuse metric and scoring functions unchanged |
| Storage | `storage/database.py`, `storage/repositories.py` | Preserve SQLite schema and repository APIs |
| Reporting | `reporting/report_generator.py`, `experiments/run_benchmark.py` | Wrap existing exports; do not replace methodology |
| Dashboard | `dashboard/app.py` | Replace presentation layer; retain Streamlit temporarily for backward compatibility |

## Verified Data and Configuration

- The unified dataset has 1,790 records: 1,000 SimpleQA and 790 TruthfulQA.
- Dataset validation reports 0 errors.
- SQLite persistence uses experiments, responses, evaluations, and experiment_metrics tables.
- Provider API keys remain in environment variables and must never be exposed by HTTP responses.
- The repository currently includes provider, model discovery, eligibility, checkpointing, cache lookup, exports, and report modules.

## Compatibility Risks

1. The old Streamlit launcher raises a runtime issue when invoked through the agent API, but `main.py` starts normally on port 8501.
2. The dashboard is tightly coupled to presentation code and contains deprecated `use_container_width` calls.
3. The existing runner API is largely CLI-oriented and needs a reusable multi-model service wrapper.
4. `ExperimentConfig` does not currently accept the multi-model `models` shape used by the E2E suite.
5. Reporting APIs and several metric helper names are not yet consistent across tests and implementation.
6. The full offline suite currently has 102 failing tests and 194 passing tests; these failures must be triaged and fixed only where they expose implementation gaps.

## Migration Boundaries

- No provider, dataset, scoring, metric, checkpoint, cache, or storage rewrite.
- FastAPI is an interface and orchestration layer around existing modules.
- The existing database and result files remain the source of truth.
- The Streamlit frontend may remain only as a backward-compatible temporary launcher until the FastAPI migration passes regression tests.
- No API response may include raw API keys or environment secrets.

