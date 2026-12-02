# Architecture

## Component overview

- `providers/` — unified hosted-API provider adapters and model discovery.
- `datasets/` — reusable loaders and fixed-seed sampling.
- `experiments/` — configuration, prompt variants, repetition, and checkpoints.
- `evaluation/` — deterministic metrics and statistical helpers.
- `storage/` — SQLite experiment, response, evaluation, and metric persistence.
- `reporting/` — structured report export.
- `web/` — primary FastAPI application, Jinja templates, static JavaScript/CSS, route handlers, and read/coordination services.
- `dashboard/` — legacy Streamlit experiment browser and response explorer.
- `results/` — catalog snapshots, experiment outputs, checkpoints, and reports.

## Experiment lifecycle

1. Load and validate the unified dataset.
2. Apply a fixed-seed dataset sample.
3. Construct a prompt variant.
4. Call the provider adapter.
5. Normalize the answer while retaining reasoning metadata separately.
6. Save the raw result and checkpoint.
7. Persist response and experiment status in SQLite.
8. Recalculate metrics from stored results.
9. Export JSON/CSV and render in the dashboard.

## Failure policy

API failures are stored with their error and status. They are not counted as incorrect answers or
hallucinations. Empty answers and reasoning-only responses are separately identifiable.
# FastAPI Migration Architecture

The primary web application uses the following boundaries:

```text
Browser / HTML / CSS / JavaScript
            |
            v
FastAPI web routes
            |
            v
Web services
            |
            v
Existing providers, experiment engine, evaluation, datasets, reporting, and SQLite repository
```

FastAPI is an interface and orchestration layer. It does not replace or duplicate benchmark metric, provider, dataset, checkpoint, cache, or storage implementations.

The legacy Streamlit entry point remains available at `main.py` for backward compatibility only.

## Web API and product workflows

- `web/routes/experiments.py` validates experiment requests and delegates runs to the existing benchmark runner. SQLite remains the source of truth for experiment, response, evaluation, and metric records.
- `web/routes/models.py` returns provider configuration booleans, projects model catalog and eligibility data through explicit safe fields, and exposes discovery/eligibility refresh workflows. Discovery may contact configured provider services; API keys are never returned to the browser.
- `web/routes/analytics.py` and `web/services/dashboard_service.py` aggregate persisted benchmark results without changing evaluation formulas.
- `web/routes/responses.py` serves experiment-scoped search, classification filters, pagination, and response detail.
- `web/routes/reports.py` returns report metadata and JSON/CSV/Markdown downloads based on persisted data. Download filenames are restricted to safe experiment identifiers.

Experiment runs and model discovery use FastAPI in-process background tasks. Experiment state and result data are persisted, but the active-task registry is process-local and does not survive application restarts. Deployments requiring durable queue recovery should add a persistent job runner without changing benchmark semantics.

Experiment temperature and repetition defaults are stored in browser local storage. They are browser-local preferences, not provider configuration, and are not sent as credentials.
