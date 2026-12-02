# User Guide

## Setup

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Populate only the provider keys needed for experiments. Provider status endpoints expose configuration state only, never key values.

## Start the primary web application

```powershell
.\venv\Scripts\python.exe -m uvicorn web.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

The workspace provides Overview, Experiments, Models, Comparison, Methodologies, Datasets, Responses, Hallucinations, Reports, and Settings pages. The Methodologies page describes the implemented experiment workflow, evaluation rules, metric calculations, reproducibility controls, and limitations. Experiment preferences for temperature and repetitions are stored in browser local storage. They are browser-specific and do not contain provider credentials.

The Models page can discover provider catalogs and refresh eligibility classifications for discovered models. Discovery contacts configured provider services (and the configured Ollama endpoint); it may take time or find no models if providers are unavailable. Eligibility is a cost-policy classification, not a guarantee of successful inference.

Reports are generated from persisted experiment data and can be downloaded as JSON, CSV, or Markdown. JSON includes persisted response, evaluation, and metric details; CSV contains response and evaluation columns.

## API route groups

| Route group | Purpose |
|---|---|
| `/api/dashboard` | Overview aggregates |
| `/api/experiments` | Create, list, inspect, monitor, and resume benchmark runs |
| `/api/models` | Provider status, discovered catalog, discovery status, and eligibility |
| `/api/datasets` | Dataset metadata and category counts |
| `/api/responses` | Search, filtering, pagination, and response details |
| `/api/analytics` | Comparison, trends, dataset, and hallucination analytics |
| `/api/reports` | Report metadata and JSON, CSV, and Markdown downloads |

Experiment execution and model discovery use in-process background tasks. Their results and experiment records are persisted, but active task coordination is not durable across application restarts.

## Dataset validation and CLI runs

```powershell
.\venv\Scripts\python.exe utils\validate_dataset.py
.\venv\Scripts\python.exe experiments\run_benchmark.py openrouter "nvidia/nemotron-3.5-super-vl:free" --limit 10 --seed 42
```

## Legacy Streamlit interface

The older Streamlit dashboard remains available for compatibility:

```powershell
.\venv\Scripts\python.exe main.py
```

## Run tests

```powershell
.\venv\Scripts\python.exe -m pytest -q
```
