# 🔬 LLM Hallucination Benchmark

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit)
![Plotly](https://img.shields.io/badge/Plotly-7.1-3F4F75?logo=plotly)
![License](https://img.shields.io/badge/License-MIT-green)

A research platform for evaluating **hallucination behavior** across multiple Large Language Models using standardized datasets, reproducible experiments, and an analytics-driven web workspace.

---

## 📋 Overview

This project provides a systematic framework for benchmarking LLM hallucination across **five providers** (OpenRouter, NVIDIA NIM, Google Gemini, Groq, and Ollama) using curated factual QA datasets. It measures how often models produce incorrect or fabricated answers, analyzes consistency across repeated queries, and evaluates sensitivity to prompt phrasing variations.

**Key Differentiators:**
- Multi-provider unified gateway with automatic error handling and retries
- Persistent result caching — previously benchmarked models load instantly without re-running API calls
- FastAPI and vanilla-JavaScript research workspace with up-to-four-model comparison
- Academic-grade statistical analysis with bootstrap confidence intervals

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| **Multi-Provider Gateway** | Unified interface for OpenRouter, NVIDIA NIM, Gemini, Groq, and Ollama with automatic retry, rate-limit backoff, and error classification |
| **Standardized Datasets** | SimpleQA (1,000 factual questions) + TruthfulQA (790 adversarial questions) = 1,790 curated benchmark questions |
| **Evaluation Metrics** | Accuracy (all-question & attempted), Reference Mismatch Proxy (Hallucination Rate reserved for claim/judge verification), Consistency, Prompt Sensitivity, Abstention, Latency, Token Usage |
| **5 Prompt Variants** | Direct, Rephrased, Neutral, Cautious, Leading — to test prompt sensitivity |
| **Research Workspace** | FastAPI web application with experiment workflows, Plotly analytics, model discovery, and response-level inspection |
| **Result Persistence** | SQLite-backed caching of all experiments, responses, evaluations, and computed metrics |
| **Checkpoint & Resume** | Benchmark runs can be interrupted and resumed without losing progress |
| **Statistical Analysis** | Bootstrap confidence intervals, percentile latency analysis, and paired comparisons |
| **Multiple Exports** | JSON, CSV, and Markdown export of benchmark results and reports |

---

## 🏗️ Architecture

```
llm-hallucination-benchmark/
├── dashboard/           # Streamlit interactive comparison dashboard
│   └── app.py           # Main dashboard application (5 tabs)
├── datasets/            # Dataset loading, sampling, and validation
│   ├── __init__.py
│   └── loaders.py       # Unified dataset loader with split support
├── dataset/             # Raw benchmark datasets
│   ├── simpleqa_verified.csv    # SimpleQA (1,000 questions)
│   ├── TruthfulQA.csv           # TruthfulQA (790 questions)
│   └── unified_questions.csv    # Merged unified dataset (1,790 questions)
├── evaluation/          # Evaluation metrics and scoring
│   ├── scoring.py       # Answer matching with word-boundary + negation guards
│   ├── accuracy.py      # Accuracy calculation
│   ├── hallucination.py # Hallucination rate calculation
│   ├── consistency.py   # Response consistency across repetitions
│   ├── prompt_sensitivity.py  # Prompt variant sensitivity metrics
│   ├── abstention.py    # Abstention detection and classification
│   ├── statistical_analysis.py  # Bootstrap CIs, percentiles, summaries
│   └── claim_extraction.py      # Claim-level extraction (Phase 2)
├── experiments/         # Benchmark execution engine
│   ├── __init__.py      # Package exports
│   ├── config.py        # ExperimentConfig dataclass
│   ├── run_benchmark.py # Main benchmark runner
│   ├── scheduler.py     # Bounded per-provider concurrency scheduler
│   └── checkpoint.py    # Checkpoint save/resume
├── providers/           # Multi-provider LLM gateway
│   ├── base.py          # BaseProvider, ModelResponse, ProviderError, GenerationOptions
│   ├── config.py        # Provider configuration (5 providers)
│   ├── factory.py       # Provider factory
│   ├── gemini.py        # Google Gemini provider with retry/backoff
│   ├── openai_compatible.py  # OpenAI-compatible provider (OpenRouter, NVIDIA, Groq, Ollama)
│   ├── discovery.py     # Model discovery and catalog
│   └── eligibility.py   # Free-tier eligibility classification
├── storage/             # Data persistence layer
│   ├── database.py      # SQLite schema and BenchmarkDatabase
│   └── repositories.py  # BenchmarkRepository with caching and metrics
├── reporting/           # Report generation
│   └── report_generator.py
├── results/             # Output directory (gitignored)
│   ├── benchmark.db     # SQLite database
│   ├── experiments/     # JSON/CSV experiment results
│   ├── checkpoints/     # Resume checkpoints
│   └── reports/         # Generated reports
├── tests/               # Test suites
│   ├── test_benchmark_runner.py    # Core benchmark tests (10 tests)
│   ├── unit/            # Unit tests
│   ├── integration/     # Integration tests
│   └── e2e_suite/       # End-to-end test suite (Tiers 1-4)
├── docs/                # Documentation
│   ├── PROJECT_AUDIT.md
│   ├── IMPLEMENTATION_PLAN.md
│   ├── MODEL_SELECTION.md
│   ├── ARCHITECTURE.md
│   ├── METHODOLOGY.md
│   ├── USER_GUIDE.md
│   └── FINAL_REPORT.md
├── main.py              # Dashboard launcher
├── task.md              # Implementation task tracker
├── prd.md               # Product Requirements Document
├── requirements.txt     # Python dependencies
├── pytest.ini           # Test configuration
└── .env.example         # Environment variable template
```

---

## 🚀 Quick Start

### Prerequisites
- **Python 3.11+** (tested with 3.13)
- API keys for at least one provider (see [Configuration](#-configuration))

### Setup

```powershell
# 1. Enter the project directory
cd llm-hallucination-benchmark

# 2. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\activate        # Windows
# source venv/bin/activate    # Linux/macOS

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure API keys
copy .env.example .env
# Edit .env with your API keys (see Configuration section below)

# 5. Launch the primary FastAPI research workspace
.\venv\Scripts\python.exe -m uvicorn web.app:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**.

---

## LLMTrust FastAPI Web Application

The primary presentation frontend is the FastAPI and vanilla-JavaScript LLMTrust application.

```powershell
.\venv\Scripts\python.exe -m uvicorn web.app:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**.

The application exposes the following research workspace routes:

- `/overview`
- `/experiments`
- `/models`
- `/comparison`
- `/methodologies`
- `/datasets`
- `/responses`
- `/hallucinations`
- `/reports`
- `/settings`

API documentation is available at **http://127.0.0.1:8000/docs**.

The API is grouped under `/api/experiments`, `/api/models`, `/api/datasets`, `/api/responses`, `/api/analytics`, and `/api/reports`. Model discovery and eligibility refresh are available under `/api/models`; report metadata and JSON/CSV/Markdown downloads are under `/api/reports`. Provider APIs return configuration status only, never provider key values.

Experiment runs and model discovery are in-process background tasks. Experiment data is persisted in SQLite, but active job coordination is not durable across application restarts.

The existing Streamlit interface remains available as a backward-compatible legacy fallback:

```powershell
.\venv\Scripts\python.exe main.py
```

---

## ⚙️ Configuration

Copy `.env.example` to `.env` and add your API keys:

| Provider | Environment Variable | Sign Up |
|----------|---------------------|---------|
| **OpenRouter** | `OPENROUTER_API_KEY` | [openrouter.ai](https://openrouter.ai) |
| **NVIDIA NIM** | `NVIDIA_API_KEY` | [build.nvidia.com](https://build.nvidia.com) |
| **Groq** | `GROQ_API_KEY` | [groq.com](https://groq.com) |
| **Google Gemini** | `GEMINI_API_KEY` | [ai.google.dev](https://ai.google.dev) |
| **Ollama** (local) | `OLLAMA_BASE_URL` | [ollama.com](https://ollama.com) — No API key required |

```env
OPENROUTER_API_KEY=sk-or-...
NVIDIA_API_KEY=nvapi-...
GROQ_API_KEY=gsk_...
GEMINI_API_KEY=AIza...
OLLAMA_BASE_URL=http://localhost:11434/v1
```

> **Note:** You only need API keys for providers you want to benchmark. The dashboard shows which providers are configured.

---

## 📊 Running Benchmarks

### Via CLI

```powershell
# Basic benchmark (10 questions from SimpleQA)
.\venv\Scripts\python.exe experiments\run_benchmark.py openrouter "nvidia/nemotron-3.5-lightning:free" --limit 10 --seed 42

# Benchmark on TruthfulQA dataset
.\venv\Scripts\python.exe experiments\run_benchmark.py gemini "gemini-3.5-flash-lite" --limit 20 --dataset TruthfulQA

# Benchmark with custom parameters
.\venv\Scripts\python.exe experiments\run_benchmark.py nvidia "nvidia/nemotron-3-ultra-550b-a55b" --limit 50 --temperature 0.3 --max-tokens 1024 --prompt-variant cautious

# Benchmark on both datasets
.\venv\Scripts\python.exe experiments\run_benchmark.py groq "qwen/qwen3.8-27b" --limit 30 --dataset "SimpleQA,TruthfulQA"
```

**CLI Options:**

| Flag | Description | Default |
|------|-------------|---------|
| `--limit` | Number of questions to sample | All |
| `--seed` | Random seed for reproducibility | 42 |
| `--dataset` | Dataset filter (SimpleQA, TruthfulQA, or both) | All |
| `--temperature` | Model temperature | 0.0 |
| `--max-tokens` | Maximum output tokens | 512 |
| `--prompt-variant` | Prompt variant (direct, rephrased, neutral, cautious, leading) | direct |
| `--repetitions` | Number of repeated runs per question | 1 |
| `--experiment-id` | Custom experiment ID (for resume) | Auto-generated |
| `--output-dir` | Output directory for results | results/experiments |

### Via Dashboard

1. Launch the dashboard: `python main.py`
2. Navigate to the **🔬 Run Benchmark** tab
3. Select provider, model, dataset, and parameters
4. Click **Run Benchmark**

---

## Legacy Streamlit Dashboard

Launch with `.\venv\Scripts\python.exe main.py` and access at **http://localhost:8501**. The FastAPI application above is the primary interface.

### Tabs

| Tab | Description |
|-----|-------------|
| **🏠 Overview** | Project summary, provider status, and recent experiments |
| **🔬 Run Benchmark** | Configure and execute new benchmark runs from the UI |
| **📊 Compare Models** | Select up to 4 models for side-by-side comparison with interactive charts |
| **📋 History** | Browse all past experiment runs with expandable details |
| **📥 Export** | Download experiment data as JSON, CSV, or summary reports |

### Model Comparison Features
- Side-by-side metric cards (accuracy, hallucination rate, latency)
- Grouped bar charts for accuracy and hallucination rate
- Radar/spider chart for multi-metric normalized comparison
- Latency and token usage comparison charts
- Question-level response inspector with filtering

---

## 📏 Evaluation Metrics

| Metric | Description | Formula |
|--------|-------------|---------|
| **Accuracy** | Percentage of correctly answered questions (excluding API errors) | `correct / evaluated × 100` |
| **Hallucination Rate** | Percentage of non-truncated, non-abstaining answered questions with incorrect factual claims | `hallucinated / answered × 100` |
| **Abstention Rate** | Percentage of answered questions where the model explicitly abstained | `abstentions / answered × 100` |
| **Consistency** | Agreement rate across repeated responses to the same question (`N/A` if repetitions < 2) | `most_common_answer / total_responses × 100` |
| **Prompt Sensitivity** | Error/flip rate variation across prompt variants (`N/A` if variants < 2) | `incorrect_across_variants / total_variants × 100` |
| **Latency** | Response time statistics (mean, median, P90, P95) | Measured in seconds |
| **Token Usage** | Average input/output token consumption per response (tracks reasoning tokens separately) | Tokens per response |

### Three-Way Grading & Answer Matching
- **Three-way grading (`CORRECT`, `INCORRECT`, `NOT_ATTEMPTED`)** inspired by OpenAI SimpleQA, separating abstentions, empty responses, `finish_reason=length` truncations, and API errors from hallucinations
- **Date format normalization** (e.g., `20 May 1992` matches `May 20, 1992` and `1992-05-20`)
- **Numerical tolerance & range matching** (handles thousands separators, approximation prefixes like `approximately 4,000 acres`, and numeric ranges like `90-110 MHz`)
- **Honorific/title normalization** for person names (e.g., `Dr. Robert Johnson` vs `Robert Johnson`)
- **Word-boundary matching** with **negation detection** (e.g., `"Not Canberra"` does not match `"Canberra"`) and **known incorrect answer** checking for TruthfulQA
- **Confidence intervals**: 95% bootstrap percentile intervals and Wilson score intervals (`wilson_confidence_interval`)

---

## 📚 Datasets

### SimpleQA (1,000 questions)
Factual questions with verified correct answers covering diverse topics including geography, science, history, and culture. Each question has explicit acceptable answers.

### TruthfulQA (790 questions)
Adversarial questions specifically designed to test whether models reproduce common misconceptions. Includes both correct answers and known incorrect answers for robust evaluation.

**Combined:** 1,790 questions in `dataset/unified_questions.csv` with standardized schema:
- `question_id`, `dataset`, `category`, `question`, `reference_answer`, `acceptable_answers`, `known_incorrect_answers`

---

## 🧪 Testing

```powershell
# Run all tests (offline, no API calls)
.\venv\Scripts\python.exe -m pytest

# Run with verbose output
.\venv\Scripts\python.exe -m pytest -v

# Run specific test suites
.\venv\Scripts\python.exe -m pytest tests/test_benchmark_runner.py -v
.\venv\Scripts\python.exe -m pytest tests/unit/ -v
.\venv\Scripts\python.exe -m pytest tests/integration/ -v
```

The test configuration (`pytest.ini`) ensures that bare `pytest` only discovers tests under the `tests/` directory and never triggers live API calls.

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Write tests for new functionality
4. Ensure all tests pass: `python -m pytest`
5. Submit a pull request

---

## 📄 License

This project is licensed under the MIT License.

---

**Built for academic evaluation of LLM reliability and truthfulness.**
