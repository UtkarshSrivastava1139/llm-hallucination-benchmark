# Final Report

## Status

The implementation contains a unified multi-provider gateway (OpenRouter, NVIDIA NIM, Gemini, Groq, Ollama), dataset loaders (1,000 SimpleQA + 790 TruthfulQA), experiment runner with checkpoint/resume and RPM rate limiting, SQLite storage with versioned `evaluation_history` and `metric_history`, `deterministic-v2` reference-matching evaluation, a primary FastAPI web workspace (with legacy Streamlit fallback), structured JSON/CSV/Markdown exports, and academic documentation.

## Actual benchmark evidence

- Live 50-question historical runs for Nemotron (`b0325ca419a343c8935565252b6715df`, 50 SimpleQA) and Gemini (`340f73cd5327473ea0466a49ee460928`, 32 SimpleQA + 18 TruthfulQA) are preserved in SQLite and exports, with both `legacy` and `deterministic-v2` evaluations stored in `evaluation_history`.
- Deterministic evaluation reports `reference_match` / `reference_mismatch` and keeps `hallucination_rate` unavailable (`None`) because claim-level verification and independent LLM judging are not enabled by default.

## Offline verification

- Five focused benchmark tests pass.
- Unified dataset validation reports zero schema errors.
- Fixed-seed sampling produces unique question selections.
- SQLite initializes experiment, response, evaluation, and metric tables.
- The live smoke run persists experiment, checkpoint, JSON, and CSV outputs.

## Findings

No final model ranking is justified from the current evidence. The available live result demonstrates
that an explicit free variant is not sufficient to guarantee usable output and must be retested with
model-specific token and reasoning behavior.

## Remaining work

The LLMTrust claim-level pipeline, paid/free live eligibility matrix, multi-model comparison, broader
statistical comparisons, and multi-run academic final evaluation require additional live experiments
and, for claim verification, reliable evidence sources. Claim extraction is implemented locally,
but evidence retrieval and claim-evidence entailment remain outside the no-fabrication scope.
