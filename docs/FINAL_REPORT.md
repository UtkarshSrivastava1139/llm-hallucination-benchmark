# Final Report

## Status

The implementation now contains a provider gateway, dataset loaders, experiment runner, SQLite storage,
deterministic evaluation helpers, Streamlit dashboard, structured exports, and academic documentation.

## Actual benchmark evidence

A live one-question smoke test against `nvidia/nemotron-3.5-super-vl:free` completed on
2026-11-24. It used 512 output-token capacity and returned no final answer with
`finish_reason=length`. The response was persisted as an unanswered result; it was not classified as
correct or hallucinated.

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
