# Evaluation Methodology

The primary FastAPI workspace includes a full, implementation-aligned report at `/methodologies`. This document summarizes the benchmark rules and metric definitions.

## Study design and execution

The unified question bank contains 1,000 SimpleQA and 790 TruthfulQA questions. Runs select questions by dataset/category filters, then optionally assign a deterministic split and take a fixed-seed sample. Split assignment hashes the seed and question ID within dataset/category groups; the development target is 20% per group, bounded to keep both splits when a group has more than one question.

The seed controls repeatable question selection; it is not a sample-size limit. A blank sample size uses every question remaining after the filters. Planned responses are:

```text
selected questions x unique provider/model pairs x unique prompt variants x repetitions
```

The runner constructs one of five prompt variants per question and calls the selected provider adapter with the stored run settings. It saves response records and checkpoints as work proceeds, then stores evaluation and metric records in SQLite. Provider seeds and outputs may not be deterministic across services or model versions.

## Answer grading

Generated answers are normalized using Unicode NFKC, lowercasing, whitespace normalization, and punctuation removal. Known-incorrect answer phrases are checked before accepted answers. Matching then tries exact normalized equality, a word-boundary match with a negation guard, canonical dates, numeric-comma normalization, approximation/title stripping, and numeric-range matching.

An accepted answer is labeled `CORRECT` (`reference_match`). A non-matching factual attempt is labeled `INCORRECT` (`reference_mismatch`), which is a deterministic reference-mismatch proxy rather than a verified hallucination. Abstentions, API errors, empty answers, truncated answers, and unknown-reference cases receive separate `NOT_ATTEMPTED` / `error` / `unverifiable` labels and are not treated as hallucinations. Hallucination rate is reported as unavailable (`None` / N/A) unless an explicitly configured claim-level verifier or LLM judge is enabled. Abstention classification uses phrase markers and uncertainty heuristics.

This is deterministic reference matching, not semantic or claim-level truth verification. Phrase overlap, paraphrases, ambiguity, and heuristic abstention can produce misclassifications.

## Web analytics calculations

The web analytics service uses evaluation records when present and falls back to persisted legacy `correct` and `hallucinated` flags for older responses. Errors and empty answers are excluded from eligible-answer metrics; missing labels are not imputed. Rates with no eligible denominator are unavailable, not zero.

| Metric | Definition |
|---|---|
| Accuracy (all-question) | `100 x correct / total` across all planned/executed questions in the slice. |
| Accuracy (attempted) | `100 x correct / (correct + incorrect)` among factual attempts with a recognized correctness label. |
| Reference mismatch rate | `100 x reference_mismatch / (reference_match + reference_mismatch)` among attempted answers. |
| Hallucination rate | Unavailable (`None` / N/A) under deterministic reference matching; reserved for an explicitly configured claim-level verifier or LLM judge. |
| Abstention rate | `100 x abstentions / recognized abstention classifications` among non-error, non-empty responses. |
| Consistency | Per question/model/prompt group, `100 x count of most-common normalized answer / valid answers`; average across groups with at least two valid responses. |
| Answer-change rate | Per question/repetition group, `100 x changed adjacent normalized-answer pairs / adjacent-pair transitions`; average across eligible groups. |
| Correctness-flip rate | `100 x correctness changes / labeled transitions`, averaged across eligible prompt groups. |
| Prompt-error rate | `100 x incorrect labeled prompt responses / labeled prompt responses`, averaged across eligible groups. |
| Latency | Mean and median of available response latencies; P90 is reported by the web summary only when at least 10 values are present. |
| Token usage | Provider-reported totals and averages; total tokens may be derived as input plus output when the provider omits a total. |

Model comparisons use common question IDs across selected runs, with per-model coverage reported. This makes comparisons more comparable but does not establish statistical significance.

## Uncertainty and limitations

Repository metric recalculation uses 1,000 bootstrap resamples by default and can persist percentile intervals for accuracy, hallucination rate, consistency, and latency. The main web analytics summaries show point estimates, sample counts, and coverage rather than confidence bands. The Wilson interval helper is not part of the standard web comparison display.

The separate SQLite metric-recalculation path uses evaluated answered responses as the hallucination-rate denominator, while the primary web analytics definition above includes recognized abstention labels. Check metric source and denominator when comparing persisted metric rows with web summaries.

The benchmark is descriptive: small samples, automatic answer matching, provider/model drift, and unsupported seed behavior limit generalization. The claim-extraction helper is not part of the standard grading path, and the active background-worker registry is process-local.
