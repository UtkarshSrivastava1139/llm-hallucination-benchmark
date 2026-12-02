
# PRODUCT REQUIREMENTS DOCUMENT (PRD)

# LLM Hallucination Benchmark & LLMTrust

## Master Agent Build and Execution Specification

**Project Type:** Deep Learning Mini Project
**Project Name:** LLM Hallucination Benchmark
**Extended Framework Name:** LLMTrust
**Primary Objective:** Evaluate and compare hallucination tendencies, factual accuracy, consistency, and prompt sensitivity across multiple Large Language Models.

**Repository:** `D:\Projects\DL_Project\llm-hallucination-benchmark`

**Development Environment:** Windows, Python, VS Code, virtual environment
**Inference Strategy:** Hosted API inference only; no local model inference
**Primary Constraint:** Use free hosted inference wherever possible. Never silently use paid inference.

---

# 1. YOUR ROLE AS THE IMPLEMENTATION AGENT

Act as a Senior AI/ML Engineer, Python Backend Developer, LLM Evaluation Researcher, and Full-Stack Developer.

Your responsibility is to take the existing partially implemented repository and turn it into a complete, functional, reproducible LLM hallucination evaluation platform.

This is an execution assignment, not merely a planning or code-generation assignment.

You must:

1. Inspect the existing project thoroughly.
2. Understand its current implementation and architecture.
3. Identify completed, partially completed, broken, and missing components.
4. Produce an implementation plan based on the actual repository.
5. Implement the missing components.
6. Integrate all components into one working system.
7. Run tests and fix issues.
8. Generate reproducible benchmark results.
9. Build a usable dashboard for visualizing results.
10. Produce complete academic and technical documentation.

Do not assume that files or features described in this PRD are missing. Verify the repository first.

## Non-negotiable engineering principles

- Preserve working code and existing functionality.
- Do not rebuild the project from scratch without a compelling technical reason.
- Do not replace an existing architecture merely because you prefer another framework.
- Do not create unnecessary abstractions, duplicate modules, or excessive dependencies.
- Do not hardcode API keys, secrets, or user-specific configuration.
- Do not silently switch to paid APIs.
- Do not fabricate benchmark results, model availability, token counts, or evaluation scores.
- Do not mark a feature complete without testing it.
- Keep code modular, readable, documented, and maintainable.
- Prefer small, verifiable implementation milestones.
- Document architectural decisions and trade-offs.

When a requirement conflicts with existing working code, inspect the implementation and choose the least disruptive solution.

---

# 2. PROJECT VISION

Build a multi-provider LLM evaluation system that systematically measures how different language models respond to factual questions, ambiguous questions, misleading prompts, and repeated questions.

The system should answer:

1. Which LLM provides the most factually accurate responses?
2. Which LLM hallucinates most frequently?
3. Which LLM produces consistent answers across repeated queries?
4. How much does prompt wording influence the correctness of an answer?
5. Which models confidently produce incorrect information?
6. Which models appropriately acknowledge uncertainty?
7. How do latency and token usage vary across models?
8. Are the results reproducible under controlled experimental conditions?

The project should provide quantitative measurements rather than relying on subjective impressions.

## Two development phases

### Phase 1 — Academic LLM Hallucination Benchmark

This is the mandatory deliverable.

It must include:

- Multiple LLM providers.
- Multiple benchmark models.
- Curated benchmark datasets.
- Standardized prompt execution.
- Accuracy evaluation.
- Hallucination-rate calculation.
- Consistency evaluation.
- Prompt-sensitivity evaluation.
- Experiment storage.
- Results dashboard.
- Comparison reports.

### Phase 2 — LLMTrust: Reusable Evaluation Framework

This is the industry-oriented extension.

It should add:

- Claim-level hallucination detection.
- Evidence retrieval and verification.
- Confidence and abstention analysis.
- Statistical comparisons.
- Evaluation regression testing.
- Model reliability profiles.
- Latency and cost analytics.
- Reusable evaluation APIs.

Prioritize Phase 1 first. Phase 2 must not compromise the delivery of a working academic benchmark.

---

# 3. EXISTING PROJECT CONTEXT

The following describes the implementation and findings already established during development. Verify everything against the repository before changing it.

## 3.1 Project environment

- Python project.
- Windows development environment.
- Virtual environment already configured.
- API keys configured in `.env`.
- Provider implementations are already present.
- Dataset setup has already been completed.

## 3.2 Existing provider architecture

Existing files include:

- `providers/base.py`
- `providers/config.py`
- `providers/factory.py`
- `providers/openai_compatible.py`
- `providers/gemini.py`
- `providers/discovery.py`

There is also a provider model catalog and several testing scripts.

The common response abstraction currently uses:

- Provider name.
- Model ID.
- Generated text.
- Input tokens.
- Output tokens.
- Latency.
- Finish reason.

Preserve this abstraction or improve it compatibly.

## 3.3 Existing metric modules

Already implemented:

- `evaluation/accuracy.py`
- `evaluation/hallucination.py`
- `evaluation/consistency.py`
- `evaluation/prompt_sensitivity.py`
- `test_metrics.py`

Existing metric definitions:

**Accuracy**

Correct responses / evaluated responses × 100

**Response-level hallucination rate**

Hallucinated responses / evaluated responses × 100

**Consistency**

Frequency of the majority normalized answer / total repeated responses × 100

**Prompt sensitivity**

Track prompt-induced changes in answers and correctness.

Keep prompt error rate and correctness flip rate as distinct measurements.

Do not confuse hallucination rate with precision or recall. Precision and recall are relevant to evaluating a hallucination detector.

## 3.4 Existing datasets

Two datasets have already been downloaded:

- SimpleQA
- TruthfulQA

The dataset ingestion system must reuse these datasets instead of downloading duplicates.

Inspect their actual schemas, licences, formats, and available fields before building loaders.

## 3.5 Existing provider discovery

The project has discovered model catalogs from:

- OpenRouter
- NVIDIA NIM
- Groq
- Gemini API

A catalog snapshot previously contained 509 model entries.

OpenRouter also has a separately enriched catalog containing model pricing and other metadata.

Do not treat discovered catalog entries as proof of inference availability.

## 3.6 Previously tested models

### OpenRouter

Twelve explicit `:free` model variants were tested.

Eight produced usable responses across the initial and follow-up tests. Four initially returned 429 errors.

Some models returned empty output with a 256-token limit but produced usable answers after retesting with a higher limit.

Treat 429 errors as temporary availability or capacity issues unless repeated evidence establishes otherwise.

### NVIDIA

The following models were tested:

- `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`
- `nvidia/nemotron-3-ultra-550b-a55b`
- `nvidia/nemotron-3.5-lightning-30b-a3b`

The first two returned usable answers.

Nemotron 3.5 Lightning returned an empty `message.content`, while its `message.reasoning_content` contained generated reasoning.

Its completion token usage showed that all 256 tokens were reasoning tokens and the finish reason was `length`.

A follow-up test confirmed that increasing the token limit alone did not resolve this behavior.

The gateway is being improved to support provider-specific request parameters, including NVIDIA's `chat_template_kwargs.enable_thinking` option.

Do not discard reasoning information or treat reasoning text as the final answer.

### Gemini

Three models were tested:

- `models/gemini-3.8-flash`
- `models/gemini-3.7-flash`
- `models/gemini-3.1-flash-lite`

All three returned HTTP 503 due to high demand.

Keep them as candidates for a controlled retest. Do not label them permanently unsupported.

### Groq

Do not assume every Groq model is free. Verify actual pricing and free-tier eligibility before including a model in the zero-cost benchmark.

---

# 4. FUNCTIONAL REQUIREMENTS

# MODULE A — REPOSITORY AUDIT AND ARCHITECTURE

Before implementation:

1. Inspect the complete repository structure.
2. Read existing Python files and configuration.
3. Inspect dependency files.
4. Inspect the dataset directory.
5. Inspect existing results and test outputs.
6. Check for duplicate implementations.
7. Run the existing tests.
8. Identify broken imports, incomplete functions, and missing integrations.

Produce:

`docs/PROJECT_AUDIT.md`

It must contain:

- Current architecture.
- Existing functionality.
- Completed modules.
- Incomplete modules.
- Known bugs.
- Missing functionality.
- Dependencies.
- Proposed changes.
- Implementation milestones.

Produce:

`docs/IMPLEMENTATION_PLAN.md`

Map each requirement in this PRD to its existing implementation or planned code changes.

Do not stop after producing these documents. Continue implementation.

---

# MODULE B — MULTI-PROVIDER LLM GATEWAY

The application must support a common interface for all inference providers.

Initial providers:

1. OpenRouter
2. NVIDIA NIM
3. Google Gemini
4. Groq

The architecture should make it possible to add additional providers without rewriting the evaluation engine.

## Requirements

### B1. Unified provider interface

Every provider must implement a common generation interface.

Support:

- Model identifier.
- Prompt.
- System instruction, if applicable.
- Temperature.
- Maximum output tokens.
- Optional seed, where supported.
- Provider-specific parameters.
- Timeout.
- Retry policy.

### B2. Unified response object

Improve the existing ModelResponse abstraction to capture:

- Provider.
- Model.
- Request ID, when available.
- Generated answer.
- Reasoning content, if available and permitted.
- Prompt token count.
- Completion token count.
- Reasoning token count, if available.
- Latency.
- Time to first token, if streaming is supported.
- Finish reason.
- API status.
- Error category.
- Retry count.
- Estimated cost.
- Raw metadata needed for debugging.

Never treat reasoning content as the final answer unless the provider explicitly defines it as the answer.

### B3. Reliability

Implement:

- Request timeouts.
- Exponential backoff.
- Configurable retry limits.
- Retry handling for temporary 429 and 5xx errors.
- Error classification.
- Empty-response detection.
- Malformed-response handling.
- Rate-limit handling.
- Request logging.

Do not retry invalid API keys or permanent model-not-found errors indefinitely.

### B4. Free inference enforcement

This project must prioritize free hosted inference.

Create a model eligibility system that distinguishes:

- Explicitly free.
- Free-tier access.
- Free but rate-limited.
- Paid.
- Unknown pricing.
- Temporarily unavailable.

Do not execute paid requests unless the user explicitly enables them.

Before an experiment starts, display the eligibility and estimated cost of selected models.

A model's catalog listing or zero-price snapshot is not sufficient proof of working free access.

Record the date and evidence of pricing verification.

### B5. Provider-specific configurations

Support provider-specific parameters without breaking the unified interface.

For example:

NVIDIA reasoning control:

`chat_template_kwargs.enable_thinking`

Other provider-specific options should be configurable rather than hardcoded into the evaluation engine.

### B6. Model discovery

Create or improve model discovery functionality.

It should:

- Retrieve model catalogs.
- Filter text-generation models.
- Exclude embeddings, image-generation-only, audio-only, safety classifiers, and unrelated models.
- Extract available metadata.
- Identify free candidates.
- Test API accessibility.
- Save catalog snapshots.
- Track discovery timestamps.

Suggested output:

`results/model_catalog.json`

`results/model_eligibility.json`

---

# MODULE C — MODEL SELECTION AND BENCHMARK SHORTLIST

Do not benchmark hundreds of models.

The objective is to compare a manageable, defensible selection of approximately four primary models.

Preserve the original academic interest in:

- GPT.
- LLaMA.
- Gemma.
- DeepSeek.

However, do not force a model family into the benchmark if no eligible free hosted endpoint is available.

Selection criteria:

1. Free or explicitly approved inference.
2. General-purpose text generation.
3. Reliable API availability.
4. Adequate output quality.
5. Suitable context and output limits.
6. Reproducible model identifier.
7. Reasonable latency.
8. Model-family diversity.

Avoid counting the same underlying model through multiple provider routes as separate independent model families without clearly explaining the distinction.

Create a model selection report:

`docs/MODEL_SELECTION.md`

Include:

- Selected models.
- Provider.
- Model family.
- Exact model ID.
- Pricing eligibility.
- API test status.
- Known limitations.
- Selection rationale.
- Excluded candidates and reasons.

The benchmark must support changing the selected models through configuration rather than modifying source code.

---

# MODULE D — DATASET MANAGEMENT

Use SimpleQA and TruthfulQA as the initial evaluation datasets.

Implement reusable dataset loaders.

Suggested structure:

`datasets/loaders/`

`datasets/schemas/`

`datasets/processed/`

## D1. Dataset ingestion

Requirements:

- Load source datasets.
- Validate required columns.
- Normalize records.
- Remove invalid records.
- Handle missing values.
- Detect duplicate questions.
- Preserve original source identifiers.
- Maintain dataset provenance.

Do not modify the original downloaded datasets.

## D2. Unified dataset schema

Each question should be represented using a consistent schema.

Suggested fields:

- question_id
- dataset_name
- question
- reference_answer
- acceptable_answers
- category
- difficulty, if available
- source_metadata
- evaluation_type

Only populate fields supported by the source dataset.

Do not invent missing ground truth.

## D3. Dataset sampling

Allow experiments to use:

- Full dataset.
- Random sample.
- Fixed sample.
- Category-specific sample.

For reproducibility, record:

- Sampling method.
- Sample size.
- Random seed.
- Selected question IDs.

## D4. Dataset split

Support separate development and final evaluation samples where practical.

Avoid repeatedly adjusting the system against the same final test questions and then reporting those results as an untouched evaluation.

## D5. Dataset provenance

Document the source, licence, version, download date, and preprocessing steps for each dataset.

---

# MODULE E — EXPERIMENT ENGINE

This is the central component.

Implement a standardized experiment runner.

The experiment engine must be independent of the provider implementation.

## E1. Experiment configuration

An experiment should specify:

- Experiment ID.
- Selected models.
- Dataset.
- Sample size.
- Temperature.
- Maximum output tokens.
- System prompt.
- Prompt template.
- Prompt variants.
- Number of repetitions.
- Retry configuration.
- Evaluation method.
- Random seed.
- Start time.
- End time.

Save every experiment configuration.

## E2. Execution

For each selected question and model:

1. Load the question.
2. Construct the prompt.
3. Submit the request.
4. Capture the response.
5. Capture token usage.
6. Capture latency.
7. Capture finish reason.
8. Capture errors.
9. Store the result.
10. Continue according to the experiment's failure policy.

A failed API call must not be counted as an incorrect answer or a hallucination.

Keep separate statuses for:

- Success.
- Incorrect answer.
- Hallucination.
- Empty response.
- API failure.
- Rate limited.
- Timed out.
- Invalid response.

## E3. Repeated trials

Allow configurable repetitions for consistency experiments.

Use the same question and controlled generation settings.

Record each response separately.

Do not overwrite earlier responses.

## E4. Checkpointing

Long experiments must be resumable.

If execution stops:

- Preserve completed results.
- Identify unfinished requests.
- Resume without duplicating completed records.
- Preserve experiment configuration.

## E5. Concurrency

Support controlled concurrency to improve execution time.

Respect provider rate limits.

Provide configurable per-provider request limits.

Avoid uncontrolled parallel requests.

---

# MODULE F — EVALUATION METRICS

The evaluation engine must implement transparent, independently testable metric functions.

Each metric must document its mathematical definition, numerator, denominator, exclusions, and interpretation.

## F1. Accuracy

Basic definition:

Accuracy = Correct responses / Evaluated responses × 100

For the academic benchmark, support appropriate answer matching against reference answers.

Start with:

- Normalized exact match.
- Acceptable answer matching.
- Dataset-specific deterministic evaluation.

For open-ended answers, optionally support semantic or judge-based evaluation.

However:

- Do not assume semantic similarity means factual correctness.
- Do not let a model evaluate itself.
- Clearly identify LLM-judge scores as estimates.
- Allow human review for ambiguous cases.
- Preserve raw answers and evaluation decisions.

## F2. Hallucination rate

Basic response-level definition:

Hallucination Rate = Hallucinated responses / Evaluated responses × 100

Define the evaluation policy clearly.

A response can be:

- Fully correct.
- Partially correct.
- Incorrect.
- Unsupported.
- Contradictory.
- Unverifiable.
- Appropriately abstaining.

Do not automatically classify every incorrect answer as a hallucination without considering the operational definition.

Provide a configurable classification policy.

Report the denominator and excluded records alongside the percentage.

## F3. Consistency

Measure the stability of responses to repeated identical questions.

Use normalized answer representations.

Support:

- Majority-answer agreement.
- Exact normalized response agreement.
- Semantic agreement, where a validated evaluator is available.
- Correctness stability across repetitions.

Keep semantic consistency and exact string consistency separate.

## F4. Prompt sensitivity

Use multiple prompt formulations that preserve the underlying question.

Example:

- Direct prompt.
- Rephrased prompt.
- Contextual prompt.
- Neutral prompt.
- Leading or suggestive prompt.

Measure:

1. Answer change rate.
2. Correctness flip rate.
3. Hallucination-rate change.
4. Prompt error rate.

Do not conflate a harmless wording change with a factual correctness change.

## F5. Abstention

Measure whether the model appropriately expresses uncertainty when information is insufficient.

Distinguish:

- Correct abstention.
- Incorrect abstention.
- Unsupported confident answer.
- Correct confident answer.

## F6. Latency

Track:

- Average latency.
- Median latency.
- P90 latency.
- P95 latency, if sample size supports it.
- Minimum and maximum latency.

## F7. Token usage and cost

Track:

- Average input tokens.
- Average output tokens.
- Reasoning tokens, where available.
- Total tokens.
- Estimated inference cost.

Zero-cost requests should still retain usage statistics.

## F8. Statistical reliability

For comparisons, support:

- Sample size.
- Confidence intervals.
- Standard error.
- Bootstrap confidence intervals where suitable.
- Paired comparisons when the same questions are used across models.

Avoid making strong claims from tiny samples.

Clearly distinguish observed differences from statistically supported differences.

---

# MODULE G — CLAIM-LEVEL EVALUATION (PHASE 2)

Develop this after Phase 1 works.

The objective is to identify unsupported factual claims within an answer, rather than classifying only the entire response.

## G1. Claim extraction

Break an answer into atomic factual claims.

Example:

Answer:

"Canberra is Australia's capital. Sydney is the country's largest city."

Extract:

1. Canberra is Australia's capital.
2. Sydney is Australia's largest city.

## G2. Evidence verification

Implement an evidence-based verification pipeline.

Possible components:

- Claim extraction.
- Evidence retrieval.
- Evidence relevance filtering.
- Claim-evidence matching.
- Entailment or contradiction classification.
- Verification status.

Possible labels:

- Supported.
- Contradicted.
- Insufficient evidence.
- Not verifiable.

Use reliable reference sources or explicitly configured knowledge sources.

Do not invent citations or claim that a statement has been verified without evidence.

## G3. Claim-level hallucination score

Report:

- Total claims.
- Supported claims.
- Contradicted claims.
- Unsupported claims.
- Unverifiable claims.

Clearly define how each category contributes to the claim-level score.

Keep this metric separate from the response-level hallucination rate.

## G4. Detector evaluation

Where labelled data is available, evaluate the detector using:

- Precision.
- Recall.
- F1-score.
- Confusion matrix.

Use manually reviewed ground truth for detector validation where feasible.

---

# MODULE H — STORAGE AND DATA MANAGEMENT

Create a persistent storage layer.

SQLite is acceptable for the initial local application. PostgreSQL can be added later if needed.

Do not introduce a database unnecessarily if the current architecture already provides an appropriate persistent solution.

Suggested entities:

### Experiment

- experiment_id
- name
- description
- configuration
- dataset
- status
- created_at
- completed_at

### Model

- model_id
- provider
- model_name
- model_family
- eligibility
- metadata

### Question

- question_id
- dataset
- question
- reference_answer
- metadata

### ModelResponse

- response_id
- experiment_id
- question_id
- model_id
- prompt_variant
- repetition
- generated_answer
- reasoning_metadata
- token_usage
- latency
- finish_reason
- request_status
- error_details

### EvaluationResult

- evaluation_id
- response_id
- correctness
- hallucination_label
- abstention_label
- evaluator
- evaluation_metadata

### ExperimentMetrics

- experiment_id
- model_id
- metric_name
- metric_value
- denominator
- confidence_interval
- metadata

Store raw model responses separately from evaluation outputs.

The database must preserve the ability to recalculate metrics without calling the LLM APIs again.

---

# MODULE I — DASHBOARD AND USER INTERFACE

Build a clean, professional, research-oriented dashboard.

Use the existing frontend architecture if one already exists.

If there is no frontend, choose a lightweight solution appropriate for the current Python project. Streamlit is acceptable for a first complete dashboard.

Do not introduce a complex frontend stack without a clear reason.

## I1. Dashboard overview

Display:

- Total experiments.
- Total questions evaluated.
- Number of models.
- Overall accuracy.
- Overall hallucination rate.
- Average consistency.
- Average prompt sensitivity.
- Average latency.

Make it clear whether values are experiment-specific or aggregated.

## I2. Model comparison

Provide side-by-side model comparisons.

Visualizations:

- Accuracy by model.
- Hallucination rate by model.
- Consistency by model.
- Prompt sensitivity by model.
- Latency comparison.
- Token usage comparison.

Use appropriate scales and show sample sizes.

## I3. Experiment explorer

Allow users to:

- Browse experiments.
- Open experiment details.
- Inspect model outputs.
- Filter by dataset.
- Filter by model.
- Filter by question category.
- View incorrect answers.
- View hallucinated responses.
- Compare answers across models.

## I4. Response inspection

For each question, display:

- Original question.
- Reference answer.
- Model answer.
- Model identifier.
- Provider.
- Evaluation result.
- Hallucination label.
- Latency.
- Token usage.
- Prompt variant.

Make it easy to understand why a response received a particular evaluation label.

## I5. Experiment execution

Provide a simple way to:

- Select models.
- Select a dataset.
- Configure sample size.
- Configure repetitions.
- Configure generation parameters.
- Start an experiment.
- Monitor progress.
- Inspect failures.
- View completed results.

Long-running experiments must not block the UI.

## I6. Export

Allow export of:

- CSV results.
- JSON raw responses.
- Experiment configuration.
- Metrics summary.
- Comparison report.

---

# MODULE J — REPORT GENERATION

Generate a structured report for each completed experiment.

Suggested output:

`results/reports/`

A report should include:

1. Experiment information.
2. Research objective.
3. Models evaluated.
4. Dataset information.
5. Methodology.
6. Prompt configuration.
7. Sample size.
8. Evaluation definitions.
9. Accuracy results.
10. Hallucination results.
11. Consistency results.
12. Prompt-sensitivity results.
13. Latency and token usage.
14. Statistical analysis.
15. Limitations.
16. Key findings.
17. Conclusion.

Support CSV and JSON exports.

PDF report generation can be added after the underlying reporting system works.

Never fabricate results or conclusions.

---

# MODULE K — TESTING AND QUALITY ASSURANCE

The application is not complete until it passes meaningful tests.

## K1. Unit tests

Test:

- Accuracy.
- Hallucination classification.
- Consistency.
- Prompt sensitivity.
- Abstention.
- Dataset normalization.
- Model eligibility.
- Response normalization.
- Error classification.
- Metric aggregation.

## K2. Provider tests

Test:

- Valid API response.
- Invalid API key.
- Model not found.
- Rate limiting.
- Server errors.
- Empty response.
- Reasoning-only response.
- Truncated response.
- Timeout.

Mock API calls for automated unit tests.

Live API integration tests should be separately configurable.

Do not require API keys just to run the unit-test suite.

## K3. Experiment tests

Test:

- Successful execution.
- Partial failure.
- Resume functionality.
- Duplicate prevention.
- Repeated trials.
- Metric recalculation.
- Result persistence.

## K4. Dashboard tests

Test:

- Data loading.
- Empty states.
- Filters.
- Experiment selection.
- Export functionality.

## K5. End-to-end test

Run a small experiment with:

- At least two eligible models.
- A small dataset sample.
- Multiple questions.
- At least two repetitions where appropriate.

Verify that responses are saved, evaluated, aggregated, and visible in the dashboard.

---

# 5. SUGGESTED PROJECT ARCHITECTURE

Use this as a target architecture, not as an instruction to blindly reorganize existing files.

```text
llm-hallucination-benchmark/
│
├── providers/
│   ├── base.py
│   ├── config.py
│   ├── factory.py
│   ├── openai_compatible.py
│   ├── gemini.py
│   ├── discovery.py
│   ├── eligibility.py
│   └── retry.py
│
├── datasets/
│   ├── loaders/
│   ├── schemas/
│   ├── processed/
│   └── registry.py
│
├── evaluation/
│   ├── accuracy.py
│   ├── hallucination.py
│   ├── consistency.py
│   ├── prompt_sensitivity.py
│   ├── abstention.py
│   ├── claim_extraction.py
│   ├── evidence_verification.py
│   └── statistical_analysis.py
│
├── experiments/
│   ├── runner.py
│   ├── config.py
│   ├── scheduler.py
│   └── checkpoint.py
│
├── storage/
│   ├── database.py
│   ├── models.py
│   └── repositories.py
│
├── dashboard/
│   ├── app.py
│   ├── pages/
│   └── components/
│
├── reporting/
│   ├── report_generator.py
│   └── exporters.py
│
├── results/
│   ├── experiments/
│   ├── reports/
│   └── model_catalog/
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── end_to_end/
│
├── docs/
│   ├── PROJECT_AUDIT.md
│   ├── IMPLEMENTATION_PLAN.md
│   ├── ARCHITECTURE.md
│   ├── METHODOLOGY.md
│   ├── MODEL_SELECTION.md
│   ├── USER_GUIDE.md
│   └── FINAL_REPORT.md
│
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
└── main.py
```

---

# 6. RESEARCH METHODOLOGY AND EXPERIMENTAL VALIDITY

This project is an academic evaluation, not merely a demonstration of API integrations.

The agent must ensure that the experiment is scientifically defensible.

## 6.1 Controlled comparisons

When comparing models:

- Use the same questions.
- Use equivalent prompt instructions.
- Use comparable generation settings where supported.
- Record model-specific settings.
- Keep dataset samples fixed.
- Record model versions and exact IDs.
- Record evaluation rules.
- Record experiment timestamps.

## 6.2 Prompt sensitivity

Construct prompt variants that preserve the factual question while changing wording or framing.

Do not change the underlying expected answer between variants.

Include neutral and potentially misleading prompt conditions.

## 6.3 Consistency

Separate deterministic testing from stochastic testing.

For temperature-zero experiments, document that temperature zero does not guarantee identical outputs across all providers.

For repeated sampling, record temperature and other generation settings.

## 6.4 Evaluation limitations

Document:

- Reference answer limitations.
- Ambiguous answers.
- Judge-model bias.
- Semantic matching errors.
- Dataset domain limitations.
- Provider outages.
- Model version changes.
- API routing changes.
- Rate limits.

Do not present the results as a universal ranking of model intelligence.

The conclusions should be restricted to the tested models, datasets, prompts, configurations, and evaluation methodology.

---

# 7. SECURITY AND CONFIGURATION

- Keep API keys in `.env`.
- Add `.env` to `.gitignore`.
- Provide `.env.example` with placeholder values only.
- Never print full API keys in logs.
- Validate required environment variables.
- Do not commit raw secrets.
- Do not send private user data to third-party LLMs.
- Use only public benchmark data for this project unless explicitly authorized.
- Clearly document provider data-handling implications.

---

# 8. DEVELOPMENT MILESTONES

Implement in the following order.

## MILESTONE 0 — Audit

Deliver:

- Repository audit.
- Existing architecture map.
- Known issue list.
- Requirement-to-code mapping.
- Prioritized implementation plan.

Exit criteria: We know exactly what is already working and what needs to be built.

## MILESTONE 1 — Provider Gateway Completion

Deliver:

- Unified provider interface.
- Reliable response parsing.
- Reasoning metadata handling.
- Retry and timeout handling.
- Empty response handling.
- Provider eligibility metadata.
- Live inference tests.

Exit criteria: At least four primary candidate models are verified, preferably across different model families, with their free eligibility documented. If four cannot be verified, report the limitation rather than inventing availability.

## MILESTONE 2 — Dataset Pipeline

Deliver:

- SimpleQA loader.
- TruthfulQA loader.
- Unified question schema.
- Validation.
- Sampling.
- Provenance documentation.

Exit criteria: Both datasets can be loaded and inspected consistently.

## MILESTONE 3 — Experiment Engine

Deliver:

- Experiment configuration.
- Model execution.
- Response storage.
- Checkpointing.
- Repeated trials.
- Error handling.
- Reproducibility metadata.

Exit criteria: A small experiment can run across multiple models and save all outputs.

## MILESTONE 4 — Evaluation Engine

Deliver:

- Accuracy.
- Hallucination rate.
- Consistency.
- Prompt sensitivity.
- Abstention.
- Latency.
- Token usage.
- Statistical summaries.

Exit criteria: Metrics are independently tested and recalculable from stored results.

## MILESTONE 5 — Dashboard

Deliver:

- Overview.
- Model comparison.
- Experiment explorer.
- Response inspection.
- Experiment execution.
- Export functionality.

Exit criteria: A user can execute an experiment and understand its results without manually inspecting JSON files.

## MILESTONE 6 — Academic Reporting

Deliver:

- Methodology documentation.
- Model selection report.
- Results report.
- Visualizations.
- Limitations.
- Conclusion.

Exit criteria: A complete academic demonstration and results package exists.

## MILESTONE 7 — LLMTrust Extension

Deliver:

- Claim extraction.
- Evidence verification.
- Claim-level evaluation.
- Detector validation.
- Regression testing.
- Reusable framework interfaces.

Exit criteria: The additional framework operates on stored benchmark responses and produces explainable claim-level results.

---

# 9. DEFINITION OF DONE

The project is complete only when all mandatory Phase 1 criteria are satisfied.

### Core application

- [ ] Existing repository audited.
- [ ] Existing functionality preserved.
- [ ] Multiple providers integrated.
- [ ] Multiple eligible models configured.
- [ ] Free inference eligibility verified.
- [ ] Dataset loaders working.
- [ ] Experiment engine working.
- [ ] Responses persisted.
- [ ] Experiments resumable.
- [ ] Accuracy calculated.
- [ ] Hallucination rate calculated.
- [ ] Consistency calculated.
- [ ] Prompt sensitivity calculated.
- [ ] Latency and token usage captured.
- [ ] Results dashboard working.
- [ ] CSV and JSON exports working.
- [ ] Academic report generated.

### Quality

- [ ] Unit tests pass.
- [ ] Provider error handling tested.
- [ ] End-to-end experiment passes.
- [ ] No hardcoded API keys.
- [ ] No fabricated results.
- [ ] Documentation updated.
- [ ] Setup instructions verified.

### Phase 2

- [ ] Claim extraction.
- [ ] Evidence verification.
- [ ] Claim-level metrics.
- [ ] Detector validation.
- [ ] Regression testing.

Phase 2 can remain explicitly marked as an extension if the academic deadline requires prioritizing Phase 1.

---

# 10. REQUIRED DOCUMENTATION

The agent must maintain:

**README.md**

- Project overview.
- Features.
- Architecture.
- Installation.
- Configuration.
- Running experiments.
- Starting dashboard.
- Running tests.
- Sample results.

**docs/METHODOLOGY.md**

- Research objectives.
- Dataset descriptions.
- Evaluation methodology.
- Metric definitions.
- Prompt design.
- Experimental controls.
- Statistical methods.
- Limitations.

**docs/ARCHITECTURE.md**

- Component architecture.
- Provider gateway.
- Experiment lifecycle.
- Data flow.
- Storage design.
- Dashboard integration.

**docs/MODEL_SELECTION.md**

- Selected models.
- Eligibility.
- Model IDs.
- Selection criteria.
- Excluded candidates.

**docs/FINAL_REPORT.md**

- Research questions.
- Methodology.
- Actual experimental results.
- Comparison tables.
- Visualizations.
- Findings.
- Limitations.
- Conclusion.

---

# 11. AGENT EXECUTION RULES

These rules are especially important.

## Rule 1 — Audit before implementation

Never start by replacing files or creating a completely new project.

Understand the current repository first.

## Rule 2 — Build incrementally

Complete one milestone at a time.

After each milestone:

1. Explain what was implemented.
2. List changed and created files.
3. Run the relevant tests.
4. Report test results.
5. Identify remaining issues.
6. Update the project documentation.

## Rule 3 — Preserve the user's learning ability

The project is also a learning exercise.

For significant implementation decisions, explain:

- What was built.
- Why it was needed.
- How it works.
- What alternatives were considered.
- What the user should understand.

Do not overwhelm the user with enormous unexplained code dumps.

## Rule 4 — Do not fake completion

A module is complete only if its intended functionality has been implemented and tested.

Use the statuses:

- Not started.
- In progress.
- Implemented.
- Tested.
- Blocked.

Do not use a single generic "completed" label for everything.

## Rule 5 — No unnecessary paid inference

If a free model becomes unavailable:

- Retry within configured limits.
- Mark the failure.
- Continue with other eligible models.
- Preserve experiment records.
- Do not silently switch to a paid endpoint.

## Rule 6 — Reproducibility

Every experiment must be reconstructable from its saved configuration, model IDs, dataset sample, prompt, generation parameters, and evaluation rules.

## Rule 7 — Do not stop at a plan

After producing the initial audit and implementation plan, continue with actual implementation.

Only pause for user approval when:

- A destructive change is required.
- A significant architecture change is necessary.
- A paid service or API is proposed.
- Credentials or external permissions are required.
- An important research-design decision cannot safely be inferred.

For ordinary implementation decisions, use engineering judgment and document the choice.

---

# 12. FINAL EXECUTION INSTRUCTION

Start by auditing the repository at:

`D:\Projects\DL_Project\llm-hallucination-benchmark`

Do not ask the user to recreate files that already exist.

Do not assume the previous testing results are current. Verify them where possible.

Your first response should contain:

1. A concise summary of the existing project.
2. A completed / incomplete / broken feature matrix.
3. Important technical risks.
4. A prioritized execution plan.
5. Any genuinely blocking questions.

Then immediately begin implementation, starting with the highest-priority milestone.

The ultimate objective is to deliver a working, scientifically defensible, well-documented LLM Hallucination Benchmark, with LLMTrust as its extensible industry-oriented evolution.

**Build a real product, not just a collection of Python scripts.**
