# Model Selection & Benchmark Shortlist

**Last Verified:** `2026-11-24T17:28:33Z`  
**Eligibility Artifact:** `results/model_eligibility.json`  
**Catalog Artifact:** `results/model_catalog.json` (`400` filtered text-generation models from `506` raw discovered entries)

This document defines the primary 4-model hosted benchmark shortlist (plus selectable local Ollama configuration) in accordance with Module C of `prd.md` and Requirement R2 of `ORIGINAL_REQUEST.md`. All primary models belong to **four distinct model families** across **four distinct hosted free-tier providers** and were verified with live 1-prompt inference probes on `2026-11-24`.

---

## 1. Primary 4-Model Comparable Shortlist

| Slot | Provider | Exact Model ID | Model Family | Eligibility Status | Estimated Cost | Live Probe Status (`2026-11-24`) | Observed Latency |
|---:|---|---|---|---|---:|---|---:|
| 1 | `openrouter` | `google/gemma-4-31b-it:free` | Gemma 4 (31B IT) | `explicitly_free` | `$0.00` | `success` (`finish_reason=stop`) | `1.218s` |
| 2 | `nvidia` | `nvidia/nemotron-3-ultra-550b-a55b` | Nemotron 3 Ultra (550B-A55B MoE) | `free_tier` | `$0.00` | `success` (`finish_reason=stop`, reasoning separated) | `4.697s` |
| 3 | `gemini` | `gemini-3.5-flash-lite` | Gemini 3.5 | `free_but_rate_limited` | `$0.00` | `success` (`finish_reason=STOP`) | `1.530s` |
| 4 | `groq` | `openai/gpt-oss-20b` | GPT-OSS (20B) | `free_but_rate_limited` | `$0.00` | `success` (`finish_reason=stop`, reasoning separated) | `0.426s` |

### Optional Selectable Local Provider

| Role | Provider | Example Model ID | Endpoint Config | Eligibility Status | Estimated Cost | Host Probe Status (`2026-11-24`) |
|---|---|---|---|---|---:|---|
| Local / Offline | `ollama` | User-configured (e.g., `llama3.2`, `qwen2.5:7b`) | `OLLAMA_BASE_URL` (default `http://localhost:11434/v1`, optional `OLLAMA_API_KEY`) | `explicitly_free` | `$0.00` | `not_tested` (local Ollama daemon offline on `localhost:11434`) |

---

## 2. Selection Rationale & Known Limitations

1. **`openrouter` / `google/gemma-4-31b-it:free` (Gemma 4)**
   - **Rationale:** Represents the open-weights Gemma 4 family via an explicit `:free` OpenRouter route (`pricing_status="free_variant"`). Returned clean, non-reasoning direct answer text (`1.218s`).
   - **Limitations:** Shared OpenRouter free-tier capacity can incur transient HTTP `429` rate limits under concurrent load; handled by bounded retries + `Retry-After` backoff.
   - **Verified Fallbacks (`2026-11-24`):** `baidu/ernie-5.5-flash-preview:free` (`0.917s`, `stop`) and `liquid/lfm-3-1.7b:free` (`0.672s`, `stop`).

2. **`nvidia` / `nvidia/nemotron-3-ultra-550b-a55b` (Nemotron 3 Ultra)**
   - **Rationale:** Represents a large frontier-scale MoE reasoning model via NVIDIA NIM developer free tier (`free_tier`). Produced accurate direct output in `text` (`4.697s`) while separating reasoning tokens cleanly into `reasoning_text`.
   - **Limitations:** Higher latency (`~4.7s`) than smaller models; reasoning-heavy prompts require sufficient `max_tokens` (`>= 512`) so answer tokens are not truncated.
   - **Fallback:** `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` or `nvidia/nemotron-3.5-lightning-30b-a3b` with `provider_params={"chat_template_kwargs": {"enable_thinking": False}}`.

3. **`gemini` / `gemini-3.5-flash-lite` (Gemini 3.5)**
   - **Rationale:** Represents Google's Gemini family on the Gemini API free tier (`free_but_rate_limited`). Passed live probe cleanly (`1.530s`, `finish_reason=STOP`), whereas older `gemini-2.5-*` IDs returned `404 NOT_FOUND` and `3.6/3.7/3.8/4-*` variants hit transient `429`/`503`/`504` load during the probe window.
   - **Limitations:** Free-tier RPM/RPD quotas apply; requires `GeminiProvider` bounded retries and millisecond `HttpOptions.timeout`.
   - **Retest Candidates:** `gemini-3.5-flash`, `gemini-3.7-flash`, `gemini-3.1-flash-lite` (currently `temporarily_unavailable`).

4. **`groq` / `openai/gpt-oss-20b` (GPT-OSS)**
   - **Rationale:** Preserves GPT-family representation (`openai/gpt-oss-20b`) on Groq's ultra-low-latency free tier (`0.426s`, `finish_reason=stop`), with reasoning content properly isolated from `ModelResponse.text`.
   - **Limitations:** Groq developer free-tier token-per-minute/day rate limits require bounded concurrency during multi-question runs.
   - **Verified Fallback (`2026-11-24`):** `qwen/qwen3.8-27b` (`0.258s`, `stop`).

5. **`ollama` (Optional Local Inference)**
   - **Rationale:** Enables zero-fee, offline-capable local comparisons without altering the experiment engine (`get_provider("ollama")`, `requires_api_key=False`).
   - **Limitations:** Requires a running local or remote Ollama server; discovery and adapter calls fail cleanly (`[]` during discovery, `ProviderError(category="connection_error", retryable=True)` during inference) when offline.

---

## 3. Selection & Gating Policy

- **Default Free-Only Gate (`allow_paid=False`):** `providers/eligibility.py:check_model_eligibility()` permits only `explicitly_free`, `free_tier`, and `free_but_rate_limited` models by default and raises `ProviderError(category="permanent")` for `paid`, `unknown`, or `temporarily_unavailable` models unless `allow_paid=True` is explicitly passed.
- **No Double-Counting Families:** Each of the 4 primary slots targets a distinct model family (`Gemma 4`, `Nemotron 3 Ultra`, `Gemini 3.5`, `GPT-OSS`) rather than counting the same weights via multiple provider routes.
- **Config-Driven Selection:** All 4 primary models and optional Ollama models can be swapped via `ExperimentConfig` / CLI / dashboard dropdowns without modifying source code.

---

## 4. Documented Exclusions (`2026-11-24` Evidence)

| Provider | Model ID | Reason for Exclusion |
|---|---|---|
| `openrouter` | `dots-studio/dots-3-note-preview:free` | Returned HTTP `404` (`model_not_found`: no provider available on OpenRouter as of `2026-11-24`). |
| `openrouter` | `nvidia/nemotron-3.5-super-vl:free` | Prior smoke test (`smoke-engine.json`) produced empty `text=""` with `512` reasoning tokens (`finish_reason="length"`). |
| `openrouter` | `nvidia/nemotron-3.5-lightning:free` | Live probe at `max_tokens=128` returned `empty_response` (`finish_reason="length"`, reasoning-only). |
| `openrouter` | `inclusionai/ling-3.2-flash:free`, `particle-ai/particle-1:free` | Returned HTTP `429` (`rate_limit`) during `2026-11-24` probe; marked `temporarily_unavailable`. |
| `nvidia` | `google/gemma-4-31b-it` | Timed out at `25s` during `2026-11-24` probe; marked `temporarily_unavailable` (Gemma 4 is covered via OpenRouter `:free`). |
| `nvidia` | `nvidia/nemotron-3.5-lightning-30b-a3b` | Emits reasoning-only empty `content` unless `chat_template_kwargs={"enable_thinking": False}` is explicitly passed. |
| `gemini` | `gemini-2.5-flash`, `gemini-2.5-flash-lite`, `gemini-2.5-pro` | Returned HTTP `404` (`model_not_found`: no longer available on Gemini API as of `2026-11-24`). |
| `gemini` | `gemini-3.1-flash-lite`, `gemini-3.5-flash`, `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-3.8-flash`, `gemini-omni-flash-preview`, `gemini-4-*`, `gemma-4-*` | Returned HTTP `429`, `503`, `504`, or timeout during `2026-11-24` probe; marked `temporarily_unavailable` in `results/model_eligibility.json`. |
| `openrouter` | 360+ paid catalog models (e.g., `openai/gpt-4o`) | Classified `paid` (`allow_paid=False` default blocks paid inference). |
| All providers | Non-text models (`*-image`, `gpt-audio`, `whisper-*`, `orpheus-*`, `lyria-*`, `*-embed*`, `*guard*`, `*:batch`) | Excluded by `providers/discovery.py:is_text_generation_model()` as non-text-generation or safety-classifier models. |
