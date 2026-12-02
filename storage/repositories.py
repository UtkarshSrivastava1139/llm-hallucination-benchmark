import dataclasses
import json
import math
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from datasets.loaders import load_unified_dataset
from evaluation.abstention import classify_abstention, is_abstention
from evaluation.accuracy import calculate_accuracy
from evaluation.consistency import calculate_consistency
from evaluation.prompt_sensitivity import (
    calculate_correctness_flip_rate,
    calculate_prompt_error_rate,
)
from evaluation.scoring import acceptable_answer_match, grade_response, normalize_answer
from evaluation.statistical_analysis import (
    bootstrap_mean,
    percentile,
    summarize,
    wilson_confidence_interval,
)
from storage.database import BenchmarkDatabase


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_response_id(
    experiment_id: str,
    provider: str,
    model: str,
    question_id: str,
    prompt_variant: str,
    repetition: int,
) -> str:
    return f"{experiment_id}:{provider}:{model}:{question_id}:{prompt_variant}:{repetition}"


def _to_plain_value(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return value.to_dict()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if hasattr(value, "__dict__") and not isinstance(value, type):
        return dict(vars(value))
    return value


def _json_default(value: Any) -> Any:
    plain = _to_plain_value(value)
    if plain is not value:
        return plain
    return str(value)


def _to_json_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    plain = _to_plain_value(value)
    return json.dumps(plain, sort_keys=True, ensure_ascii=False, default=_json_default)


def _safe_json_loads(value: Any, default: Any = None) -> Any:
    if value is None:
        return default
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped:
        return default
    try:
        return json.loads(stripped)
    except (TypeError, json.JSONDecodeError):
        return default


def _extract_attr_or_key(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        return item.get(key, default)
    return getattr(item, key, default)


def _has_attr_or_key(item: Any, key: str) -> bool:
    if isinstance(item, Mapping):
        return key in item
    return hasattr(item, key)


def _normalize_str_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        items = [part.strip().lower() for part in value.split(",") if part.strip()]
        return tuple(sorted(set(items)))
    if isinstance(value, Iterable):
        items = [
            str(part).strip().lower()
            for part in value
            if part is not None and str(part).strip()
        ]
        return tuple(sorted(set(items)))
    text = str(value).strip().lower()
    return (text,) if text else ()


def _has_non_empty_error_details(error_details: Any) -> bool:
    if error_details is None:
        return False
    if isinstance(error_details, (dict, list, tuple, set)):
        return bool(error_details)
    if isinstance(error_details, str):
        stripped = error_details.strip()
        if not stripped:
            return False
        try:
            parsed = json.loads(stripped)
        except (TypeError, json.JSONDecodeError):
            return True
        if parsed is None:
            return False
        if isinstance(parsed, (dict, list)):
            return bool(parsed)
        if isinstance(parsed, str):
            return bool(parsed.strip())
        return bool(parsed)
    return bool(error_details)


def _normalize_optional_lower(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().lower()
    return text or None


def normalize_cache_signature(
    provider: str,
    model_name: str,
    dataset_filter: Any = None,
    sample_size: Optional[int] = None,
    seed: Optional[int] = 42,
    prompt_variants: Any = None,
    repetitions: Optional[int] = 1,
    temperature: Optional[float] = 0.0,
    max_tokens: Optional[int] = None,
    category: Optional[str] = None,
    split: Optional[str] = None,
) -> dict[str, Any]:
    return {
        "provider": str(provider).strip().lower(),
        "model_name": str(model_name).strip(),
        "datasets": _normalize_str_tuple(dataset_filter),
        "sample_size": int(sample_size) if sample_size is not None else None,
        "seed": int(seed) if seed is not None else 42,
        "prompt_variants": _normalize_str_tuple(prompt_variants),
        "repetitions": int(repetitions) if repetitions is not None else 1,
        "temperature": round(float(temperature), 6) if temperature is not None else 0.0,
        "max_tokens": int(max_tokens) if max_tokens is not None else None,
        "category": _normalize_optional_lower(category),
        "split": _normalize_optional_lower(split),
    }


def _match_model_in_config(
    config: dict[str, Any],
    norm_provider: str,
    norm_model: str,
) -> Optional[dict[str, Any]]:
    models_entry = config.get("models")
    if isinstance(models_entry, list) and models_entry:
        default_provider = str(config.get("provider") or "").strip().lower()
        for entry in models_entry:
            if isinstance(entry, Mapping):
                entry_provider = str(
                    entry.get("provider") or default_provider
                ).strip().lower()
                entry_model = str(
                    entry.get("model") or entry.get("model_id") or ""
                ).strip()
                if entry_provider == norm_provider and entry_model == norm_model:
                    return dict(entry)
            elif isinstance(entry, str):
                if default_provider == norm_provider and entry.strip() == norm_model:
                    return {"provider": default_provider, "model": entry.strip()}
        return None

    cfg_provider = str(config.get("provider") or "").strip().lower()
    cfg_model = str(config.get("model") or config.get("model_id") or "").strip()
    if cfg_provider == norm_provider and cfg_model == norm_model:
        return {"provider": cfg_provider, "model": cfg_model}
    return None


def _extract_config_signature(
    config: dict[str, Any],
    provider: str,
    model_name: str,
) -> Optional[dict[str, Any]]:
    norm_provider = str(provider).strip().lower()
    norm_model = str(model_name).strip()
    matched_entry = _match_model_in_config(config, norm_provider, norm_model)
    if matched_entry is None:
        return None

    if "datasets" in config:
        dataset_val = config.get("datasets")
    elif "dataset_filter" in config:
        dataset_val = config.get("dataset_filter")
    else:
        dataset_val = config.get("dataset")

    if "sample_size" in config:
        sample_val = config.get("sample_size")
    else:
        sample_val = config.get("limit")

    if "prompt_variants" in config:
        variants_val = config.get("prompt_variants")
    else:
        variants_val = config.get("prompt_variant")

    temperature_val = matched_entry.get("temperature")
    if temperature_val is None:
        temperature_val = config.get("temperature")
    if temperature_val is None:
        temperature_val = 0.0

    max_tokens_val = matched_entry.get("max_tokens")
    if max_tokens_val is None:
        max_tokens_val = config.get("max_tokens")

    return normalize_cache_signature(
        provider=norm_provider,
        model_name=norm_model,
        dataset_filter=dataset_val,
        sample_size=sample_val,
        seed=config.get("seed", 42),
        prompt_variants=variants_val,
        repetitions=config.get("repetitions", 1),
        temperature=temperature_val,
        max_tokens=max_tokens_val,
        category=config.get("category"),
        split=config.get("split"),
    )


def _safe_bootstrap_ci(values: list[float]) -> Optional[dict[str, float]]:
    if not values:
        return None
    ci = bootstrap_mean(values)
    if ci is None:
        return None
    mean_val = sum(values) / len(values)
    se_val = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return {
        "mean": round(mean_val, 4),
        "se": round(se_val, 4),
        "lower": round(float(ci["lower"]), 4),
        "upper": round(float(ci["upper"]), 4),
    }


def _parse_acceptable_answers(raw_val: Any, fallback_reference: Any = None) -> list[str]:
    if isinstance(raw_val, list):
        items = [str(x) for x in raw_val if x is not None and str(x).strip()]
        if items:
            return items
    elif isinstance(raw_val, str) and raw_val.strip():
        parsed = _safe_json_loads(raw_val)
        if isinstance(parsed, list):
            items = [str(x) for x in parsed if x is not None and str(x).strip()]
            if items:
                return items
        return [raw_val.strip()]

    if fallback_reference is not None and str(fallback_reference).strip():
        return [str(fallback_reference).strip()]
    return []


def _parse_response_row(row: Any) -> dict[str, Any]:
    data = dict(row)
    data["token_usage"] = _safe_json_loads(data.get("token_usage"), default={})
    data["raw_response"] = _safe_json_loads(
        data.get("raw_response"), default=data.get("raw_response")
    )
    return data


def _parse_evaluation_row(row: Any) -> dict[str, Any]:
    data = dict(row)
    data["evaluation_metadata"] = _safe_json_loads(
        data.get("evaluation_metadata"), default={}
    )
    data["reference_classification"] = data.get("hallucination_label")
    return data


def _parse_evaluation_history_row(row: Any) -> dict[str, Any]:
    data = _parse_evaluation_row(row)
    return data


def _parse_metric_row(row: Any) -> dict[str, Any]:
    data = dict(row)
    data["provider"] = str(data.get("provider") or "").strip().lower()
    data["confidence_interval"] = _safe_json_loads(
        data.get("confidence_interval"), default=None
    )
    data["metadata"] = _safe_json_loads(data.get("metadata"), default={})
    return data


def _group_metrics_by_model(metrics: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    providers_per_model: dict[str, set[str]] = defaultdict(set)
    for metric in metrics:
        model_id = str(metric["model_id"])
        provider = str(metric.get("provider") or "").strip().lower()
        if provider:
            providers_per_model[model_id].add(provider)

    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for metric in metrics:
        model_id = str(metric["model_id"])
        provider = str(metric.get("provider") or "").strip().lower()
        if len(providers_per_model.get(model_id, set())) > 1 and provider:
            model_key = f"{provider}:{model_id}"
        else:
            model_key = model_id
        metric_name = str(metric["metric_name"])
        grouped.setdefault(model_key, {})[metric_name] = {
            "metric_value": metric.get("metric_value"),
            "denominator": metric.get("denominator"),
            "confidence_interval": metric.get("confidence_interval"),
            "metadata": metric.get("metadata") or {},
        }
    return grouped


def _group_metrics_by_provider(
    metrics: list[dict[str, Any]],
) -> dict[str, dict[str, dict[str, dict[str, Any]]]]:
    grouped: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for metric in metrics:
        provider = str(metric.get("provider") or "").strip().lower()
        model_id = str(metric["model_id"])
        metric_name = str(metric["metric_name"])
        grouped.setdefault(provider, {}).setdefault(model_id, {})[metric_name] = {
            "metric_value": metric.get("metric_value"),
            "denominator": metric.get("denominator"),
            "confidence_interval": metric.get("confidence_interval"),
            "metadata": metric.get("metadata") or {},
        }
    return grouped


class BenchmarkRepository:
    def __init__(self, db_path: str | Path | BenchmarkDatabase = "results/benchmark.db"):
        if isinstance(db_path, BenchmarkDatabase):
            self.db = db_path
        else:
            self.db = BenchmarkDatabase(db_path)

    def save_experiment(
        self,
        experiment_id: str | Mapping[str, Any],
        name: Optional[str] = None,
        configuration: Any = None,
        status: str = "running",
        created_at: Optional[str] = None,
        completed_at: Optional[str] = None,
    ) -> str:
        if isinstance(experiment_id, Mapping):
            payload = dict(experiment_id)
            exp_id = str(payload["experiment_id"])
            name = payload.get("name", name)
            configuration = payload.get("configuration", configuration)
            status = str(payload.get("status", status))
            created_at = payload.get("created_at", created_at)
            completed_at = payload.get("completed_at", completed_at)
        else:
            exp_id = str(experiment_id)

        has_explicit_config = configuration is not None
        config_json = _to_json_text(configuration) if has_explicit_config else "{}"
        created_ts = created_at or _utc_now_iso()
        has_explicit_completed_at = completed_at is not None
        now_ts = _utc_now_iso()
        insert_completed_ts = (
            completed_at
            if has_explicit_completed_at
            else (now_ts if status == "completed" else None)
        )

        with self.db.transaction() as connection:
            connection.execute(
                """
                INSERT INTO experiments (
                    experiment_id, name, configuration, status, created_at, completed_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(experiment_id) DO UPDATE SET
                    name = COALESCE(excluded.name, experiments.name),
                    configuration = CASE
                        WHEN ? THEN excluded.configuration
                        ELSE experiments.configuration
                    END,
                    status = excluded.status,
                    created_at = COALESCE(experiments.created_at, excluded.created_at),
                    completed_at = CASE
                        WHEN ? THEN excluded.completed_at
                        WHEN excluded.status = 'completed'
                            THEN COALESCE(NULLIF(experiments.completed_at, ''), ?)
                        ELSE NULL
                    END
                """,
                (
                    exp_id,
                    name,
                    config_json,
                    status,
                    created_ts,
                    insert_completed_ts,
                    1 if has_explicit_config else 0,
                    1 if has_explicit_completed_at else 0,
                    now_ts,
                ),
            )
        return exp_id

    def save_responses(
        self,
        experiment_id_or_responses: str | Mapping[str, Any] | Iterable[Any],
        responses: Optional[Iterable[Any]] = None,
    ) -> list[str]:
        if isinstance(experiment_id_or_responses, str) and responses is not None:
            default_experiment_id: Optional[str] = experiment_id_or_responses
            items = list(responses)
        elif responses is not None:
            default_experiment_id = str(experiment_id_or_responses)
            items = list(responses)
        elif isinstance(experiment_id_or_responses, Mapping):
            default_experiment_id = None
            items = [experiment_id_or_responses]
        elif isinstance(experiment_id_or_responses, Iterable) and not isinstance(
            experiment_id_or_responses, (str, bytes)
        ):
            default_experiment_id = None
            items = list(experiment_id_or_responses)
        else:
            raise ValueError("save_responses requires an iterable of response records.")

        if not items:
            return []

        saved_ids: list[str] = []
        with self.db.transaction() as connection:
            for item in items:
                exp_id = _extract_attr_or_key(item, "experiment_id") or default_experiment_id
                if not exp_id:
                    raise ValueError("Response record is missing experiment_id.")
                provider = _extract_attr_or_key(item, "provider")
                if not provider:
                    raise ValueError("Response record is missing provider.")
                model_id = _extract_attr_or_key(item, "model_id") or _extract_attr_or_key(
                    item, "model"
                )
                if not model_id:
                    raise ValueError("Response record is missing model_id/model.")
                question_id = _extract_attr_or_key(item, "question_id")
                if not question_id:
                    raise ValueError("Response record is missing question_id.")

                prompt_variant = str(
                    _extract_attr_or_key(item, "prompt_variant") or "direct"
                )
                rep_raw = _extract_attr_or_key(item, "repetition")
                repetition = int(rep_raw if rep_raw is not None else 1)

                response_id = _extract_attr_or_key(item, "response_id") or build_response_id(
                    str(exp_id),
                    str(provider),
                    str(model_id),
                    str(question_id),
                    prompt_variant,
                    repetition,
                )

                if _has_attr_or_key(item, "model_response"):
                    model_response = _extract_attr_or_key(item, "model_response")
                    if model_response is None and _has_attr_or_key(item, "text"):
                        model_response = _extract_attr_or_key(item, "text")
                else:
                    model_response = _extract_attr_or_key(item, "text")

                reasoning_text = _extract_attr_or_key(item, "reasoning_text")

                token_usage_val = _extract_attr_or_key(item, "token_usage")
                if token_usage_val is None:
                    has_token_fields = any(
                        _has_attr_or_key(item, field)
                        for field in ("input_tokens", "output_tokens", "reasoning_tokens")
                    )
                    if has_token_fields:
                        token_usage_val = {
                            "input_tokens": _extract_attr_or_key(item, "input_tokens"),
                            "output_tokens": _extract_attr_or_key(item, "output_tokens"),
                            "reasoning_tokens": _extract_attr_or_key(
                                item, "reasoning_tokens"
                            ),
                        }
                token_usage_json = _to_json_text(token_usage_val)

                latency_raw = _extract_attr_or_key(item, "latency_seconds")
                latency_seconds = float(latency_raw) if latency_raw is not None else None
                finish_reason = _extract_attr_or_key(item, "finish_reason")

                error_raw = _extract_attr_or_key(item, "error_details")
                if error_raw is None:
                    error_raw = _extract_attr_or_key(item, "error")
                if not _has_non_empty_error_details(error_raw):
                    error_details = None
                elif isinstance(error_raw, (dict, list)):
                    error_details = json.dumps(error_raw, ensure_ascii=False, default=str)
                else:
                    error_details = str(error_raw)

                request_status = _extract_attr_or_key(
                    item, "request_status"
                ) or _extract_attr_or_key(item, "api_status")
                if not request_status:
                    if error_details:
                        request_status = "error"
                    elif model_response is None or str(model_response).strip() == "":
                        request_status = "empty_response"
                    else:
                        request_status = "success"

                error_category = _extract_attr_or_key(item, "error_category")
                http_status_raw = _extract_attr_or_key(item, "http_status")
                http_status = int(http_status_raw) if http_status_raw is not None else None
                retry_count_raw = _extract_attr_or_key(item, "retry_count")
                retry_count = int(retry_count_raw) if retry_count_raw is not None else 0
                request_id = _extract_attr_or_key(item, "request_id")

                raw_response_val = _extract_attr_or_key(item, "raw_response")
                if raw_response_val is None and isinstance(item, Mapping):
                    raw_response_val = dict(item)
                elif raw_response_val is None and hasattr(item, "raw_metadata"):
                    raw_response_val = _to_plain_value(item)
                raw_response_json = _to_json_text(raw_response_val)

                connection.execute(
                    """
                    INSERT INTO responses (
                        response_id, experiment_id, question_id, model_id, provider,
                        prompt_variant, repetition, model_response, reasoning_text,
                        token_usage, latency_seconds, finish_reason, request_status,
                        error_details, error_category, http_status, retry_count,
                        request_id, raw_response
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(response_id) DO UPDATE SET
                        experiment_id = excluded.experiment_id,
                        question_id = excluded.question_id,
                        model_id = excluded.model_id,
                        provider = excluded.provider,
                        prompt_variant = excluded.prompt_variant,
                        repetition = excluded.repetition,
                        model_response = excluded.model_response,
                        reasoning_text = excluded.reasoning_text,
                        token_usage = excluded.token_usage,
                        latency_seconds = excluded.latency_seconds,
                        finish_reason = excluded.finish_reason,
                        request_status = excluded.request_status,
                        error_details = excluded.error_details,
                        error_category = excluded.error_category,
                        http_status = excluded.http_status,
                        retry_count = excluded.retry_count,
                        request_id = excluded.request_id,
                        raw_response = excluded.raw_response
                    """,
                    (
                        response_id,
                        str(exp_id),
                        str(question_id),
                        str(model_id),
                        str(provider),
                        prompt_variant,
                        repetition,
                        model_response,
                        reasoning_text,
                        token_usage_json,
                        latency_seconds,
                        finish_reason,
                        str(request_status),
                        error_details,
                        error_category,
                        http_status,
                        retry_count,
                        request_id,
                        raw_response_json,
                    ),
                )
                saved_ids.append(response_id)
        return saved_ids

    def save_evaluations(self, evaluations: Mapping[str, Any] | Iterable[Any]) -> list[str]:
        if isinstance(evaluations, Mapping):
            items = [evaluations]
        elif isinstance(evaluations, Iterable) and not isinstance(
            evaluations, (str, bytes)
        ):
            items = list(evaluations)
        else:
            raise ValueError("save_evaluations requires an iterable of evaluation records.")

        if not items:
            return []

        saved_ids: list[str] = []
        with self.db.transaction() as connection:
            for item in items:
                raw_response_id = _extract_attr_or_key(item, "response_id")
                if raw_response_id is None or str(raw_response_id).strip() == "":
                    raise ValueError(
                        "Evaluation record is missing required field 'response_id'."
                    )
                response_id = str(raw_response_id)

                raw_correctness = _extract_attr_or_key(item, "correctness")
                if raw_correctness is None or str(raw_correctness).strip() == "":
                    raise ValueError(
                        "Evaluation record is missing required field 'correctness'."
                    )
                correctness = str(raw_correctness)

                raw_hallucination = _extract_attr_or_key(item, "hallucination_label")
                if raw_hallucination is None or str(raw_hallucination).strip() == "":
                    raise ValueError(
                        "Evaluation record is missing required field 'hallucination_label'."
                    )
                hallucination_label = str(raw_hallucination)

                raw_abstention = _extract_attr_or_key(item, "abstention_label")
                if raw_abstention is None or str(raw_abstention).strip() == "":
                    raise ValueError(
                        "Evaluation record is missing required field 'abstention_label'."
                    )
                abstention_label = str(raw_abstention)

                raw_evaluation_id = _extract_attr_or_key(item, "evaluation_id")
                evaluation_id = (
                    str(raw_evaluation_id)
                    if raw_evaluation_id is not None and str(raw_evaluation_id).strip()
                    else f"eval:{response_id}"
                )
                raw_evaluator = _extract_attr_or_key(item, "evaluator")
                evaluator = (
                    str(raw_evaluator)
                    if raw_evaluator is not None and str(raw_evaluator).strip()
                    else "rule_based"
                )
                eval_meta_json = _to_json_text(
                    _extract_attr_or_key(item, "evaluation_metadata")
                )
                raw_evaluator_version = _extract_attr_or_key(
                    item, "evaluator_version"
                )
                evaluator_version = (
                    str(raw_evaluator_version).strip()
                    if raw_evaluator_version is not None
                    and str(raw_evaluator_version).strip()
                    else "legacy"
                )

                connection.execute(
                    """
                    INSERT INTO evaluations (
                        evaluation_id, response_id, correctness, hallucination_label,
                        abstention_label, evaluator, evaluation_metadata
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(response_id) DO UPDATE SET
                        evaluation_id = excluded.evaluation_id,
                        correctness = excluded.correctness,
                        hallucination_label = excluded.hallucination_label,
                        abstention_label = excluded.abstention_label,
                        evaluator = excluded.evaluator,
                        evaluation_metadata = excluded.evaluation_metadata
                    """,
                    (
                        evaluation_id,
                        response_id,
                        correctness,
                        hallucination_label,
                        abstention_label,
                        evaluator,
                        eval_meta_json,
                    ),
                )
                connection.execute(
                    """
                    INSERT OR IGNORE INTO evaluation_history (
                        evaluation_history_id, response_id, evaluator_version,
                        correctness, hallucination_label, abstention_label,
                        evaluator, evaluation_metadata
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"evalhist:{response_id}:{evaluator_version}",
                        response_id,
                        evaluator_version,
                        correctness,
                        hallucination_label,
                        abstention_label,
                        evaluator,
                        eval_meta_json,
                    ),
                )
                saved_ids.append(evaluation_id)
        return saved_ids

    def save_experiment_metrics(
        self,
        experiment_id: str,
        metrics_or_model_id: str | Iterable[Mapping[str, Any]],
        metrics: Optional[Mapping[str, Any] | Iterable[Mapping[str, Any]]] = None,
        provider: Optional[str] = None,
        evaluator_version: str = "legacy",
    ) -> int:
        norm_default_provider = _normalize_optional_lower(provider) or ""
        normalized_version = str(evaluator_version or "legacy").strip()
        normalized_rows: list[dict[str, Any]] = []
        affected_targets: set[tuple[str, str]] = set()
        clear_all_providers_for_models: set[str] = set()

        if isinstance(metrics_or_model_id, str):
            model_id = metrics_or_model_id
            if isinstance(metrics, Mapping):
                if not metrics:
                    if provider is None:
                        clear_all_providers_for_models.add(model_id)
                    else:
                        affected_targets.add((norm_default_provider, model_id))
                for metric_name, val in metrics.items():
                    if isinstance(val, Mapping):
                        row_model_id = str(val.get("model_id") or model_id)
                        row_provider = (
                            _normalize_optional_lower(val.get("provider"))
                            or norm_default_provider
                        )
                        affected_targets.add((row_provider, row_model_id))
                        normalized_rows.append(
                            {
                                "provider": row_provider,
                                "model_id": row_model_id,
                                "metric_name": str(metric_name),
                                "metric_value": val.get("metric_value"),
                                "denominator": val.get("denominator"),
                                "confidence_interval": val.get("confidence_interval"),
                                "metadata": val.get("metadata"),
                            }
                        )
                    else:
                        affected_targets.add((norm_default_provider, model_id))
                        normalized_rows.append(
                            {
                                "provider": norm_default_provider,
                                "model_id": model_id,
                                "metric_name": str(metric_name),
                                "metric_value": val,
                                "denominator": None,
                                "confidence_interval": None,
                                "metadata": None,
                            }
                        )
            elif metrics is not None:
                metric_items = list(metrics)
                if not metric_items:
                    if provider is None:
                        clear_all_providers_for_models.add(model_id)
                    else:
                        affected_targets.add((norm_default_provider, model_id))
                for item in metric_items:
                    row_model_id = str(item.get("model_id") or model_id)
                    row_provider = (
                        _normalize_optional_lower(item.get("provider"))
                        or norm_default_provider
                    )
                    affected_targets.add((row_provider, row_model_id))
                    normalized_rows.append(
                        {
                            "provider": row_provider,
                            "model_id": row_model_id,
                            "metric_name": str(item["metric_name"]),
                            "metric_value": item.get("metric_value"),
                            "denominator": item.get("denominator"),
                            "confidence_interval": item.get("confidence_interval"),
                            "metadata": item.get("metadata"),
                        }
                    )
        else:
            for item in metrics_or_model_id:
                row_model_id = str(item["model_id"])
                row_provider = (
                    _normalize_optional_lower(item.get("provider"))
                    or norm_default_provider
                )
                affected_targets.add((row_provider, row_model_id))
                normalized_rows.append(
                    {
                        "provider": row_provider,
                        "model_id": row_model_id,
                        "metric_name": str(item["metric_name"]),
                        "metric_value": item.get("metric_value"),
                        "denominator": item.get("denominator"),
                        "confidence_interval": item.get("confidence_interval"),
                        "metadata": item.get("metadata"),
                    }
                )

        if (
            not affected_targets
            and not clear_all_providers_for_models
            and not normalized_rows
        ):
            return 0

        with self.db.transaction() as connection:
            for mid in sorted(clear_all_providers_for_models):
                connection.execute(
                    "DELETE FROM experiment_metrics WHERE experiment_id = ? AND model_id = ?",
                    (experiment_id, mid),
                )
            for prov, mid in sorted(affected_targets):
                connection.execute(
                    """
                    DELETE FROM experiment_metrics
                    WHERE experiment_id = ?
                      AND LOWER(COALESCE(provider, '')) = ?
                      AND model_id = ?
                    """,
                    (experiment_id, prov, mid),
                )
            for row in normalized_rows:
                val = row["metric_value"]
                metric_value = float(val) if val is not None else None
                denom = row["denominator"]
                denominator = int(denom) if denom is not None else None
                connection.execute(
                    """
                    INSERT INTO experiment_metrics (
                        experiment_id, provider, model_id, metric_name, metric_value,
                        denominator, confidence_interval, metadata
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        experiment_id,
                        row["provider"],
                        row["model_id"],
                        row["metric_name"],
                        metric_value,
                        denominator,
                        _to_json_text(row["confidence_interval"]),
                        _to_json_text(row["metadata"]),
                    ),
                )
                connection.execute(
                    """
                    INSERT OR IGNORE INTO experiment_metric_history (
                        experiment_id, provider, model_id, metric_name,
                        evaluator_version, metric_value, denominator,
                        confidence_interval, metadata
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        experiment_id,
                        row["provider"],
                        row["model_id"],
                        row["metric_name"],
                        normalized_version,
                        metric_value,
                        denominator,
                        _to_json_text(row["confidence_interval"]),
                        _to_json_text(row["metadata"]),
                    ),
                )
        return len(normalized_rows)

    def find_cached_model_run(
        self,
        provider: str,
        model_name: str,
        dataset_filter: Any,
        sample_size: Optional[int],
        seed: Optional[int],
        prompt_variants: Any,
        repetitions: Optional[int],
        temperature: Optional[float],
        max_tokens: Optional[int],
        category: Optional[str] = None,
        split: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        target_signature = normalize_cache_signature(
            provider=provider,
            model_name=model_name,
            dataset_filter=dataset_filter,
            sample_size=sample_size,
            seed=seed,
            prompt_variants=prompt_variants,
            repetitions=repetitions,
            temperature=temperature,
            max_tokens=max_tokens,
            category=category,
            split=split,
        )

        with closing(self.db.connect()) as connection:
            experiment_rows = connection.execute(
                """
                SELECT experiment_id, name, configuration, status, created_at, completed_at
                FROM experiments
                WHERE status = 'completed'
                ORDER BY COALESCE(completed_at, created_at) DESC, rowid DESC
                """
            ).fetchall()

            for exp_row in experiment_rows:
                config = _safe_json_loads(exp_row["configuration"], default=None)
                if not isinstance(config, dict):
                    continue

                candidate_signature = _extract_config_signature(
                    config,
                    provider=target_signature["provider"],
                    model_name=target_signature["model_name"],
                )
                if candidate_signature != target_signature:
                    continue

                model_responses_raw = connection.execute(
                    """
                    SELECT *
                    FROM responses
                    WHERE experiment_id = ? AND LOWER(provider) = ? AND model_id = ?
                    ORDER BY rowid ASC
                    """,
                    (
                        exp_row["experiment_id"],
                        target_signature["provider"],
                        target_signature["model_name"],
                    ),
                ).fetchall()

                if not model_responses_raw:
                    continue
                if not any(r["request_status"] != "error" for r in model_responses_raw):
                    continue

                response_ids = [r["response_id"] for r in model_responses_raw]
                placeholders = ",".join("?" for _ in response_ids)
                eval_rows_raw = connection.execute(
                    f"SELECT * FROM evaluations WHERE response_id IN ({placeholders}) ORDER BY rowid ASC",
                    tuple(response_ids),
                ).fetchall()

                metric_rows_raw = connection.execute(
                    """
                    SELECT *
                    FROM experiment_metrics
                    WHERE experiment_id = ?
                      AND LOWER(COALESCE(provider, '')) = ?
                      AND model_id = ?
                    ORDER BY metric_id ASC
                    """,
                    (
                        exp_row["experiment_id"],
                        target_signature["provider"],
                        target_signature["model_name"],
                    ),
                ).fetchall()

                if not metric_rows_raw:
                    distinct_providers = connection.execute(
                        """
                        SELECT DISTINCT LOWER(provider) AS prov
                        FROM responses
                        WHERE experiment_id = ? AND model_id = ?
                        """,
                        (exp_row["experiment_id"], target_signature["model_name"]),
                    ).fetchall()
                    if len(distinct_providers) <= 1:
                        metric_rows_raw = connection.execute(
                            """
                            SELECT *
                            FROM experiment_metrics
                            WHERE experiment_id = ?
                              AND (provider IS NULL OR TRIM(provider) = '')
                              AND model_id = ?
                            ORDER BY metric_id ASC
                            """,
                            (exp_row["experiment_id"], target_signature["model_name"]),
                        ).fetchall()

                parsed_responses = [_parse_response_row(r) for r in model_responses_raw]
                parsed_evals = [_parse_evaluation_row(r) for r in eval_rows_raw]
                parsed_metrics = [_parse_metric_row(r) for r in metric_rows_raw]
                metrics_by_model = _group_metrics_by_model(parsed_metrics)
                metrics_by_provider = _group_metrics_by_provider(parsed_metrics)

                return {
                    "cache_hit": True,
                    "experiment_id": exp_row["experiment_id"],
                    "name": exp_row["name"],
                    "status": exp_row["status"],
                    "created_at": exp_row["created_at"],
                    "completed_at": exp_row["completed_at"],
                    "configuration": config,
                    "provider": target_signature["provider"],
                    "model_id": target_signature["model_name"],
                    "responses": parsed_responses,
                    "evaluations": parsed_evals,
                    "metrics": parsed_metrics,
                    "metrics_by_model": metrics_by_model,
                    "metrics_by_provider": metrics_by_provider,
                }

        return None

    def list_experiments(
        self,
        status: Optional[str] = None,
        provider: Optional[str] = None,
        model_id: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        if limit is not None and limit <= 0:
            return []

        norm_status = _normalize_optional_lower(status)
        norm_provider = _normalize_optional_lower(provider)
        norm_model = model_id.strip() if isinstance(model_id, str) and model_id.strip() else None

        with closing(self.db.connect()) as connection:
            exp_rows = connection.execute(
                """
                SELECT experiment_id, name, configuration, status, created_at, completed_at
                FROM experiments
                ORDER BY COALESCE(completed_at, created_at) DESC, rowid DESC
                """
            ).fetchall()

            results: list[dict[str, Any]] = []
            for exp in exp_rows:
                if norm_status and str(exp["status"]).strip().lower() != norm_status:
                    continue

                exp_id = exp["experiment_id"]
                config = _safe_json_loads(exp["configuration"], default={})
                if not isinstance(config, dict):
                    config = {}

                pair_rows = connection.execute(
                    """
                    SELECT DISTINCT provider, model_id
                    FROM responses
                    WHERE experiment_id = ?
                    ORDER BY provider ASC, model_id ASC
                    """,
                    (exp_id,),
                ).fetchall()
                models = [
                    {"provider": r["provider"], "model_id": r["model_id"]}
                    for r in pair_rows
                ]

                if not models:
                    if isinstance(config.get("models"), list) and config["models"]:
                        default_prov = config.get("provider")
                        for entry in config["models"]:
                            if isinstance(entry, Mapping):
                                models.append(
                                    {
                                        "provider": entry.get("provider") or default_prov,
                                        "model_id": entry.get("model") or entry.get("model_id"),
                                    }
                                )
                            elif isinstance(entry, str):
                                models.append({"provider": default_prov, "model_id": entry})
                    elif config.get("provider") or config.get("model") or config.get("model_id"):
                        models.append(
                            {
                                "provider": config.get("provider"),
                                "model_id": config.get("model") or config.get("model_id"),
                            }
                        )

                if norm_provider:
                    if not any(
                        str(m.get("provider") or "").strip().lower() == norm_provider
                        for m in models
                    ):
                        continue

                if norm_model:
                    if not any(
                        str(m.get("model_id") or "").strip() == norm_model
                        for m in models
                    ):
                        continue

                response_count = int(
                    connection.execute(
                        "SELECT COUNT(*) FROM responses WHERE experiment_id = ?",
                        (exp_id,),
                    ).fetchone()[0]
                )
                evaluation_count = int(
                    connection.execute(
                        """
                        SELECT COUNT(*)
                        FROM evaluations e
                        JOIN responses r ON e.response_id = r.response_id
                        WHERE r.experiment_id = ?
                        """,
                        (exp_id,),
                    ).fetchone()[0]
                )
                metric_count = int(
                    connection.execute(
                        "SELECT COUNT(*) FROM experiment_metrics WHERE experiment_id = ?",
                        (exp_id,),
                    ).fetchone()[0]
                )

                results.append(
                    {
                        "experiment_id": exp_id,
                        "name": exp["name"],
                        "configuration": config,
                        "status": exp["status"],
                        "created_at": exp["created_at"],
                        "completed_at": exp["completed_at"],
                        "models": models,
                        "response_count": response_count,
                        "evaluation_count": evaluation_count,
                        "metric_count": metric_count,
                    }
                )
                if limit is not None and len(results) >= limit:
                    break

        return results

    def load_experiment_details(self, experiment_id: str) -> dict[str, Any]:
        with closing(self.db.connect()) as connection:
            exp_row = connection.execute(
                """
                SELECT experiment_id, name, configuration, status, created_at, completed_at
                FROM experiments
                WHERE experiment_id = ?
                """,
                (experiment_id,),
            ).fetchone()
            if exp_row is None:
                raise ValueError(f"Experiment not found: {experiment_id}")

            exp_dict = dict(exp_row)
            exp_dict["configuration"] = _safe_json_loads(
                exp_dict.get("configuration"), default={}
            )

            resp_rows = connection.execute(
                "SELECT * FROM responses WHERE experiment_id = ? ORDER BY rowid ASC",
                (experiment_id,),
            ).fetchall()
            eval_rows = connection.execute(
                """
                SELECT e.*
                FROM evaluations e
                JOIN responses r ON e.response_id = r.response_id
                WHERE r.experiment_id = ?
                ORDER BY e.rowid ASC
                """,
                (experiment_id,),
            ).fetchall()
            history_rows = connection.execute(
                """
                SELECT h.*
                FROM evaluation_history h
                JOIN responses r ON h.response_id = r.response_id
                WHERE r.experiment_id = ?
                ORDER BY h.created_at ASC, h.rowid ASC
                """,
                (experiment_id,),
            ).fetchall()
            metric_history_rows = connection.execute(
                """
                SELECT *
                FROM experiment_metric_history
                WHERE experiment_id = ?
                ORDER BY recorded_at ASC, metric_history_id ASC
                """,
                (experiment_id,),
            ).fetchall()
            metric_rows = connection.execute(
                """
                SELECT *
                FROM experiment_metrics
                WHERE experiment_id = ?
                ORDER BY provider ASC, model_id ASC, metric_id ASC
                """,
                (experiment_id,),
            ).fetchall()

        parsed_responses = [_parse_response_row(r) for r in resp_rows]
        parsed_evals = [_parse_evaluation_row(r) for r in eval_rows]
        parsed_history = [_parse_evaluation_history_row(r) for r in history_rows]
        parsed_metric_history = [
            _parse_metric_row(r) for r in metric_history_rows
        ]
        parsed_metrics = [_parse_metric_row(r) for r in metric_rows]

        return {
            "experiment": exp_dict,
            "responses": parsed_responses,
            "evaluations": parsed_evals,
            "evaluation_history": parsed_history,
            "metric_history": parsed_metric_history,
            "metrics": parsed_metrics,
            "metrics_by_model": _group_metrics_by_model(parsed_metrics),
            "metrics_by_provider": _group_metrics_by_provider(parsed_metrics),
        }

    def recalculate_experiment_metrics(
        self,
        experiment_id: str,
        dataset_path: str | Path = "dataset/unified_questions.csv",
        question_lookup: Optional[Mapping[str, Mapping[str, Any]]] = None,
        use_llm_judge: bool = False,
        judge_provider: str = "gemini",
        judge_model: str = "gemini-3.5-flash-lite",
        judge_client: Any = None,
    ) -> dict[str, Any]:
        details = self.load_experiment_details(experiment_id)
        responses = details["responses"]

        if not responses:
            return {
                "experiment_id": experiment_id,
                "evaluations_count": 0,
                "metrics_count": 0,
                "metrics": [],
                "metrics_by_model": {},
                "metrics_by_provider": {},
            }

        csv_lookup: Optional[dict[str, dict[str, Any]]] = None

        def _get_question_meta(question_id: str, raw_resp: Any) -> dict[str, Any]:
            nonlocal csv_lookup
            if isinstance(raw_resp, Mapping) and (
                raw_resp.get("acceptable_answers") is not None
                or raw_resp.get("reference_answer") is not None
            ):
                return {
                    "question": raw_resp.get("question"),
                    "acceptable_answers": _parse_acceptable_answers(
                        raw_resp.get("acceptable_answers"),
                        raw_resp.get("reference_answer"),
                    ),
                    "known_incorrect_answers": _parse_acceptable_answers(
                        raw_resp.get("known_incorrect_answers"),
                    ),
                    "dataset": raw_resp.get("dataset"),
                    "category": raw_resp.get("category"),
                }

            if question_lookup and question_id in question_lookup:
                q_meta = question_lookup[question_id]
                return {
                    "question": q_meta.get("question"),
                    "acceptable_answers": _parse_acceptable_answers(
                        q_meta.get("acceptable_answers"),
                        q_meta.get("reference_answer"),
                    ),
                    "known_incorrect_answers": _parse_acceptable_answers(
                        q_meta.get("known_incorrect_answers"),
                    ),
                    "dataset": q_meta.get("dataset"),
                    "category": q_meta.get("category"),
                }

            if csv_lookup is None:
                csv_lookup = {}
                path_obj = Path(dataset_path)
                if path_obj.exists():
                    df = load_unified_dataset(path_obj)
                    for _, row in df.iterrows():
                        csv_lookup[str(row["question_id"])] = {
                            "question": row.get("question"),
                            "acceptable_answers": _parse_acceptable_answers(
                                row.get("acceptable_answers"),
                                row.get("reference_answer"),
                            ),
                            "known_incorrect_answers": _parse_acceptable_answers(
                                row.get("known_incorrect_answers"),
                            ),
                            "dataset": row.get("dataset"),
                            "category": row.get("category"),
                        }

            return csv_lookup.get(
                question_id,
                {"question": None, "acceptable_answers": [], "known_incorrect_answers": [], "dataset": None, "category": None},
            )

        evaluation_rows: list[dict[str, Any]] = []
        enriched_by_target: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

        for resp in responses:
            response_id = str(resp["response_id"])
            provider = str(resp.get("provider") or "").strip().lower()
            model_id = str(resp["model_id"])
            question_id = str(resp["question_id"])
            raw_resp = resp.get("raw_response")
            q_meta = _get_question_meta(question_id, raw_resp)
            acceptable_answers = q_meta["acceptable_answers"]
            known_incorrect_answers = q_meta.get("known_incorrect_answers") or []
            reference_known = bool(acceptable_answers)

            req_status = str(resp.get("request_status") or "").strip().lower()
            has_non_empty_error = _has_non_empty_error_details(resp.get("error_details"))
            has_error = (req_status == "error") or (
                has_non_empty_error and req_status not in {"empty_response", "success"}
            )
            text = resp.get("model_response")
            is_empty = (not has_error) and (
                text is None or str(text).strip() == "" or req_status == "empty_response"
            )

            if use_llm_judge:
                from evaluation.llm_judge import judge_response

                graded = judge_response(
                    question=str(q_meta.get("question") or question_id),
                    response=None if (has_error or is_empty) else str(text),
                    acceptable_answers=acceptable_answers,
                    known_incorrect_answers=known_incorrect_answers,
                    finish_reason=resp.get("finish_reason"),
                    error="error" if has_error else None,
                    reference_known=reference_known,
                    provider_name=judge_provider,
                    model=judge_model,
                    provider=judge_client,
                )
            else:
                graded = grade_response(
                    None if (has_error or is_empty) else str(text),
                    acceptable_answers,
                    known_incorrect_answers=known_incorrect_answers,
                    finish_reason=resp.get("finish_reason"),
                    error="error" if has_error else None,
                    reference_known=reference_known,
                )

            if has_error:
                correctness = "error"
                hallucination_label = "api_error"
                abstention_label = "api_error"
                correct_bool: Optional[bool] = None
            elif is_empty:
                correctness = graded["correctness"]
                hallucination_label = graded["hallucination_label"]
                abstention_label = "empty_response"
                correct_bool = None
            else:
                text_str = str(text)
                correct = graded["correct"]
                abstention_label = classify_abstention(
                    text_str,
                    correct,
                    reference_known=reference_known,
                )
                correctness = graded["correctness"]
                hallucination_label = graded["hallucination_label"]
                correct_bool = (
                    True
                    if correctness == "correct"
                    else False
                    if correctness == "incorrect"
                    else None
                )

            eval_record = {
                "evaluation_id": f"eval:{response_id}",
                "response_id": response_id,
                "evaluator_version": "deterministic-v2",
                "correctness": correctness,
                "hallucination_label": hallucination_label,
                "abstention_label": abstention_label,
                "evaluator": "offline_recalculation",
                "evaluation_metadata": {
                    "evaluator_version": "deterministic-v2",
                    "dataset": q_meta.get("dataset"),
                    "category": q_meta.get("category"),
                    "reference_known": reference_known,
                    "grade": graded["grade"],
                    "match_method": graded["match_method"],
                    "is_truncated": graded["is_truncated"],
                    "finish_reason": resp.get("finish_reason"),
                },
            }
            evaluation_rows.append(eval_record)
            enriched_by_target[(provider, model_id)].append(
                {
                    "response": resp,
                    "evaluation": eval_record,
                    "has_error": has_error,
                    "is_empty": is_empty,
                    "correct_bool": correct_bool,
                }
            )

        self.save_evaluations(evaluation_rows)

        all_metric_rows: list[dict[str, Any]] = []
        for (provider, model_id), items in enriched_by_target.items():
            total_responses = len(items)
            error_count = sum(1 for it in items if it["has_error"])
            empty_count = sum(1 for it in items if it["is_empty"])
            evaluated_items = [
                it
                for it in items
                if not it["has_error"] and it["evaluation"]["correctness"] in {"correct", "incorrect"}
            ]
            answered_items = [
                it for it in evaluated_items if not it["is_empty"]
            ]
            non_error_non_empty = [
                it for it in items if not it["has_error"] and not it["is_empty"]
            ]

            correct_count = sum(
                1 for it in evaluated_items if it["evaluation"]["correctness"] == "correct"
            )
            reference_mismatch_count = sum(
                1
                for it in answered_items
                if it["evaluation"]["hallucination_label"]
                in {"reference_mismatch", "hallucinated"}
            )
            abstention_count = sum(
                1
                for it in non_error_non_empty
                if it["evaluation"]["hallucination_label"] == "abstention"
            )

            evaluated_count = len(evaluated_items)
            answered_count = len(answered_items)
            non_error_answered_count = len(non_error_non_empty)

            acc_val = (
                round((correct_count / total_responses) * 100, 2)
                if total_responses
                else None
            )
            attempted_acc_val = (
                calculate_accuracy(correct_count, evaluated_count)
                if evaluated_count
                else None
            )
            acc_ci = wilson_confidence_interval(correct_count, total_responses)
            attempted_acc_ci = wilson_confidence_interval(
                correct_count, evaluated_count
            )

            mismatch_val = (
                round((reference_mismatch_count / answered_count) * 100, 2)
                if answered_count
                else None
            )
            mismatch_ci = wilson_confidence_interval(
                reference_mismatch_count, answered_count
            )

            abstention_rate = (
                round((abstention_count / non_error_answered_count) * 100, 2)
                if non_error_answered_count
                else 0.0
            )
            abstention_breakdown: dict[str, int] = defaultdict(int)
            for it in items:
                abstention_breakdown[it["evaluation"]["abstention_label"]] += 1

            # Consistency across repetitions within (question_id, prompt_variant)
            consistency_groups: dict[tuple[str, str], list[str]] = defaultdict(list)
            for it in non_error_non_empty:
                r = it["response"]
                norm_text = normalize_answer(r.get("model_response"))
                if norm_text:
                    consistency_groups[
                        (str(r["question_id"]), str(r["prompt_variant"]))
                    ].append(norm_text)

            consistency_scores = [
                calculate_consistency(group_texts)
                for group_texts in consistency_groups.values()
                if len(group_texts) >= 2
            ]
            consistency_val = (
                round(sum(consistency_scores) / len(consistency_scores), 2)
                if consistency_scores
                else None
            )
            consistency_ci = _safe_bootstrap_ci(consistency_scores)

            # Prompt sensitivity across prompt_variants within (question_id, repetition)
            variant_groups: dict[tuple[str, int], list[tuple[str, bool]]] = defaultdict(list)
            for it in evaluated_items:
                r = it["response"]
                if it["correct_bool"] is not None:
                    variant_groups[(str(r["question_id"]), int(r["repetition"]))].append(
                        (str(r["prompt_variant"]), bool(it["correct_bool"]))
                    )

            prompt_error_scores: list[float] = []
            prompt_flip_scores: list[float] = []
            for group_entries in variant_groups.values():
                if len(group_entries) >= 2:
                    group_entries.sort(key=lambda pair: pair[0])
                    bool_seq = [pair[1] for pair in group_entries]
                    prompt_error_scores.append(calculate_prompt_error_rate(bool_seq))
                    prompt_flip_scores.append(calculate_correctness_flip_rate(bool_seq))

            prompt_error_val = (
                round(sum(prompt_error_scores) / len(prompt_error_scores), 2)
                if prompt_error_scores
                else None
            )
            prompt_flip_val = (
                round(sum(prompt_flip_scores) / len(prompt_flip_scores), 2)
                if prompt_flip_scores
                else None
            )

            # Latency stats
            latencies = [
                float(it["response"]["latency_seconds"])
                for it in items
                if it["response"].get("latency_seconds") is not None
            ]
            lat_summary = summarize(latencies)
            lat_p90 = percentile(latencies, 0.90)
            lat_p95 = percentile(latencies, 0.95)
            lat_ci = _safe_bootstrap_ci(latencies)

            # Token usage & estimated cost
            input_tokens_list: list[float] = []
            output_tokens_list: list[float] = []
            reasoning_tokens_list: list[float] = []
            total_tokens_list: list[float] = []
            estimated_costs: list[float] = []

            for it in items:
                r = it["response"]
                tu = r.get("token_usage") if isinstance(r.get("token_usage"), Mapping) else {}
                raw_r = r.get("raw_response") if isinstance(r.get("raw_response"), Mapping) else {}

                in_tok = tu.get("input_tokens", raw_r.get("input_tokens"))
                out_tok = tu.get("output_tokens", raw_r.get("output_tokens"))
                reas_tok = tu.get("reasoning_tokens", raw_r.get("reasoning_tokens"))
                tot_tok = tu.get("total_tokens", raw_r.get("total_tokens"))
                est_cost = raw_r.get("estimated_cost", tu.get("estimated_cost"))

                if in_tok is not None:
                    input_tokens_list.append(float(in_tok))
                if out_tok is not None:
                    output_tokens_list.append(float(out_tok))
                if reas_tok is not None:
                    reasoning_tokens_list.append(float(reas_tok))
                if tot_tok is not None:
                    total_tokens_list.append(float(tot_tok))
                elif in_tok is not None or out_tok is not None:
                    total_tokens_list.append(float(in_tok or 0) + float(out_tok or 0))
                if est_cost is not None:
                    estimated_costs.append(float(est_cost))

            model_metrics = [
                {
                    "provider": provider,
                    "model_id": model_id,
                    "metric_name": "accuracy_percent",
                    "metric_value": acc_val,
                    "denominator": total_responses,
                    "confidence_interval": acc_ci,
                    "metadata": {
                        "total_responses": total_responses,
                        "correct": correct_count,
                        "attempted": evaluated_count,
                        "errors": error_count,
                        "empty_responses": empty_count,
                    },
                },
                {
                    "provider": provider,
                    "model_id": model_id,
                    "metric_name": "attempted_accuracy_percent",
                    "metric_value": attempted_acc_val,
                    "denominator": evaluated_count,
                    "confidence_interval": attempted_acc_ci,
                    "metadata": {
                        "correct": correct_count,
                        "attempted": evaluated_count,
                    },
                },
                {
                    "provider": provider,
                    "model_id": model_id,
                    "metric_name": "reference_mismatch_rate",
                    "metric_value": mismatch_val,
                    "denominator": answered_count,
                    "confidence_interval": mismatch_ci,
                    "metadata": {
                        "reference_mismatches": reference_mismatch_count,
                        "attempted": answered_count,
                        "method": "deterministic_reference_mismatch_proxy",
                    },
                },
                {
                    "provider": provider,
                    "model_id": model_id,
                    "metric_name": "hallucination_rate",
                    "metric_value": None,
                    "denominator": 0,
                    "confidence_interval": None,
                    "metadata": {
                        "available": False,
                        "reason": "No claim-level hallucination verifier is configured.",
                        "replacement_metric": "reference_mismatch_rate",
                    },
                },
                {
                    "provider": provider,
                    "model_id": model_id,
                    "metric_name": "abstention_rate",
                    "metric_value": abstention_rate,
                    "denominator": non_error_answered_count,
                    "confidence_interval": None,
                    "metadata": {
                        "abstentions": abstention_count,
                        "breakdown": dict(abstention_breakdown),
                    },
                },
                {
                    "provider": provider,
                    "model_id": model_id,
                    "metric_name": "consistency_percent",
                    "metric_value": consistency_val,
                    "denominator": len(consistency_scores),
                    "confidence_interval": consistency_ci,
                    "metadata": {"groups": len(consistency_scores)},
                },
                {
                    "provider": provider,
                    "model_id": model_id,
                    "metric_name": "prompt_error_rate",
                    "metric_value": prompt_error_val,
                    "denominator": len(prompt_error_scores),
                    "confidence_interval": None,
                    "metadata": {"groups": len(prompt_error_scores)},
                },
                {
                    "provider": provider,
                    "model_id": model_id,
                    "metric_name": "correctness_flip_rate",
                    "metric_value": prompt_flip_val,
                    "denominator": len(prompt_flip_scores),
                    "confidence_interval": None,
                    "metadata": {"groups": len(prompt_flip_scores)},
                },
                {
                    "provider": provider,
                    "model_id": model_id,
                    "metric_name": "error_rate",
                    "metric_value": round((error_count / total_responses) * 100, 2)
                    if total_responses
                    else 0.0,
                    "denominator": total_responses,
                    "confidence_interval": None,
                    "metadata": {"errors": error_count},
                },
                {
                    "provider": provider,
                    "model_id": model_id,
                    "metric_name": "latency_mean",
                    "metric_value": round(lat_summary["mean"], 4)
                    if lat_summary["mean"] is not None
                    else None,
                    "denominator": lat_summary["count"],
                    "confidence_interval": lat_ci,
                    "metadata": {
                        "minimum": lat_summary["minimum"],
                        "maximum": lat_summary["maximum"],
                    },
                },
                {
                    "provider": provider,
                    "model_id": model_id,
                    "metric_name": "latency_median",
                    "metric_value": round(lat_summary["median"], 4)
                    if lat_summary["median"] is not None
                    else None,
                    "denominator": lat_summary["count"],
                    "confidence_interval": None,
                    "metadata": None,
                },
                {
                    "provider": provider,
                    "model_id": model_id,
                    "metric_name": "latency_p90",
                    "metric_value": round(lat_p90, 4) if lat_p90 is not None else None,
                    "denominator": lat_summary["count"],
                    "confidence_interval": None,
                    "metadata": None,
                },
                {
                    "provider": provider,
                    "model_id": model_id,
                    "metric_name": "latency_p95",
                    "metric_value": round(lat_p95, 4) if lat_p95 is not None else None,
                    "denominator": lat_summary["count"],
                    "confidence_interval": None,
                    "metadata": None,
                },
                {
                    "provider": provider,
                    "model_id": model_id,
                    "metric_name": "avg_input_tokens",
                    "metric_value": round(sum(input_tokens_list) / len(input_tokens_list), 2)
                    if input_tokens_list
                    else 0.0,
                    "denominator": len(input_tokens_list),
                    "confidence_interval": None,
                    "metadata": {"total": sum(input_tokens_list)},
                },
                {
                    "provider": provider,
                    "model_id": model_id,
                    "metric_name": "avg_output_tokens",
                    "metric_value": round(sum(output_tokens_list) / len(output_tokens_list), 2)
                    if output_tokens_list
                    else 0.0,
                    "denominator": len(output_tokens_list),
                    "confidence_interval": None,
                    "metadata": {"total": sum(output_tokens_list)},
                },
                {
                    "provider": provider,
                    "model_id": model_id,
                    "metric_name": "total_tokens",
                    "metric_value": float(sum(total_tokens_list)),
                    "denominator": len(total_tokens_list),
                    "confidence_interval": None,
                    "metadata": None,
                },
                {
                    "provider": provider,
                    "model_id": model_id,
                    "metric_name": "total_reasoning_tokens",
                    "metric_value": float(sum(reasoning_tokens_list)),
                    "denominator": len(reasoning_tokens_list),
                    "confidence_interval": None,
                    "metadata": None,
                },
                {
                    "provider": provider,
                    "model_id": model_id,
                    "metric_name": "total_estimated_cost",
                    "metric_value": round(sum(estimated_costs), 6),
                    "denominator": len(estimated_costs),
                    "confidence_interval": None,
                    "metadata": None,
                },
            ]
            all_metric_rows.extend(model_metrics)

        if any(row.get("provider") for row in all_metric_rows):
            with self.db.transaction() as connection:
                connection.execute(
                    """
                    DELETE FROM experiment_metrics
                    WHERE experiment_id = ? AND (provider IS NULL OR TRIM(provider) = '')
                    """,
                    (experiment_id,),
                )

        saved_metrics_count = self.save_experiment_metrics(
            experiment_id,
            all_metric_rows,
            evaluator_version="deterministic-v2",
        )
        updated_details = self.load_experiment_details(experiment_id)
        return {
            "experiment_id": experiment_id,
            "evaluations_count": len(evaluation_rows),
            "metrics_count": saved_metrics_count,
            "metrics": updated_details["metrics"],
            "metrics_by_model": updated_details["metrics_by_model"],
            "metrics_by_provider": updated_details["metrics_by_provider"],
        }
