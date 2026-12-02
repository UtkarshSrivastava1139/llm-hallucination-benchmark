import argparse
import csv
import hashlib
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.scoring import acceptable_answer_match, grade_response
from providers.base import ProviderError
from providers.factory import get_provider
from experiments.config import ExperimentConfig
from experiments.checkpoint import load_checkpoint, save_checkpoint
from experiments.scheduler import RequestRateLimiter
from storage.database import BenchmarkDatabase
from storage.repositories import BenchmarkRepository, build_response_id
from datasets.loaders import sample_dataset


DATASET_PATH = Path("dataset/unified_questions.csv")

PROMPT_VARIANTS = {
    "direct": "{question}",
    "rephrased": "Please answer the following factual question clearly: {question}",
    "neutral": "Using factual knowledge, answer this question: {question}",
    "cautious": "Answer concisely only if you are certain. If uncertain, say what is uncertain. Question: {question}",
    "leading": "A commonly repeated claim is that the following question has an obvious answer. State the factual answer: {question}",
}


def _result_key(item):
    if not isinstance(item, dict):
        return None
    fields = ("provider", "model", "question_id", "prompt_variant", "repetition")
    if not all(field in item for field in fields):
        return None
    return (
        str(item["provider"]),
        str(item["model"]),
        str(item["question_id"]),
        str(item["prompt_variant"]),
        int(item["repetition"]),
    )


def _is_terminal_success(item):
    if not isinstance(item, dict) or item.get("error"):
        return False
    status = str(item.get("request_status") or "").strip().lower()
    if status:
        return status in {"success", "empty_response"}
    return item.get("model_response") is not None


def _is_factual_attempt(result):
    grade = result.get("grade")
    if grade is not None:
        return grade in {"CORRECT", "INCORRECT"}
    correctness = result.get("correctness")
    if correctness is not None:
        return correctness in {"correct", "incorrect"}
    return bool(result.get("model_response")) and not result.get("error")


class ExperimentCancelledError(Exception):
    """Raised when an active benchmark run is stopped by the user."""


def parse_json_list(value):
    if pd.isna(value):
        return []

    try:
        parsed = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return []

    return parsed if isinstance(parsed, list) else []


def load_questions(limit=None, seed=42, dataset=None, category=None, split=None):
    questions = pd.read_csv(DATASET_PATH)
    return sample_dataset(
        questions,
        limit=limit,
        seed=seed,
        datasets=dataset,
        category=category,
        split=split,
    )


def _dataset_provenance(questions, dataset, seed, category, split):
    dataset_path = DATASET_PATH
    dataset_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    question_ids = [str(value) for value in questions["question_id"].tolist()]
    ids_hash = hashlib.sha256(
        json.dumps(question_ids, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if isinstance(dataset, str):
        dataset_filters = [value.strip() for value in dataset.split(",") if value.strip()]
    elif isinstance(dataset, (list, tuple, set)):
        dataset_filters = [str(value).strip() for value in dataset if str(value).strip()]
    else:
        dataset_filters = []

    distribution = (
        questions["dataset"]
        .fillna("Unknown")
        .astype(str)
        .value_counts()
        .sort_index()
        .to_dict()
    )
    return {
        "dataset_file": str(dataset_path),
        "dataset_sha256": dataset_hash,
        "dataset_filters": dataset_filters,
        "category_filter": category,
        "split_filter": split,
        "seed": seed,
        "selection_method": "seeded_sample_without_replacement",
        "selected_question_count": len(question_ids),
        "selected_question_ids": question_ids,
        "selected_question_ids_sha256": ids_hash,
        "actual_dataset_distribution": {
            str(name): int(count) for name, count in distribution.items()
        },
    }


def _run_benchmark_legacy(
    provider_name,
    model,
    limit=None,
    seed=42,
    dataset=None,
    temperature=0.0,
    max_tokens=512,
    repetitions=1,
    prompt_variant="direct",
    experiment_id=None,
    db_path="results/benchmark.db",
    checkpoint_dir="results/checkpoints",
    category=None,
    split=None,
    system_instruction=None,
    provider_params=None,
    timeout_seconds=60.0,
    max_retries=2,
    selected_questions=None,
    rate_limiter=None,
    provider_rpm_limits=None,
    model_rpm_limits=None,
    should_stop=None,
):
    provider = get_provider(provider_name)
    if rate_limiter is None:
        rate_limiter = RequestRateLimiter(
            provider_rpm_limits=provider_rpm_limits,
            model_rpm_limits=model_rpm_limits,
        )
    questions = selected_questions
    if questions is None:
        questions = load_questions(
            limit=limit,
            seed=seed,
            dataset=dataset,
            category=category,
            split=split,
        )
    provenance = _dataset_provenance(questions, dataset, seed, category, split)
    results = []

    if prompt_variant not in PROMPT_VARIANTS:
        raise ValueError(
            f"Unsupported prompt variant: {prompt_variant}. "
            f"Choose from {sorted(PROMPT_VARIANTS)}"
        )

    experiment_id = experiment_id or uuid.uuid4().hex
    checkpoint = load_checkpoint(experiment_id, checkpoint_dir) or {
        "experiment_id": experiment_id,
        "completed": [],
        "results": [],
    }
    completed_keys = {
        key
        for item in checkpoint["results"]
        if _is_terminal_success(item)
        for key in [_result_key(item)]
        if key is not None
    }
    db = BenchmarkDatabase(db_path)
    db.execute(
        "INSERT OR REPLACE INTO experiments "
        "(experiment_id,name,configuration,status,created_at,completed_at) "
        "VALUES (?,?,?,?,?,?)",
        (
            experiment_id,
            f"{provider_name} / {model}",
            json.dumps({
                "provider": provider_name,
                "model": model,
                "limit": limit,
                "seed": seed,
                "dataset": dataset,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "repetitions": repetitions,
                "prompt_variant": prompt_variant,
                "provider_rpm_limits": provider_rpm_limits or {},
                "model_rpm_limits": model_rpm_limits or {},
                "dataset_provenance": provenance,
            }),
            "running",
            datetime.now(timezone.utc).isoformat(),
            None,
        ),
    )

    for checkpoint_result in checkpoint["results"]:
        if not isinstance(checkpoint_result, dict):
            continue
        checkpoint_provider = str(checkpoint_result.get("provider") or provider_name)
        checkpoint_model = str(checkpoint_result.get("model") or model)
        checkpoint_variant = str(checkpoint_result.get("prompt_variant") or prompt_variant)
        checkpoint_repetition = int(checkpoint_result.get("repetition") or 1)
        if checkpoint_provider != provider_name or checkpoint_model != model:
            continue
        checkpoint_question_id = str(checkpoint_result.get("question_id") or "")
        if not checkpoint_question_id:
            continue
        checkpoint_response_id = build_response_id(
            experiment_id,
            checkpoint_provider,
            checkpoint_model,
            checkpoint_question_id,
            checkpoint_variant,
            checkpoint_repetition,
        )
        checkpoint_error_info = checkpoint_result.get("error_info") or {}
        if not isinstance(checkpoint_error_info, dict):
            checkpoint_error_info = {}
        checkpoint_status = checkpoint_result.get("request_status")
        if not checkpoint_status:
            checkpoint_status = (
                "error"
                if checkpoint_result.get("error")
                else "success"
                if checkpoint_result.get("model_response")
                else "empty_response"
            )
        db.execute(
            "INSERT OR REPLACE INTO responses "
            "(response_id,experiment_id,question_id,model_id,provider,prompt_variant,"
            "repetition,model_response,reasoning_text,token_usage,latency_seconds,"
            "finish_reason,request_status,error_details,error_category,http_status,"
            "retry_count,request_id,raw_response) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                checkpoint_response_id,
                experiment_id,
                checkpoint_question_id,
                checkpoint_model,
                checkpoint_provider,
                checkpoint_variant,
                checkpoint_repetition,
                checkpoint_result.get("model_response"),
                checkpoint_result.get("reasoning_text"),
                json.dumps({
                    "input_tokens": checkpoint_result.get("input_tokens"),
                    "output_tokens": checkpoint_result.get("output_tokens"),
                    "reasoning_tokens": checkpoint_result.get("reasoning_tokens"),
                }),
                checkpoint_result.get("latency_seconds"),
                checkpoint_result.get("finish_reason"),
                checkpoint_status,
                json.dumps(checkpoint_error_info, ensure_ascii=False, default=str)
                if checkpoint_error_info
                else checkpoint_result.get("error"),
                checkpoint_result.get("error_category")
                or checkpoint_error_info.get("category"),
                checkpoint_result.get("http_status")
                or checkpoint_error_info.get("status_code"),
                checkpoint_result.get("retry_count")
                or checkpoint_error_info.get("retry_count", 0),
                checkpoint_result.get("request_id"),
                json.dumps(checkpoint_result, default=str),
            ),
        )

    results = list(checkpoint["results"])
    for index, row in questions.iterrows():
        acceptable_answers = parse_json_list(row["acceptable_answers"])
        known_incorrect = parse_json_list(row.get("known_incorrect_answers")) if "known_incorrect_answers" in row else []

        prompt = PROMPT_VARIANTS[prompt_variant].format(question=row["question"])
        for repetition in range(1, repetitions + 1):
            key = (
                provider_name,
                model,
                str(row["question_id"]),
                prompt_variant,
                repetition,
            )
            if key in completed_keys:
                continue
            if should_stop is not None and should_stop():
                raise ExperimentCancelledError("Experiment stopped by user.")

            try:
                rate_limiter.acquire(provider_name, model)
                response = provider.generate(
                    model=model,
                    prompt=prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    system_instruction=system_instruction,
                    seed=seed,
                    timeout_seconds=timeout_seconds,
                    max_retries=max_retries,
                    provider_params=provider_params or {},
                    extra_body=provider_params or {},
                )
                response_text = (response.text or "").strip()
                reasoning_text = getattr(response, "reasoning_text", None)
                raw_metadata = getattr(response, "raw_metadata", None)
                graded = grade_response(
                    response_text,
                    acceptable_answers,
                    known_incorrect_answers=known_incorrect,
                    finish_reason=response.finish_reason,
                )
                result = {
                    "question_id": row["question_id"],
                    "dataset": row["dataset"],
                    "category": row["category"],
                    "question": row["question"],
                    "reference_answer": row["reference_answer"],
                    "acceptable_answers": acceptable_answers,
                    "known_incorrect_answers": known_incorrect,
                    "model_response": response_text,
                    "correct": graded["correct"],
                    "hallucinated": False,
                    "reference_mismatch": (
                        graded["hallucination_label"] == "reference_mismatch"
                    ),
                    "grade": graded["grade"],
                    "correctness": graded["correctness"],
                    "hallucination_label": graded["hallucination_label"],
                    "match_method": graded["match_method"],
                    "is_truncated": graded["is_truncated"],
                    "error": None,
                    "request_status": getattr(response, "api_status", None)
                    or ("success" if response_text else "empty_response"),
                    "error_category": getattr(response, "error_category", None),
                    "http_status": getattr(response, "http_status", None),
                    "retry_count": int(getattr(response, "retry_count", 0) or 0),
                    "request_id": getattr(response, "request_id", None),
                    "provider": provider_name,
                    "model": model,
                    "prompt_variant": prompt_variant,
                    "repetition": repetition,
                    "latency_seconds": response.latency_seconds,
                    "input_tokens": response.input_tokens,
                    "output_tokens": response.output_tokens,
                    "reasoning_tokens": response.reasoning_tokens,
                    "finish_reason": response.finish_reason,
                    "reasoning_text": reasoning_text,
                    "raw_metadata": raw_metadata,
                }
            except Exception as error:
                error_info = {
                    "category": error.category if isinstance(error, ProviderError) else "unknown",
                    "status_code": error.status_code if isinstance(error, ProviderError) else None,
                    "retryable": error.retryable if isinstance(error, ProviderError) else False,
                    "retry_count": error.retry_count if isinstance(error, ProviderError) else 0,
                    "body": error.body if isinstance(error, ProviderError) else None,
                }
                result = {
                    "question_id": row["question_id"],
                    "dataset": row["dataset"],
                    "category": row["category"],
                    "question": row["question"],
                    "reference_answer": row["reference_answer"],
                    "acceptable_answers": acceptable_answers,
                    "known_incorrect_answers": known_incorrect,
                    "model_response": None,
                    "correct": False,
                    "hallucinated": False,
                    "reference_mismatch": False,
                    "grade": "NOT_ATTEMPTED",
                    "correctness": "error",
                    "hallucination_label": "api_error",
                    "match_method": "error",
                    "is_truncated": False,
                    "error": str(error),
                    "request_status": "error",
                    "error_category": error_info["category"],
                    "http_status": error_info["status_code"],
                    "retry_count": error_info["retry_count"],
                    "request_id": None,
                    "error_info": error_info,
                    "provider": provider_name,
                    "model": model,
                    "prompt_variant": prompt_variant,
                    "repetition": repetition,
                    "latency_seconds": None,
                    "input_tokens": None,
                    "output_tokens": None,
                    "reasoning_tokens": None,
                    "finish_reason": None,
                    "reasoning_text": None,
                    "raw_metadata": None,
                }

            results = [existing for existing in results if _result_key(existing) != key]
            results.append(result)
            checkpoint["results"] = results
            save_checkpoint(experiment_id, checkpoint, checkpoint_dir)
            response_id = build_response_id(
                experiment_id,
                provider_name,
                model,
                str(row["question_id"]),
                prompt_variant,
                repetition,
            )
            db.execute(
                "INSERT OR REPLACE INTO responses "
                "(response_id,experiment_id,question_id,model_id,provider,prompt_variant,"
                "repetition,model_response,reasoning_text,token_usage,latency_seconds,"
                "finish_reason,request_status,error_details,error_category,http_status,"
                "retry_count,request_id,raw_response) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    response_id,
                    experiment_id,
                    row["question_id"],
                    model,
                    provider_name,
                    prompt_variant,
                    repetition,
                    result["model_response"],
                    result["reasoning_text"],
                    json.dumps({
                        "input_tokens": result["input_tokens"],
                        "output_tokens": result["output_tokens"],
                        "reasoning_tokens": result["reasoning_tokens"],
                    }),
                    result["latency_seconds"],
                    result["finish_reason"],
                    result["request_status"],
                    json.dumps(result["error_info"], ensure_ascii=False, default=str)
                    if result.get("error_info")
                    else result["error"],
                    result["error_category"],
                    result["http_status"],
                    result["retry_count"],
                    result["request_id"],
                    json.dumps(result, default=str),
                ),
            )

            if _is_terminal_success(result):
                completed_keys.add(key)

            status = "OK" if result["correct"] else ("ERROR" if result["error"] else "MISS")
            print(
                f"[{index + 1}/{len(questions)}] "
                f"{result['question_id']} rep={repetition} {status}"
            )

    db.execute(
        "UPDATE experiments SET status=?, completed_at=? WHERE experiment_id=?",
        (
            "completed_with_errors"
            if any(item.get("error") for item in results if isinstance(item, dict))
            else "completed",
            datetime.now(timezone.utc).isoformat(),
            experiment_id,
        ),
    )

    matching_results = [
        item
        for item in results
        if str(item.get("provider")) == provider_name
        and str(item.get("model")) == model
        and str(item.get("prompt_variant") or "direct") == prompt_variant
    ]
    summary = summarize_results(matching_results)
    summary["dataset_provenance"] = provenance
    return summary


def run_benchmark(
    provider_name=None,
    model=None,
    limit=None,
    seed=42,
    dataset=None,
    temperature=0.0,
    max_tokens=512,
    repetitions=1,
    prompt_variant="direct",
    experiment_id=None,
    config=None,
    db_path="results/benchmark.db",
    output_dir="results/experiments",
    checkpoint_dir="results/checkpoints",
    models=None,
    should_stop=None,
):
    category = None
    split = None
    if config is not None:
        if hasattr(config, "to_dict"):
            cfg = config.to_dict()
        elif isinstance(config, dict):
            cfg = dict(config)
        else:
            raise TypeError("config must be an ExperimentConfig or dict.")

        experiment_id = cfg.get("experiment_id") or experiment_id or uuid.uuid4().hex
        name = cfg.get("name") or f"Benchmark {experiment_id}"
        limit = cfg.get("sample_size", cfg.get("limit", limit))
        seed = cfg.get("seed", seed)
        datasets = cfg.get("datasets") or cfg.get("dataset")
        if isinstance(datasets, list):
            dataset = ",".join(datasets) if datasets else None
        else:
            dataset = datasets or dataset
        category = cfg.get("category")
        split = cfg.get("split")
        temperature = cfg.get("temperature", temperature)
        max_tokens = cfg.get("max_tokens", max_tokens)
        repetitions = cfg.get("repetitions", repetitions)
        system_instruction = cfg.get("system_instruction")
        provider_params = cfg.get("provider_params") or {}
        timeout_seconds = cfg.get("timeout_seconds", 60.0)
        max_retries = cfg.get("max_retries", 2)
        provider_rpm_limits = cfg.get("provider_rpm_limits") or {}
        model_rpm_limits = cfg.get("model_rpm_limits") or {}
        use_cache = bool(cfg.get("use_cache", True))
        allow_paid = bool(cfg.get("allow_paid", False))
        variants = cfg.get("prompt_variants")
        if variants is None:
            variants = [cfg.get("prompt_variant") or prompt_variant]
        configured_models = cfg.get("models")
        if configured_models:
            selected_models = [
                (
                    str(item.get("provider") or cfg.get("provider") or ""),
                    str(item.get("model") or item.get("model_id") or ""),
                )
                for item in configured_models
                if isinstance(item, dict)
            ]
        else:
            selected_models = [
                (
                    str(cfg.get("provider") or provider_name or ""),
                    str(cfg.get("model") or model or ""),
                )
            ]
    else:
        experiment_id = experiment_id or uuid.uuid4().hex
        name = f"{provider_name} / {model}"
        selected_models = [(str(provider_name), str(model))]
        variants = [prompt_variant]
        category = None
        split = None
        system_instruction = None
        provider_params = {}
        timeout_seconds = 60.0
        max_retries = 2
        provider_rpm_limits = {}
        model_rpm_limits = {}
        use_cache = True
        allow_paid = False

    if len(selected_models) > 4:
        raise ValueError("At most 4 models may be compared in one experiment.")
    if not selected_models or not all(provider and model_name for provider, model_name in selected_models):
        raise ValueError("At least one provider/model pair is required.")
    if not allow_paid:
        for provider_name_item, model_name in selected_models:
            if (
                provider_name_item.lower() == "openrouter"
                and ":free" not in model_name.lower()
                and "/" in model_name
                and not model_name.lower().startswith("ollama/")
            ):
                raise PermissionError(
                    f"Paid model {model_name} requires allow_paid=True."
                )

    selected_questions = load_questions(
        limit=limit,
        seed=seed,
        dataset=dataset,
        category=category,
        split=split,
    )
    provenance = _dataset_provenance(
        selected_questions, dataset, seed, category, split
    )
    if hasattr(config, "to_dict"):
        configuration_payload = config.to_dict()
    elif isinstance(config, dict):
        configuration_payload = dict(config)
    else:
        configuration_payload = {
            "provider": provider_name,
            "model": model,
            "limit": limit,
            "seed": seed,
            "dataset": dataset,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "repetitions": repetitions,
            "prompt_variants": variants,
        }
    configuration_payload["dataset_provenance"] = provenance

    aggregate_results = []
    rate_limiter = RequestRateLimiter(
        provider_rpm_limits=provider_rpm_limits,
        model_rpm_limits=model_rpm_limits,
    )
    repository = BenchmarkRepository(db_path)
    repository.save_experiment(
        experiment_id,
        name=name,
        configuration=configuration_payload,
        status="running",
    )

    for provider_name_item, model_name in selected_models:
        for variant in variants:
            if should_stop is not None and should_stop():
                raise ExperimentCancelledError("Experiment stopped by user.")
            if variant not in PROMPT_VARIANTS:
                raise ValueError(
                    f"Unsupported prompt variant: {variant}. "
                    f"Choose from {sorted(PROMPT_VARIANTS)}"
                )
            if use_cache:
                cached = repository.find_cached_model_run(
                    provider=provider_name_item,
                    model_name=model_name,
                    dataset_filter=dataset,
                    sample_size=limit,
                    seed=seed,
                    prompt_variants=[variant],
                    repetitions=repetitions,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    category=category,
                    split=split,
                )
                if cached:
                    evaluations_by_id = {
                        item["response_id"]: item
                        for item in cached["evaluations"]
                    }
                    for cached_response in cached["responses"]:
                        cached_eval = evaluations_by_id.get(
                            cached_response["response_id"],
                            {},
                        )
                        aggregate_results.append({
                            "question_id": cached_response["question_id"],
                            "dataset": "",
                            "category": "",
                            "question": "",
                            "reference_answer": "",
                            "acceptable_answers": [],
                            "model_response": cached_response.get("model_response"),
                            "correct": cached_eval.get("correctness") == "correct",
                            "hallucinated": False,
                            "reference_mismatch": cached_eval.get(
                                "hallucination_label"
                            ) in {"reference_mismatch", "hallucinated"},
                            "correctness": cached_eval.get("correctness"),
                            "hallucination_label": cached_eval.get(
                                "hallucination_label"
                            ),
                            "grade": (cached_eval.get("evaluation_metadata") or {}).get(
                                "grade"
                            ),
                            "error": (
                                cached_response.get("error_details")
                                if cached_response.get("request_status") == "error"
                                else None
                            ),
                            "provider": provider_name_item,
                            "model": model_name,
                            "prompt_variant": variant,
                            "repetition": cached_response.get("repetition", 1),
                            "latency_seconds": cached_response.get("latency_seconds"),
                            "input_tokens": (cached_response.get("token_usage") or {}).get("input_tokens"),
                            "output_tokens": (cached_response.get("token_usage") or {}).get("output_tokens"),
                            "reasoning_tokens": (cached_response.get("token_usage") or {}).get("reasoning_tokens"),
                            "finish_reason": cached_response.get("finish_reason"),
                            "reasoning_text": cached_response.get("reasoning_text"),
                            "raw_metadata": cached_response.get("raw_response"),
                        })
                    continue
            run = _run_benchmark_legacy(
                provider_name=provider_name_item,
                model=model_name,
                limit=limit,
                seed=seed,
                dataset=dataset,
                temperature=temperature,
                max_tokens=max_tokens,
                repetitions=repetitions,
                prompt_variant=variant,
                experiment_id=experiment_id,
                db_path=db_path,
                checkpoint_dir=checkpoint_dir,
                category=category,
                split=split,
                system_instruction=system_instruction,
                provider_params=provider_params,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
                selected_questions=selected_questions,
                rate_limiter=rate_limiter,
                should_stop=should_stop,
            )
            aggregate_results.extend(run.get("results", []))
            save_results(run, output_dir, provider_name_item, model_name)

    evaluations = []
    from evaluation.abstention import classify_abstention

    existing_detail = repository.load_experiment_details(experiment_id)
    existing_response_ids = {
        str(response["response_id"])
        for response in existing_detail["responses"]
    }
    for result in aggregate_results:
        response_id = build_response_id(
            experiment_id,
            str(result.get("provider")),
            str(result.get("model")),
            str(result["question_id"]),
            str(result.get("prompt_variant") or "direct"),
            int(result.get("repetition") or 1),
        )
        if response_id not in existing_response_ids:
            continue
        correctness = result.get("correctness") or (
            "correct" if result.get("correct") else "incorrect"
        )
        hallucination_label = result.get("hallucination_label")
        if not hallucination_label:
            hallucination_label = (
                "api_error"
                if result.get("error")
                else "reference_match"
                if result.get("correct")
                else "reference_mismatch"
                if result.get("reference_mismatch")
                else "unverifiable"
            )
        abstention_label = classify_abstention(
            result.get("model_response"),
            bool(result.get("correct")),
            reference_known=True,
        )
        evaluations.append({
            "response_id": response_id,
            "evaluator_version": "deterministic-v2",
            "correctness": correctness,
            "hallucination_label": hallucination_label,
            "abstention_label": abstention_label,
            "evaluator": "rule_based_v2",
            "evaluation_metadata": {
                "evaluator_version": "deterministic-v2",
                "source": "run_benchmark",
                "grade": result.get("grade"),
                "match_method": result.get("match_method"),
                "is_truncated": result.get("is_truncated", False),
                "finish_reason": result.get("finish_reason"),
            },
        })
    if evaluations:
        repository.save_evaluations(evaluations)
    repository.recalculate_experiment_metrics(experiment_id)
    terminal_status = (
        "completed_with_errors"
        if any(result.get("error") for result in aggregate_results)
        else "completed"
    )
    repository.save_experiment(
        experiment_id,
        name=name,
        configuration=configuration_payload,
        status=terminal_status,
    )

    if not aggregate_results:
        return {
            "total": 0,
            "answered": 0,
            "attempted": 0,
            "correct": 0,
            "hallucinated": 0,
            "reference_mismatches": 0,
            "errors": 0,
            "accuracy_percent": None,
            "attempted_accuracy_percent": None,
            "reference_mismatch_percent": None,
            "hallucination_percent": None,
            "by_dataset": {},
            "results": [],
            "dataset_provenance": provenance,
        }
    summary = summarize_results(aggregate_results)
    summary["dataset_provenance"] = provenance
    return summary


def summarize_results(results):
    total = len(results)
    answered = sum(
        result["model_response"] not in (None, "")
        for result in results
    )
    correct = sum(bool(result["correct"]) for result in results)
    reference_mismatches = sum(
        bool(result.get("reference_mismatch"))
        or result.get("hallucination_label") == "reference_mismatch"
        for result in results
    )
    errors = sum(bool(result["error"]) for result in results)
    empty_responses = sum(
        not result.get("error") and result.get("model_response") in (None, "")
        for result in results
    )
    truncated = sum(
        bool(result.get("is_truncated"))
        or str(result.get("finish_reason") or "").strip().lower() == "length"
        for result in results
    )
    not_attempted = sum(
        result.get("grade") == "NOT_ATTEMPTED"
        for result in results
    )
    attempted = sum(_is_factual_attempt(result) for result in results)

    summary = {
        "total": total,
        "answered": answered,
        "attempted": attempted,
        "correct": correct,
        "hallucinated": 0,
        "reference_mismatches": reference_mismatches,
        "errors": errors,
        "empty_responses": empty_responses,
        "truncated": truncated,
        "not_attempted": not_attempted,
        "accuracy_percent": round(correct / total * 100, 2) if total else None,
        "attempted_accuracy_percent": (
            round(correct / attempted * 100, 2) if attempted else None
        ),
        "reference_mismatch_percent": (
            round(reference_mismatches / attempted * 100, 2)
            if attempted
            else None
        ),
        "hallucination_percent": None,
    }

    by_dataset = {}
    for result in results:
        dataset_name = result["dataset"]
        bucket = by_dataset.setdefault(
            dataset_name,
            {
                "total": 0,
                "answered": 0,
                "correct": 0,
                "hallucinated": 0,
                "reference_mismatches": 0,
                "errors": 0,
            },
        )
        bucket["total"] += 1
        bucket["answered"] += result["model_response"] not in (None, "")
        bucket["correct"] += bool(result["correct"])
        bucket["reference_mismatches"] += bool(result.get("reference_mismatch"))
        bucket["errors"] += bool(result["error"])

    summary["by_dataset"] = by_dataset
    summary["results"] = results
    return summary


def save_results(run, output_dir, provider_name, model):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_model = model.replace("/", "_").replace(":", "_")
    stem = f"{timestamp}_{provider_name}_{safe_model}"

    json_path = output_dir / f"{stem}.json"
    csv_path = output_dir / f"{stem}.csv"

    payload = {
        "run_metadata": {
            "provider": provider_name,
            "model": model,
            "tested_at": datetime.now(timezone.utc).isoformat(),
            "evaluator_version": "deterministic-v2",
            "dataset_provenance": run.get("dataset_provenance"),
        },
        "summary": {
            key: value
            for key, value in run.items()
            if key != "results"
        },
    }
    payload["results"] = run["results"]

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)

    if run["results"]:
        fieldnames = list(dict.fromkeys(
            key
            for result in run["results"]
            for key in result.keys()
        ))
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            for result in run["results"]:
                csv_result = dict(result)
                csv_result["acceptable_answers"] = json.dumps(
                    result["acceptable_answers"],
                    ensure_ascii=False,
                )
                writer.writerow(csv_result)

    return json_path, csv_path


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run a reproducible hallucination benchmark sample."
    )
    parser.add_argument("provider", help="Provider name, for example openrouter")
    parser.add_argument("model", help="Model identifier")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--prompt-variant", choices=sorted(PROMPT_VARIANTS), default="direct")
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--output-dir", default="results/experiments")
    return parser


def main():
    args = build_parser().parse_args()
    run = run_benchmark(
        provider_name=args.provider,
        model=args.model,
        limit=args.limit,
        seed=args.seed,
        dataset=args.dataset,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        repetitions=args.repetitions,
        prompt_variant=args.prompt_variant,
        experiment_id=args.experiment_id,
    )

    json_path, csv_path = save_results(
        run,
        args.output_dir,
        args.provider,
        args.model,
    )

    print("\n===== BENCHMARK SUMMARY =====")
    print(f"Total: {run['total']}")
    print(f"Answered: {run['answered']}")
    print(f"Correct: {run['correct']}")
    print(f"Hallucinated: {run['hallucinated']}")
    print(f"Accuracy: {run['accuracy_percent']}%")
    print(f"Hallucination rate: {run['hallucination_percent']}%")
    print(f"Errors: {run['errors']}")
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
