import statistics
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from evaluation.consistency import calculate_consistency
from evaluation.prompt_sensitivity import (
    calculate_answer_change_rate,
    calculate_correctness_flip_rate,
    calculate_prompt_error_rate,
)
from evaluation.statistical_analysis import wilson_confidence_interval
from storage.repositories import BenchmarkRepository


PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PROMPT_VARIANT_ORDER = ("direct", "rephrased", "neutral", "cautious", "leading")
_REFERENCE_LABELS = {
    "reference_match",
    "reference_mismatch",
    "abstention",
    "truncated",
    "unverifiable",
}


def _raw_metadata(response: Mapping[str, Any]) -> Mapping[str, Any]:
    raw = response.get("raw_response")
    return raw if isinstance(raw, Mapping) else {}


def _token_usage(response: Mapping[str, Any]) -> Mapping[str, Any]:
    usage = response.get("token_usage")
    if isinstance(usage, Mapping):
        return usage
    return _raw_metadata(response)


def _is_error(response: Mapping[str, Any]) -> bool:
    return str(response.get("request_status") or "").strip().lower() == "error"


def _is_empty(response: Mapping[str, Any]) -> bool:
    return (
        str(response.get("request_status") or "").strip().lower() == "empty_response"
        or not str(response.get("model_response") or "").strip()
    )


def _evaluation_labels(
    response: Mapping[str, Any],
    evaluation: Mapping[str, Any] | None,
) -> tuple[bool | None, str | None]:
    if evaluation is not None:
        correctness = str(evaluation.get("correctness") or "").strip().lower()
        correct = True if correctness == "correct" else False if correctness == "incorrect" else None
        reference_label = str(
            evaluation.get("reference_label")
            or evaluation.get("hallucination_label")
            or ""
        ).strip().lower()
        reference_label = {
            "not_hallucinated": "reference_match",
            "hallucinated": "reference_mismatch",
        }.get(reference_label, reference_label)
        return correct, reference_label if reference_label in _REFERENCE_LABELS else None

    raw = _raw_metadata(response)
    correct_value = raw.get("correct")
    hallucinated_value = raw.get("hallucinated")
    correct = correct_value if isinstance(correct_value, bool) else None
    reference_label = None
    if isinstance(hallucinated_value, bool):
        reference_label = (
            "reference_mismatch" if hallucinated_value else "reference_match"
        )
    return correct, reference_label


def _usable_evaluation_labels(
    response: Mapping[str, Any],
    evaluation: Mapping[str, Any] | None,
) -> tuple[bool | None, str | None]:
    if _is_error(response) or _is_empty(response):
        return None, None
    return _evaluation_labels(response, evaluation)


def _percent(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator * 100, 2) if denominator else None


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * fraction, 4)


def summarize_responses(
    responses: list[Mapping[str, Any]],
    evaluations: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    evaluations = evaluations or {}
    error_count = sum(_is_error(response) for response in responses)
    empty_count = sum(
        not _is_error(response) and _is_empty(response) for response in responses
    )
    answered = [
        response
        for response in responses
        if not _is_error(response) and not _is_empty(response)
    ]

    correctness_records: list[tuple[Mapping[str, Any], bool]] = []
    reference_labels: list[str] = []
    abstention_labeled = 0
    abstention_count = 0
    label_sources = {"evaluation_record": 0, "stored_result": 0}
    for response in answered:
        evaluation = evaluations.get(str(response.get("response_id") or ""))
        correct, hallucination = _usable_evaluation_labels(
            response, evaluation
        )
        if correct is not None:
            correctness_records.append((response, correct))
        if hallucination is not None:
            reference_labels.append(hallucination)
        if correct is not None or hallucination is not None:
            label_sources["evaluation_record" if evaluation is not None else "stored_result"] += 1
        raw = _raw_metadata(response)
        abstention_label = str(
            (evaluation or {}).get("abstention_label")
            or raw.get("abstention_label")
            or ""
        ).strip().lower()
        if abstention_label in {
            "correct_abstention",
            "incorrect_abstention",
            "correct_confident_answer",
            "unsupported_confident_answer",
            "not_abstained",
            "not_abstention",
        }:
            abstention_labeled += 1
            abstention_count += abstention_label in {
                "correct_abstention",
                "incorrect_abstention",
            }

    correct_count = sum(correct for _, correct in correctness_records)
    incorrect_count = len(correctness_records) - correct_count
    reference_mismatch_count = sum(
        label == "reference_mismatch" for label in reference_labels
    )
    reference_match_count = sum(
        label == "reference_match" for label in reference_labels
    )
    reference_denominator = reference_mismatch_count + reference_match_count
    labeled_abstention_count = sum(
        label == "abstention" for label in reference_labels
    )
    reference_mismatch_rate = _percent(
        reference_mismatch_count, reference_denominator
    )
    truncated_count = sum(
        str(response.get("finish_reason") or "").strip().lower() == "length"
        for response in responses
    )
    evaluated_count = len(correctness_records)
    unclassified_count = len(answered) - evaluated_count
    all_accuracy = _percent(correct_count, len(responses))
    attempted_accuracy = _percent(correct_count, evaluated_count)

    latency_values = [
        float(response["latency_seconds"])
        for response in answered
        if response.get("latency_seconds") is not None
    ]
    input_tokens: list[float] = []
    output_tokens: list[float] = []
    total_tokens: list[float] = []
    for response in answered:
        usage = _token_usage(response)
        input_value = usage.get("input_tokens")
        output_value = usage.get("output_tokens")
        total_value = usage.get("total_tokens")
        if input_value is not None:
            input_tokens.append(float(input_value))
        if output_value is not None:
            output_tokens.append(float(output_value))
        if total_value is not None:
            total_tokens.append(float(total_value))
        elif input_value is not None or output_value is not None:
            total_tokens.append(float(input_value or 0) + float(output_value or 0))

    consistency_groups: dict[tuple[str, str, str, str, str], list[str]] = defaultdict(list)
    variant_groups: dict[
        tuple[str, str, str, str, int],
        list[tuple[str, Mapping[str, Any], bool | None]],
    ] = defaultdict(list)
    per_variant: dict[str, list[bool]] = defaultdict(list)
    for response in answered:
        text = str(response.get("model_response") or "").strip()
        variant = str(response.get("prompt_variant") or "direct")
        question_id = str(response.get("question_id") or "")
        repetition = int(response.get("repetition") or 1)
        experiment_id = str(response.get("experiment_id") or "")
        provider = str(response.get("provider") or "")
        model_id = str(response.get("model_id") or "")
        evaluation = evaluations.get(str(response.get("response_id") or ""))
        correct, _ = _evaluation_labels(response, evaluation)
        if text and question_id:
            consistency_groups[
                (experiment_id, provider, model_id, question_id, variant)
            ].append(text)
            variant_groups[
                (experiment_id, provider, model_id, question_id, repetition)
            ].append((variant, response, correct))
            if correct is not None:
                per_variant[variant].append(correct)

    consistency_scores = [
        calculate_consistency(texts)
        for texts in consistency_groups.values()
        if len(texts) >= 2
    ]
    change_scores: list[float] = []
    flip_scores: list[float] = []
    error_scores: list[float] = []
    for entries in variant_groups.values():
        if len(entries) < 2:
            continue
        variant_order = {name: index for index, name in enumerate(_PROMPT_VARIANT_ORDER)}
        entries.sort(key=lambda entry: (variant_order.get(entry[0], len(variant_order)), entry[0]))
        texts = [str(entry[1].get("model_response") or "") for entry in entries]
        change_scores.append(calculate_answer_change_rate(texts))
        labeled = [entry[2] for entry in entries if entry[2] is not None]
        if len(labeled) >= 2:
            flip_scores.append(calculate_correctness_flip_rate(labeled))
            error_scores.append(calculate_prompt_error_rate(labeled))

    variant_accuracy = [
        {
            "prompt_variant": variant,
            "correct": sum(values),
            "evaluated": len(values),
            "accuracy": _percent(sum(values), len(values)),
        }
        for variant, values in sorted(per_variant.items())
    ]
    token_count = len(total_tokens)

    return {
        "response_count": len(responses),
        "answered_count": len(answered),
        "error_count": error_count,
        "empty_response_count": empty_count,
        "truncated_count": truncated_count,
        "unclassified_count": unclassified_count,
        "accuracy": {
            "value": all_accuracy,
            "correct": correct_count,
            "incorrect": incorrect_count,
            "denominator": len(responses),
            "coverage_percent": _percent(evaluated_count, len(responses)),
            "confidence_interval": wilson_confidence_interval(
                correct_count, len(responses)
            ),
        },
        "attempted_accuracy": {
            "value": attempted_accuracy,
            "correct": correct_count,
            "incorrect": incorrect_count,
            "denominator": evaluated_count,
            "coverage_percent": _percent(evaluated_count, len(responses)),
            "confidence_interval": wilson_confidence_interval(
                correct_count, evaluated_count
            ),
        },
        "reference_mismatch_rate": {
            "value": reference_mismatch_rate,
            "reference_mismatches": reference_mismatch_count,
            "reference_matches": reference_match_count,
            "denominator": reference_denominator,
            "unclassified": len(answered) - reference_denominator,
            "coverage_percent": _percent(reference_denominator, len(responses)),
            "confidence_interval": wilson_confidence_interval(
                reference_mismatch_count, reference_denominator
            ),
            "method": "deterministic_reference_mismatch_proxy",
        },
        "hallucination_rate": {
            "value": None,
            "available": False,
            "reason": "No claim-level hallucination verifier is configured.",
            "denominator": 0,
        },
        "abstention_rate": {
            "value": _percent(labeled_abstention_count, abstention_labeled),
            "abstentions": labeled_abstention_count,
            "denominator": abstention_labeled,
        },
        "label_sources": label_sources,
        "consistency": {
            "value": round(statistics.mean(consistency_scores), 2)
            if consistency_scores
            else None,
            "groups": len(consistency_scores),
        },
        "prompt_sensitivity": {
            "answer_change_rate": round(statistics.mean(change_scores), 2)
            if change_scores
            else None,
            "correctness_flip_rate": round(statistics.mean(flip_scores), 2)
            if flip_scores
            else None,
            "prompt_error_rate": round(statistics.mean(error_scores), 2)
            if error_scores
            else None,
            "by_variant": variant_accuracy,
            "groups": len(change_scores),
        },
        "latency": {
            "mean": round(statistics.mean(latency_values), 4) if latency_values else None,
            "median": round(statistics.median(latency_values), 4) if latency_values else None,
            "p90": _percentile(latency_values, 0.9) if len(latency_values) >= 10 else None,
            "count": len(latency_values),
        },
        "token_usage": {
            "input_total": int(sum(input_tokens)) if input_tokens else None,
            "output_total": int(sum(output_tokens)) if output_tokens else None,
            "total": int(sum(total_tokens)) if total_tokens else None,
            "average_input": round(statistics.mean(input_tokens), 2) if input_tokens else None,
            "average_output": round(statistics.mean(output_tokens), 2) if output_tokens else None,
            "average_total": round(statistics.mean(total_tokens), 2) if total_tokens else None,
            "count": token_count,
        },
    }


def _response_dataset(response: Mapping[str, Any]) -> str:
    raw = _raw_metadata(response)
    evaluation_metadata = response.get("evaluation_metadata")
    if not isinstance(evaluation_metadata, Mapping):
        evaluation_metadata = {}
    return str(
        raw.get("dataset")
        or evaluation_metadata.get("dataset")
        or "Unknown"
    )


class AnalyticsService:
    def __init__(
        self,
        db_path: str | Path | None = None,
        repository: BenchmarkRepository | None = None,
    ) -> None:
        path = db_path or PROJECT_ROOT / "results" / "benchmark.db"
        self.repository = repository or BenchmarkRepository(path)

    @staticmethod
    def _evaluation_map(detail: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
        return {
            str(item["response_id"]): item
            for item in detail.get("evaluations", [])
            if item.get("response_id")
        }

    @staticmethod
    def _group_models(
        responses: list[Mapping[str, Any]],
    ) -> dict[tuple[str, str], list[Mapping[str, Any]]]:
        grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
        for response in responses:
            grouped[
                (
                    str(response.get("provider") or ""),
                    str(response.get("model_id") or ""),
                )
            ].append(response)
        return grouped

    def get_overview(self) -> dict[str, Any]:
        experiments = self.repository.list_experiments()
        all_responses: list[Mapping[str, Any]] = []
        all_evaluations: dict[str, Mapping[str, Any]] = {}
        recent = []
        model_responses: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
        model_evaluations: dict[tuple[str, str], dict[str, Mapping[str, Any]]] = defaultdict(dict)

        for experiment in experiments:
            detail = self.repository.load_experiment_details(experiment["experiment_id"])
            responses = detail["responses"]
            evaluations = self._evaluation_map(detail)
            experiment_metrics = summarize_responses(responses, evaluations)
            all_responses.extend(responses)
            all_evaluations.update(evaluations)
            for key, rows in self._group_models(responses).items():
                model_responses[key].extend(rows)
                model_evaluations[key].update(evaluations)
            recent.append(
                {
                    **experiment,
                    "response_count": len(responses),
                    "evaluation_count": len(evaluations),
                    "labelled_response_count": experiment_metrics["accuracy"]["denominator"],
                    "model_count": len(self._group_models(responses)),
                }
            )

        overall = summarize_responses(all_responses, all_evaluations)
        models = []
        for (provider, model_id), responses in sorted(model_responses.items()):
            models.append(
                {
                    "provider": provider,
                    "model_id": model_id,
                    "metrics": summarize_responses(
                        responses, model_evaluations[(provider, model_id)]
                    ),
                }
            )

        recent.sort(
            key=lambda item: item.get("completed_at") or item.get("created_at") or "",
            reverse=True,
        )
        return {
            "total_experiments": len(experiments),
            "total_responses": len(all_responses),
            "models_evaluated": len(model_responses),
            "overall": overall,
            "overall_accuracy": overall["accuracy"]["value"],
            "overall_reference_mismatch_rate": overall[
                "reference_mismatch_rate"
            ]["value"],
            "overall_hallucination_rate": None,
            "average_consistency": overall["consistency"]["value"],
            "average_prompt_sensitivity": overall["prompt_sensitivity"]["answer_change_rate"],
            "average_latency": overall["latency"]["mean"],
            "model_performance": models,
            "recent_experiments": recent[:10],
        }

    def get_comparison(
        self,
        experiment_id: str | None = None,
        dataset: str | None = None,
        providers: list[str] | None = None,
        models: list[str] | None = None,
        prompt_variant: str | None = None,
        experiment_ids: list[str] | None = None,
        model_experiment_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        selected_experiments = list(dict.fromkeys(experiment_ids or []))
        if not selected_experiments and experiment_id:
            selected_experiments = [experiment_id]
        if not selected_experiments:
            return {
                "experiments": [],
                "datasets": [],
                "prompt_variants": [],
                "model_options": [],
                "models": [],
                "questions": [],
            }

        details = {
            selected_id: self.repository.load_experiment_details(selected_id)
            for selected_id in selected_experiments
        }
        experiments = [
            details[selected_id]["experiment"] for selected_id in selected_experiments
        ]
        all_rows: list[Mapping[str, Any]] = []
        all_evaluations: dict[str, Mapping[str, Any]] = {}
        datasets_by_experiment = []
        variants_by_experiment = []
        for selected_id in selected_experiments:
            detail = details[selected_id]
            all_rows.extend(detail["responses"])
            all_evaluations.update(self._evaluation_map(detail))
            datasets_by_experiment.append(
                {
                    _response_dataset(response)
                    for response in detail["responses"]
                    if _response_dataset(response) != "Unknown"
                }
            )
            variants_by_experiment.append(
                {
                    str(response.get("prompt_variant") or "direct")
                    for response in detail["responses"]
                }
            )
        datasets = sorted(set.intersection(*datasets_by_experiment)) if datasets_by_experiment else []
        variants = sorted(set.intersection(*variants_by_experiment)) if variants_by_experiment else []
        rows = [
            response
            for response in all_rows
            if str(response.get("experiment_id") or "") in details
        ]
        if dataset:
            rows = [
                response
                for response in rows
                if _response_dataset(response).casefold() == dataset.casefold()
            ]
        if prompt_variant:
            rows = [
                response
                for response in rows
                if str(response.get("prompt_variant") or "direct").casefold()
                == prompt_variant.casefold()
            ]

        grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
        experiment_names = {
            selected_id: str(details[selected_id]["experiment"].get("name") or selected_id)
            for selected_id in selected_experiments
        }
        for response in rows:
            grouped[
                (
                    str(response.get("experiment_id") or ""),
                    str(response.get("provider") or ""),
                    str(response.get("model_id") or ""),
                )
            ].append(response)
        model_options = [
            {
                "experiment_id": experiment_id,
                "experiment_name": experiment_names[experiment_id],
                "provider": provider,
                "model_id": model_id,
                "label": f"{experiment_names[experiment_id]} · {provider}/{model_id}",
                "response_count": len(responses),
                "question_count": len({str(row.get("question_id")) for row in responses}),
            }
            for (experiment_id, provider, model_id), responses in sorted(grouped.items())
        ]
        selected_run_ids = model_experiment_ids or []
        if not selected_run_ids and providers and models:
            selected_run_ids = [selected_experiments[0]] * len(providers)
        selected_pairs = list(
            zip(selected_run_ids, providers or [], models or [])
        )
        if selected_pairs:
            grouped = {
                pair: grouped[pair]
                for pair in selected_pairs
                if pair in grouped
            }

        comparison_models = []
        question_sets = [
            {str(row.get("question_id") or "") for row in model_rows} - {""}
            for model_rows in grouped.values()
        ]
        common_questions = set.intersection(*question_sets) if len(question_sets) >= 2 else set()
        for (run_id, provider, model_id), model_rows in sorted(grouped.items()):
            comparable_rows = [
                response
                for response in model_rows
                if not selected_pairs
                or str(response.get("question_id") or "") in common_questions
            ]
            metrics = summarize_responses(comparable_rows, all_evaluations)
            comparison_models.append(
                {
                    "experiment_id": run_id,
                    "experiment_name": experiment_names[run_id],
                    "provider": provider,
                    "model_id": model_id,
                    "label": f"{experiment_names[run_id]} · {provider}/{model_id}",
                    "metrics": metrics,
                    "coverage": {
                        "available_questions": len(
                            {
                                str(row.get("question_id") or "")
                                for row in model_rows
                                if row.get("question_id")
                            }
                        ),
                        "common_questions": len(common_questions),
                        "excluded_questions": max(
                            0,
                            len(
                                {
                                    str(row.get("question_id") or "")
                                    for row in model_rows
                                    if row.get("question_id")
                                }
                            )
                            - len(common_questions),
                        ),
                    },
                }
            )

        questions = []
        if len(comparison_models) >= 2:
            selected_keys = set(grouped)
            rows_by_question_and_model: dict[
                tuple[str, tuple[str, str, str]], list[Mapping[str, Any]]
            ] = defaultdict(list)
            for response in rows:
                model_key = (
                    str(response.get("experiment_id") or ""),
                    str(response.get("provider") or ""),
                    str(response.get("model_id") or ""),
                )
                question_id = str(response.get("question_id") or "")
                if model_key in selected_keys and question_id in common_questions:
                    rows_by_question_and_model[(question_id, model_key)].append(response)

            for question_id in sorted(common_questions):
                by_model = {}
                for model_key in selected_keys:
                    candidates = rows_by_question_and_model.get((question_id, model_key), [])
                    if not candidates:
                        continue
                    variant_order = {
                        name: index for index, name in enumerate(_PROMPT_VARIANT_ORDER)
                    }
                    candidates.sort(
                        key=lambda response: (
                            variant_order.get(
                                str(response.get("prompt_variant") or "direct"),
                                len(variant_order),
                            ),
                            int(response.get("repetition") or 1),
                        )
                    )
                    by_model[model_key] = candidates[0]
                if len(by_model) != len(selected_keys):
                    continue
                first = next(iter(by_model.values()))
                raw = _raw_metadata(first)
                responses_for_question = []
                for model in comparison_models:
                    pair = (
                        model["experiment_id"],
                        model["provider"],
                        model["model_id"],
                    )
                    response = by_model[pair]
                    evaluation = all_evaluations.get(
                        str(response.get("response_id") or "")
                    )
                    correct, hallucination = _usable_evaluation_labels(
                        response, evaluation
                    )
                    responses_for_question.append(
                        {
                            "experiment_id": pair[0],
                            "experiment_name": model["experiment_name"],
                            "provider": pair[1],
                            "model_provider": pair[1],
                            "model_id": pair[2],
                            "model_response": response.get("model_response"),
                            "request_status": response.get("request_status"),
                            "correctness": (
                                "correct" if correct is True else "incorrect" if correct is False else None
                            ),
                            "hallucination_label": hallucination,
                            "reference_classification": hallucination,
                            "latency_seconds": response.get("latency_seconds"),
                            "token_usage": _token_usage(response),
                        }
                    )
                questions.append(
                    {
                        "question_id": question_id,
                        "dataset": _response_dataset(first),
                        "question": raw.get("question"),
                        "reference_answer": raw.get("reference_answer"),
                        "responses": responses_for_question,
                    }
                )

        return {
            "experiments": experiments,
            "dataset": dataset,
            "datasets": datasets,
            "prompt_variant": prompt_variant,
            "prompt_variants": variants,
            "model_options": model_options,
            "models": comparison_models,
            "questions": questions,
        }

    def get_dataset_analytics(self) -> list[dict[str, Any]]:
        experiments = self.repository.list_experiments()
        grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        evaluations_by_dataset: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
        for experiment in experiments:
            detail = self.repository.load_experiment_details(experiment["experiment_id"])
            evaluations = self._evaluation_map(detail)
            for response in detail["responses"]:
                name = _response_dataset(response)
                grouped[name].append(response)
                if response.get("response_id") in evaluations:
                    evaluations_by_dataset[name][str(response["response_id"])] = evaluations[
                        str(response["response_id"])
                    ]
        return [
            {
                "dataset": name,
                "metrics": summarize_responses(rows, evaluations_by_dataset[name]),
            }
            for name, rows in sorted(grouped.items())
        ]

    def get_hallucination_findings(
        self, experiment_id: str | None = None
    ) -> dict[str, Any]:
        experiments = (
            [{"experiment_id": experiment_id}]
            if experiment_id
            else self.repository.list_experiments()
        )
        findings = []
        all_responses: list[Mapping[str, Any]] = []
        all_evaluations: dict[str, Mapping[str, Any]] = {}
        for experiment in experiments:
            detail = self.repository.load_experiment_details(experiment["experiment_id"])
            evaluations = self._evaluation_map(detail)
            all_responses.extend(detail["responses"])
            all_evaluations.update(evaluations)
            for response in detail["responses"]:
                evaluation = evaluations.get(str(response.get("response_id") or ""))
                correct, hallucination = _usable_evaluation_labels(
                    response, evaluation
                )
                raw = _raw_metadata(response)
                token_usage = _token_usage(response)
                findings.append(
                    {
                        "experiment_id": experiment["experiment_id"],
                        "response_id": response["response_id"],
                        "provider": response.get("provider"),
                        "model": response.get("model_id"),
                        "question_id": response.get("question_id"),
                        "dataset": _response_dataset(response),
                        "question": raw.get("question"),
                        "reference_answer": raw.get("reference_answer"),
                        "prompt_variant": response.get("prompt_variant"),
                        "request_status": response.get("request_status"),
                        "model_response": response.get("model_response"),
                        "correctness": (
                            "correct" if correct is True else "incorrect" if correct is False else None
                        ),
                        "hallucination_label": hallucination,
                        "reference_classification": hallucination,
                        "abstention_label": evaluation.get("abstention_label")
                        if evaluation
                        else None,
                        "latency_seconds": response.get("latency_seconds"),
                        "token_usage": token_usage,
                        "error_details": response.get("error_details"),
                        "evaluation_source": (
                            "evaluation_record" if evaluation else "stored_result"
                            if correct is not None or hallucination is not None
                            else None
                        ),
                    }
                )
        metrics = summarize_responses(all_responses, all_evaluations)
        return {"findings": findings, "metrics": metrics}
