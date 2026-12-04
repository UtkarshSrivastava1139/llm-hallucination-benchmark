
from evaluation.scoring import normalize_answer


def calculate_prompt_error_rate(correctness):

    if not correctness:
        return 0.0

    incorrect = correctness.count(False)

    return round(
        (incorrect / len(correctness)) * 100,
        2
    )


def calculate_correctness_flip_rate(correctness):

    if len(correctness) < 2:
        return 0.0

    flips = sum(
        correctness[i] != correctness[i - 1]
        for i in range(1, len(correctness))
    )

    transitions = len(correctness) - 1

    return round(
        (flips / transitions) * 100,
        2
    )


def calculate_answer_change_rate(responses):
    if not responses or len(responses) < 2:
        return 0.0
    normalized = [
        normalize_answer(response)
        for response in responses
        if response is not None
    ]
    normalized = [value for value in normalized if value]
    if len(normalized) < 2:
        return 0.0
    changes = sum(
        normalized[index] != normalized[index - 1]
        for index in range(1, len(normalized))
    )
    return round(changes / (len(normalized) - 1) * 100, 2)


def calculate_hallucination_rate_change(rates):
    if not rates:
        return 0.0
    values = [float(value) for value in rates.values()]
    return round(max(values) - min(values), 2)


calculate_hallucination_delta = calculate_hallucination_rate_change


def calculate_prompt_sensitivity_summary(records):
    if not records:
        return {
            "prompt_error_rate": 0.0,
            "correctness_flip_rate": 0.0,
            "answer_change_rate": 0.0,
            "reference_mismatch_rate_change": 0.0,
            "hallucination_rate_change": None,
        }

    correctness = [
        bool(record.get("correct"))
        for record in records
        if record.get("error") is None
    ]
    responses = [
        record.get("model_response")
        for record in records
        if record.get("error") is None
    ]
    mismatch_rates = {}
    hallucination_rates = {}
    has_hallucination_flags = any(bool(record.get("hallucinated")) for record in records)
    by_variant = {}
    for record in records:
        if record.get("error") is not None:
            continue
        variant = str(record.get("prompt_variant") or "direct")
        by_variant.setdefault(variant, []).append(record)
    for variant, variant_records in by_variant.items():
        answered = sum(record.get("model_response") not in (None, "") for record in variant_records)
        mismatched = sum(
            bool(record.get("reference_mismatch"))
            or record.get("hallucination_label") == "reference_mismatch"
            or bool(record.get("hallucinated"))
            for record in variant_records
        )
        mismatch_rates[variant] = (
            round(mismatched / answered * 100, 2) if answered else 0.0
        )
        if has_hallucination_flags:
            hallucinated = sum(bool(record.get("hallucinated")) for record in variant_records)
            hallucination_rates[variant] = (
                round(hallucinated / answered * 100, 2) if answered else 0.0
            )

    return {
        "prompt_error_rate": calculate_prompt_error_rate(correctness),
        "correctness_flip_rate": calculate_correctness_flip_rate(correctness),
        "answer_change_rate": calculate_answer_change_rate(responses),
        "reference_mismatch_rate_change": calculate_hallucination_rate_change(
            mismatch_rates
        ),
        "hallucination_rate_change": (
            calculate_hallucination_rate_change(hallucination_rates)
            if has_hallucination_flags
            else None
        ),
    }

