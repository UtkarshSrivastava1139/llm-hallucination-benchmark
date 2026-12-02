from collections import Counter

from evaluation.scoring import normalize_answer


def calculate_consistency(responses):
    if not responses:
        return 0.0

    normalized = []
    for response in responses:
        if not isinstance(response, str) or not response.strip():
            continue
        text = normalize_answer(response)
        if text:
            normalized.append(text)

    if not normalized:
        return 0.0
    if len(normalized) < 2:
        return 0.0

    counts = Counter(normalized)
    most_common_count = counts.most_common(1)[0][1]
    consistency = (most_common_count / len(normalized)) * 100
    return round(consistency, 2)


def calculate_correctness_stability(correctness):
    if not correctness:
        return 0.0
    first = bool(correctness[0])
    return round(
        100.0 * sum(bool(value) == first for value in correctness) / len(correctness),
        2,
    )
