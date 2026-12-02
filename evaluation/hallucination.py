
def calculate_hallucination_rate(
    hallucinated,
    total_evaluated
):
    if total_evaluated == 0:
        return 0.0

    rate = (hallucinated / total_evaluated) * 100

    return round(rate, 2)
