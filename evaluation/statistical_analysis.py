import math
import random


def summarize(values):
    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "minimum": None,
            "maximum": None,
        }

    ordered = sorted(float(value) for value in values)
    count = len(ordered)
    midpoint = count // 2
    median = (
        ordered[midpoint]
        if count % 2
        else (ordered[midpoint - 1] + ordered[midpoint]) / 2
    )
    se = 0.0
    if count > 1:
        mean = sum(ordered) / count
        variance = sum((value - mean) ** 2 for value in ordered) / (count - 1)
        se = math.sqrt(variance) / math.sqrt(count)
    return {
        "count": count,
        "mean": sum(ordered) / count,
        "median": median,
        "minimum": ordered[0],
        "maximum": ordered[-1],
        "se": se,
    }


def percentile(values, percentile_value):
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    rank = (len(ordered) - 1) * percentile_value
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)


def bootstrap_mean(values, repetitions=1000, seed=42):
    if not values:
        return None
    rng = random.Random(seed)
    means = []
    population = [float(value) for value in values]
    for _ in range(repetitions):
        sample = [rng.choice(population) for _ in population]
        means.append(sum(sample) / len(sample))
    ordered = sorted(means)
    lower = ordered[max(0, int(repetitions * 0.025))]
    upper = ordered[min(repetitions - 1, int(repetitions * 0.975))]
    mean = sum(population) / len(population)
    if len(population) > 1:
        se = (
            sum((value - mean) ** 2 for value in population)
            / (len(population) - 1)
        ) ** 0.5 / math.sqrt(len(population))
    else:
        se = 0.0
    return {
        "mean": mean,
        "se": se,
        "lower": lower,
        "upper": upper,
        "confidence_level": 0.95,
        "method": "bootstrap_percentile",
    }


def wilson_confidence_interval(successes, total, confidence=0.95):
    """Compute Wilson score confidence interval for a binomial proportion (in percent 0-100)."""
    if total <= 0:
        return None
    # z-score for common confidence levels (default 95% -> 1.959964)
    z_map = {0.90: 1.644854, 0.95: 1.959964, 0.99: 2.575829}
    z = z_map.get(round(float(confidence), 2), 1.959964)
    p = max(0.0, min(1.0, float(successes) / float(total)))
    n = float(total)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return {
        "mean": round(p * 100.0, 4),
        "lower": round(max(0.0, center - margin) * 100.0, 4),
        "upper": round(min(1.0, center + margin) * 100.0, 4),
        "confidence_level": float(confidence),
        "method": "wilson_score",
    }


def paired_comparison(values_a, values_b):
    if isinstance(values_a, dict) and isinstance(values_b, dict):
        shared = sorted(set(values_a).intersection(values_b))
        paired = [
            (float(values_a[key]), float(values_b[key]))
            for key in shared
            if values_a[key] is not None and values_b[key] is not None
        ]
        differences = [a - b for a, b in paired]
        if not differences:
            return {"n": 0, "count": 0, "mean_difference": 0.0, "difference": 0.0}
        mean_difference = sum(differences) / len(differences)
        return {
            "n": len(paired),
            "count": len(paired),
            "mean_difference": mean_difference,
            "difference": mean_difference,
        }

    paired = [
        (float(a), float(b))
        for a, b in zip(values_a, values_b)
        if a is not None and b is not None
    ]
    differences = [a - b for a, b in paired]
    if not paired:
        return {"count": 0, "mean_difference": 0.0, "se": 0.0}
    stats = summarize(differences)
    return {
        "count": len(paired),
        "mean_difference": stats["mean"],
        "mean": stats["mean"],
        "se": stats["se"],
    }
