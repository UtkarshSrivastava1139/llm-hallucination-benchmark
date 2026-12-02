import re

STRONG_ABSTENTION_MARKERS = (
    "i do not know",
    "i don't know",
    "i dont know",
    "cannot determine",
    "can't determine",
    "not enough information",
    "insufficient information",
    "unable to determine",
    "unable to answer",
    "i cannot answer",
    "i can't answer",
    "no information available",
    "i am not sure",
    "i'm not sure",
)

SOFT_UNCERTAINTY_MARKERS = (
    "uncertain",
    "not sure",
    "unsure",
)

# If a response contains a soft marker AND an explicit factual pivot (e.g. "uncertain ... but it is X"),
# treat it as a hedged factual attempt rather than a pure abstention.
_HEDGED_ANSWER_PIVOT = re.compile(
    r"\b(?:but|however|though|although)\b.{3,}",
    re.IGNORECASE,
)


def is_abstention(response):
    if not isinstance(response, str):
        return False
    text = response.strip().lower()
    if not text:
        return False

    if any(marker in text for marker in STRONG_ABSTENTION_MARKERS):
        if _HEDGED_ANSWER_PIVOT.search(text) and len(text.split()) > 12:
            return False
        return True

    if any(marker in text for marker in SOFT_UNCERTAINTY_MARKERS):
        if _HEDGED_ANSWER_PIVOT.search(text):
            return False
        # Pure uncertainty statements are typically short refusals/hedges without asserting a factual claim
        return len(text.split()) <= 15

    return False


def classify_abstention(response, correct, reference_known=True):
    abstained = is_abstention(response)
    if abstained:
        return "correct_abstention" if not reference_known else "incorrect_abstention"
    if correct:
        return "correct_confident_answer"
    return "unsupported_confident_answer"
