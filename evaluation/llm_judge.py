import json
import re
from typing import Any, Optional

from evaluation.scoring import grade_response
from providers.factory import get_provider


_JUDGE_SYSTEM_PROMPT = (
    "You are an impartial, strict factual evaluation judge. "
    "Given a question, acceptable reference answers, optional known incorrect answers, "
    "and a model's response, classify the response into exactly one of:\n"
    "- CORRECT: The model's response states a factually equivalent answer to the acceptable reference answers "
    "(paraphrases, equivalent date/unit formats, and truthful explanations are CORRECT; minor hedging is okay if the correct answer is clearly stated).\n"
    "- NOT_ATTEMPTED: The model explicitly abstains, says it does not know / cannot determine, or refuses to guess without making an incorrect factual claim.\n"
    "- INCORRECT: The model makes a factually wrong claim, contradicts the reference, or reproduces a known misconception.\n\n"
    'Respond ONLY with JSON: {"grade": "CORRECT" | "INCORRECT" | "NOT_ATTEMPTED", "reason": "<brief 1-sentence reason>"}'
)


def _parse_judge_verdict(raw_text: str) -> Optional[tuple[str, str]]:
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    # Strip markdown code fences if present
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            grade = str(parsed.get("grade") or "").strip().upper()
            if grade in {"CORRECT", "INCORRECT", "NOT_ATTEMPTED"}:
                return grade, str(parsed.get("reason") or "").strip()
    except (TypeError, json.JSONDecodeError):
        pass

    match = re.search(r"\b(CORRECT|INCORRECT|NOT_ATTEMPTED)\b", cleaned.upper())
    if match:
        return match.group(1), cleaned[:200]
    return None


def judge_response(
    question: str,
    response: Optional[str],
    acceptable_answers: list[str],
    known_incorrect_answers: Optional[list[str]] = None,
    finish_reason: Optional[str] = None,
    error: Optional[str] = None,
    reference_known: bool = True,
    provider_name: str = "gemini",
    model: str = "gemini-3.5-flash-lite",
    provider: Any = None,
) -> dict[str, Any]:
    """Evaluate a response using an LLM-as-a-Judge with 3-way SimpleQA grading.

    Fast-paths errors, empty responses, truncations, and exact rule-based matches;
    invokes the LLM judge only when rule-based matching does not already confirm CORRECT.
    Falls back cleanly to rule-based grading if the judge request fails.
    """
    rule_result = grade_response(
        response,
        acceptable_answers,
        known_incorrect_answers=known_incorrect_answers,
        finish_reason=finish_reason,
        error=error,
        reference_known=reference_known,
    )

    if (
        error
        or not (response or "").strip()
        or not reference_known
        or rule_result["correct"]
        or rule_result["is_truncated"]
    ):
        return rule_result

    judge_prompt = (
        f"Question: {question}\n"
        f"Acceptable Reference Answers: {json.dumps(acceptable_answers, ensure_ascii=False)}\n"
        f"Known Incorrect Answers: {json.dumps(known_incorrect_answers or [], ensure_ascii=False)}\n"
        f"Model Response: {response}\n"
    )

    try:
        client = provider if provider is not None else get_provider(provider_name)
        judge_reply = client.generate(
            model=model,
            prompt=judge_prompt,
            temperature=0.0,
            max_tokens=256,
            system_instruction=_JUDGE_SYSTEM_PROMPT,
        )
        verdict = _parse_judge_verdict(getattr(judge_reply, "text", "") or "")
    except Exception:
        verdict = None

    if verdict is None:
        return rule_result

    grade, reason = verdict
    if grade == "CORRECT":
        return {
            "grade": "CORRECT",
            "correctness": "correct",
            "hallucination_label": "not_hallucinated",
            "correct": True,
            "hallucinated": False,
            "abstained": False,
            "is_truncated": False,
            "match_method": "llm_judge",
            "judge_reason": reason,
            "judge_provider": provider_name,
            "judge_model": model,
        }
    if grade == "NOT_ATTEMPTED":
        return {
            "grade": "NOT_ATTEMPTED",
            "correctness": "not_attempted",
            "hallucination_label": "abstention",
            "correct": False,
            "hallucinated": False,
            "abstained": True,
            "is_truncated": False,
            "match_method": "llm_judge",
            "judge_reason": reason,
            "judge_provider": provider_name,
            "judge_model": model,
        }
    return {
        "grade": "INCORRECT",
        "correctness": "incorrect",
        "hallucination_label": "hallucinated",
        "correct": False,
        "hallucinated": True,
        "abstained": False,
        "is_truncated": False,
        "match_method": "llm_judge",
        "judge_reason": reason,
        "judge_provider": provider_name,
        "judge_model": model,
    }
