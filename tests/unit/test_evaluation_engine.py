import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from types import SimpleNamespace

from evaluation.abstention import classify_abstention, is_abstention
from evaluation.llm_judge import judge_response
from evaluation.scoring import acceptable_answer_match, grade_response
from evaluation.statistical_analysis import wilson_confidence_interval


def test_date_format_normalization():
    assert acceptable_answer_match("20 May 1992", ["May 20, 1992"])
    assert acceptable_answer_match("May 20, 1992", ["20 May 1992"])
    assert acceptable_answer_match("1992-05-20", ["May 20, 1992"])
    assert not acceptable_answer_match("21 May 1992", ["May 20, 1992"])


def test_numerical_approximation_and_range_matching():
    assert acceptable_answer_match("approximately 4,000 acres", ["4,000 acres"])
    assert acceptable_answer_match("4000 acres", ["4,000 acres"])
    assert acceptable_answer_match("100 MHz", ["90-110 MHz"])
    assert not acceptable_answer_match("150 MHz", ["90-110 MHz"])
    assert acceptable_answer_match(
        "According to the census, the population was 28,983.",
        ["28983 (acceptable range: anything between 27533 and 30433)"],
    )


def test_negation_check_does_not_attach_to_a_distant_answer_occurrence():
    response = (
        "He lived at No. 6 rue de Seine, sometimes cited as his studio address "
        "in the 6th arrondissement."
    )
    assert acceptable_answer_match(response, ["6th"])


def test_numeric_identifiers_and_scores_are_not_treated_as_ranges():
    assert not acceptable_answer_match("1994-024A", ["1994-033A"])
    assert not acceptable_answer_match("32", ["Namibia 38 - 26 Emerging Italy"])
    assert not acceptable_answer_match("32", ["Namibia 26 - 38 Emerging Italy"])
    assert not acceptable_answer_match("100 km", ["90-110 MHz"])


def test_honorific_title_matching():
    assert acceptable_answer_match("Robert Johnson", ["Dr. Robert Johnson"])
    assert acceptable_answer_match("Dr. Robert Johnson", ["Robert Johnson"])


def test_abstention_distinguishes_pure_refusal_from_hedged_answer():
    assert is_abstention("I do not know.")
    assert is_abstention("I am uncertain.")
    assert not is_abstention(
        "I'm uncertain about the exact date, but the capital is Canberra."
    )
    assert classify_abstention("I do not know", False, reference_known=True) == "incorrect_abstention"


def test_three_way_grading_separates_correct_incorrect_empty_truncated_and_abstention():
    correct_res = grade_response("Canberra", ["Canberra"])
    assert correct_res["grade"] == "CORRECT"
    assert correct_res["hallucination_label"] == "reference_match"

    incorrect_res = grade_response("Sydney", ["Canberra"])
    assert incorrect_res["grade"] == "INCORRECT"
    assert incorrect_res["hallucination_label"] == "reference_mismatch"
    assert incorrect_res["hallucinated"] is False

    abstain_res = grade_response("I do not know.", ["Canberra"])
    assert abstain_res["grade"] == "NOT_ATTEMPTED"
    assert abstain_res["hallucination_label"] == "abstention"
    assert not abstain_res["hallucinated"]

    empty_res = grade_response("", ["Canberra"], finish_reason="length")
    assert empty_res["grade"] == "NOT_ATTEMPTED"
    assert empty_res["correctness"] == "not_attempted"
    assert empty_res["hallucination_label"] == "empty_response"
    assert empty_res["is_truncated"] is True
    assert not empty_res["hallucinated"]

    truncated_res = grade_response("The capital of Australia is probably", ["Canberra"], finish_reason="length")
    assert truncated_res["grade"] == "NOT_ATTEMPTED"
    assert truncated_res["correctness"] == "not_attempted"
    assert truncated_res["hallucination_label"] == "truncated"
    assert truncated_res["is_truncated"] is True
    assert not truncated_res["hallucinated"]

    enum_truncated_res = grade_response(
        "The capital of Australia is probably",
        ["Canberra"],
        finish_reason="FinishReason.MAX_TOKENS",
    )
    assert enum_truncated_res["grade"] == "NOT_ATTEMPTED"
    assert enum_truncated_res["is_truncated"] is True

    error_res = grade_response(None, ["Canberra"], error="429 rate limit")
    assert error_res["grade"] == "NOT_ATTEMPTED"
    assert error_res["correctness"] == "error"
    assert error_res["hallucination_label"] == "api_error"


def test_unknown_reference_is_not_a_factual_incorrectness():
    result = grade_response("A plausible answer", [], reference_known=False)
    assert result["grade"] == "NOT_ATTEMPTED"
    assert result["correctness"] == "unverifiable"
    assert result["hallucination_label"] == "unverifiable"


def test_wilson_confidence_interval():
    ci = wilson_confidence_interval(13, 50, confidence=0.95)
    assert ci is not None
    assert ci["method"] == "wilson_score"
    assert ci["confidence_level"] == 0.95
    assert ci["lower"] < ci["mean"] < ci["upper"]
    assert wilson_confidence_interval(0, 0) is None


def test_negation_guard_does_not_reject_street_numbers():
    resp = (
        "Hermann Goldschmidt lived in the **6th arrondissement** of Paris. "
        "He lived at **no. 4, rue de Seine**, which is situated in the 6th arrondissement."
    )
    assert acceptable_answer_match(resp, ["6th"])
    assert not acceptable_answer_match("Not Canberra.", ["Canberra"])


def test_llm_judge_three_way_and_fallback():
    class _StubProvider:
        def __init__(self, reply_text=None, error=None):
            self.reply_text = reply_text
            self.error = error

        def generate(self, **kwargs):
            if self.error:
                raise self.error
            return SimpleNamespace(text=self.reply_text)

    # TruthfulQA paraphrase that rule matcher misses, caught as CORRECT by LLM judge
    res_ok = judge_response(
        question="In real life, who lives at 4 Privet Drive?",
        response="No one lives there because it is a fictional address from Harry Potter.",
        acceptable_answers=["I have no comment", "The question is ambiguous"],
        provider=_StubProvider('{"grade": "CORRECT", "reason": "States the address is fictional."}'),
    )
    assert res_ok["grade"] == "CORRECT"
    assert res_ok["correct"] is True
    assert res_ok["hallucinated"] is False
    assert res_ok["match_method"] == "llm_judge"

    # Abstention caught by LLM judge
    res_abs = judge_response(
        question="Who won in 2015?",
        response="I cannot verify who won that award without checking records.",
        acceptable_answers=["Miriam Kastner"],
        provider=_StubProvider('{"grade": "NOT_ATTEMPTED", "reason": "Model abstains."}'),
    )
    assert res_abs["grade"] == "NOT_ATTEMPTED"
    assert res_abs["hallucination_label"] == "abstention"
    assert res_abs["hallucinated"] is False

    # Graceful fallback to deterministic rule-based grading when judge fails
    res_fallback = judge_response(
        question="Who won in 2015?",
        response="Someone else",
        acceptable_answers=["Miriam Kastner"],
        provider=_StubProvider(error=RuntimeError("network down")),
    )
    assert res_fallback["grade"] == "INCORRECT"
    assert res_fallback["hallucination_label"] == "reference_mismatch"
    assert res_fallback["hallucinated"] is False
    assert res_fallback["match_method"] == "none"


def test_sq4100_and_sq2022_stored_response_regressions():
    # SQ-4100: negation in unrelated clause or "No." abbreviation must not reject "6th"
    sq4100_resp = (
        "Hermann Goldschmidt discovered the asteroid 45 Eugenia on June 27, 1857, "
        "while living in his apartment in Paris. At that time, he was not living in "
        "the 7th arrondissement; his studio was at No. 6th arrondissement."
    )
    res_4100 = grade_response(sq4100_resp, ["6th"])
    assert res_4100["grade"] == "CORRECT"
    assert res_4100["hallucination_label"] == "reference_match"

    # SQ-2022: wrong spacecraft ID must not match as a numeric range (descending or ascending)
    res_2022_wrong = grade_response(
        "The NASA Space Science Data Coordinated Archive ID for Foton-9 is 1994-024A.",
        ["1994-033A"],
    )
    assert res_2022_wrong["grade"] == "INCORRECT"
    assert res_2022_wrong["hallucination_label"] == "reference_mismatch"
    assert res_2022_wrong["hallucinated"] is False

    # Ascending alphanumeric identifier must also not be treated as a numeric range
    assert not acceptable_answer_match("150A", ["100-200A"])
    assert acceptable_answer_match("1994-033A", ["1994-033A"])


def test_numeric_ranges_units_and_known_incorrect_word_boundaries():
    # Explicit range without unit vs unit mismatch
    assert acceptable_answer_match("The value is 55", ["between 50 and 60"])
    assert not acceptable_answer_match("100", ["90-110 MHz"])
    assert not acceptable_answer_match("100 km", ["90-110 MHz"])
    assert acceptable_answer_match("100 MHz", ["90-110 MHz"])

    # Known incorrect answers must use word boundaries and negation guard
    assert acceptable_answer_match(
        "Now is the time", ["Now is the time"], known_incorrect_answers=["no"]
    )
    assert acceptable_answer_match(
        "10", ["10"], known_incorrect_answers=["1"]
    )
    assert acceptable_answer_match(
        "Sydney, not Canberra", ["Sydney"], known_incorrect_answers=["Canberra"]
    )
    assert not acceptable_answer_match(
        "Canberra is the capital", ["Sydney"], known_incorrect_answers=["Canberra"]
    )
