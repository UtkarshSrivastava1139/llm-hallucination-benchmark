from collections.abc import Mapping

from fastapi import APIRouter, HTTPException, Query

from storage.repositories import BenchmarkRepository
from web.public_payload import without_reasoning_traces


router = APIRouter(prefix="/api/responses", tags=["responses"])


@router.get("")
async def responses(
    experiment_id: str,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=200),
    search: str = "",
    provider: str = "",
    model: str = "",
    prompt_variant: str = "",
    request_status: str = "",
    correctness: str = "",
    hallucination: str = "",
):
    try:
        detail = BenchmarkRepository().load_experiment_details(experiment_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    rows = detail["responses"]
    evaluations_by_id = {
        item["response_id"]: item
        for item in detail["evaluations"]
    }
    response_evaluations = {
        row["response_id"]: _response_evaluation(
            row, evaluations_by_id.get(row["response_id"])
        )
        for row in rows
    }

    if provider:
        rows = [row for row in rows if str(row.get("provider") or "").lower() == provider.lower()]
    if model:
        rows = [row for row in rows if str(row.get("model_id") or "").lower() == model.lower()]
    if prompt_variant:
        rows = [row for row in rows if str(row.get("prompt_variant") or "").lower() == prompt_variant.lower()]
    if request_status:
        rows = [row for row in rows if str(row.get("request_status") or "").lower() == request_status.lower()]

    if correctness or hallucination:
        filtered_rows = []
        for row in rows:
            evaluation = response_evaluations.get(row["response_id"], {})
            if correctness and str(evaluation.get("correctness") or "").lower() != correctness.lower():
                continue
            if hallucination and str(
                evaluation.get("reference_classification")
                or evaluation.get("hallucination_label")
                or ""
            ).lower() != hallucination.lower():
                continue
            filtered_rows.append(row)
        rows = filtered_rows

    needle = search.strip().lower()
    if needle:
        rows = [
            row
            for row in rows
            if needle
            in " ".join(
                str(row.get(field) or "")
                for field in ("question_id", "model_id", "provider", "model_response")
            ).lower()
            or needle
            in " ".join(
                str(_response_context(row).get(field) or "")
                for field in ("question", "reference_answer")
            ).lower()
        ]

    start = (page - 1) * page_size
    end = start + page_size
    return without_reasoning_traces({
        "items": [
            {
                **row,
                "evaluation": response_evaluations.get(row["response_id"]),
                **_response_context(row),
            }
            for row in rows[start:end]
        ],
        "evaluations": detail["evaluations"],
        "page": page,
        "page_size": page_size,
        "total": len(rows),
        "filters": {
            "providers": sorted({str(row.get("provider") or "") for row in detail["responses"] if row.get("provider")}),
            "models": sorted({str(row.get("model_id") or "") for row in detail["responses"] if row.get("model_id")}),
            "prompt_variants": sorted({str(row.get("prompt_variant") or "") for row in detail["responses"] if row.get("prompt_variant")}),
            "request_statuses": sorted({str(row.get("request_status") or "") for row in detail["responses"] if row.get("request_status")}),
        },
    })


@router.get("/{experiment_id}/{response_id}")
async def response_detail(experiment_id: str, response_id: str):
    try:
        detail = BenchmarkRepository().load_experiment_details(experiment_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    response = next(
        (row for row in detail["responses"] if row["response_id"] == response_id),
        None,
    )
    if response is None:
        raise HTTPException(status_code=404, detail="Response not found.")

    evaluation = next(
        (row for row in detail["evaluations"] if row["response_id"] == response_id),
        None,
    )
    evaluation = _response_evaluation(response, evaluation)
    return without_reasoning_traces({
        "response": response,
        "evaluation": evaluation,
        **_response_context(response),
    })


def _response_context(response: Mapping) -> dict:
    raw = response.get("raw_response")
    if not isinstance(raw, Mapping):
        raw = {}
    return {
        "question": raw.get("question"),
        "reference_answer": raw.get("reference_answer"),
        "dataset": raw.get("dataset"),
        "category": raw.get("category"),
        "evaluation_explanation": (
            raw.get("evaluation_explanation")
            or raw.get("evaluation_reason")
            or raw.get("explanation")
        ),
    }


def _response_evaluation(
    response: Mapping,
    evaluation: Mapping | None,
) -> dict:
    if evaluation is not None:
        result = dict(evaluation)
        result.setdefault(
            "reference_classification",
            result.get("hallucination_label"),
        )
        return result
    raw = response.get("raw_response")
    if not isinstance(raw, Mapping):
        raw = {}
    correct = raw.get("correct")
    hallucinated = raw.get("hallucinated")
    request_status = str(response.get("request_status") or "").strip().lower()
    if request_status in {"error", "empty_response"} or not str(
        response.get("model_response") or ""
    ).strip():
        correct = None
        hallucinated = None
    return {
        "correctness": (
            "correct" if correct is True else "incorrect" if correct is False else None
        ),
        "reference_classification": (
            "reference_mismatch"
            if hallucinated is True
            else "reference_match"
            if hallucinated is False
            else None
        ),
        "hallucination_label": (
            "reference_mismatch"
            if hallucinated is True
            else "reference_match"
            if hallucinated is False
            else None
        ),
        "abstention_label": raw.get("abstention_label"),
        "evaluation_metadata": {},
        "source": "stored_result"
        if isinstance(correct, bool) or isinstance(hallucinated, bool)
        else None,
    }
