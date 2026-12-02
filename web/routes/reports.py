import csv
import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response

from reporting.report_generator import generate_report
from storage.repositories import BenchmarkRepository
from web.public_payload import without_reasoning_traces


router = APIRouter(prefix="/api/reports", tags=["reports"])
PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SAFE_EXPERIMENT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


def _validate_experiment_id(experiment_id: str) -> None:
    if not _SAFE_EXPERIMENT_ID.fullmatch(experiment_id):
        raise HTTPException(status_code=422, detail="Invalid experiment identifier.")


def _report_metadata(experiment: dict, detail: dict | None = None) -> dict:
    configuration = experiment.get("configuration") or {}
    models = experiment.get("models") or []
    response_count = experiment.get("response_count", 0)
    evaluation_count = experiment.get("evaluation_count", 0)
    metric_count = experiment.get("metric_count", 0)
    if detail is not None:
        models = sorted(
            {
                (response.get("provider"), response.get("model_id"))
                for response in detail["responses"]
                if response.get("provider") and response.get("model_id")
            }
        )
        models = [
            {"provider": provider, "model_id": model_id}
            for provider, model_id in models
        ]
        response_count = len(detail["responses"])
        evaluation_count = len(detail["evaluations"])
        metric_count = len(detail["metrics"])
    return {
        "experiment_id": experiment["experiment_id"],
        "name": experiment.get("name"),
        "status": experiment.get("status"),
        "created_at": experiment.get("created_at"),
        "completed_at": experiment.get("completed_at"),
        "models": models,
        "datasets": configuration.get("datasets") or [],
        "dataset_provenance": configuration.get("dataset_provenance"),
        "sample_size": configuration.get("sample_size"),
        "split": configuration.get("split"),
        "category": configuration.get("category"),
        "seed": configuration.get("seed"),
        "response_count": response_count,
        "evaluation_count": evaluation_count,
        "metric_count": metric_count,
        "download_formats": ["json", "csv", "markdown"],
    }


@router.get("")
async def reports():
    experiments = BenchmarkRepository(
        str(PROJECT_ROOT / "results" / "benchmark.db")
    ).list_experiments(limit=100)
    return {"reports": [_report_metadata(item) for item in experiments]}


@router.get("/{experiment_id}/json")
async def report_json(experiment_id: str):
    _validate_experiment_id(experiment_id)
    try:
        detail = BenchmarkRepository(
            str(PROJECT_ROOT / "results" / "benchmark.db")
        ).load_experiment_details(experiment_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    public_detail = without_reasoning_traces(detail)
    return Response(
        content=json.dumps(
            {
                "metadata": {
                    **_report_metadata(public_detail["experiment"], public_detail),
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                },
                **public_detail,
            },
            ensure_ascii=False,
            indent=2,
        ),
        media_type="application/json",
        headers={
            "Content-Disposition": f'attachment; filename="{experiment_id}.json"'
        },
    )


@router.get("/{experiment_id}/csv")
async def report_csv(experiment_id: str):
    _validate_experiment_id(experiment_id)
    try:
        detail = BenchmarkRepository(
            str(PROJECT_ROOT / "results" / "benchmark.db")
        ).load_experiment_details(experiment_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    fieldnames = [
        "response_id",
        "experiment_id",
        "provider",
        "model_id",
        "question_id",
        "prompt_variant",
        "repetition",
        "model_response",
        "token_usage",
        "latency_seconds",
        "finish_reason",
        "request_status",
        "error_details",
        "raw_response",
        "correctness",
        "reference_classification",
        "abstention_label",
        "evaluator",
        "evaluation_metadata",
    ]
    evaluations_by_id = {
        item["response_id"]: item for item in detail["evaluations"]
    }
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for response in detail["responses"]:
        evaluation = evaluations_by_id.get(response["response_id"], {})
        row = {field: response.get(field) for field in fieldnames}
        row.update(
            {
                "token_usage": json.dumps(response.get("token_usage"), ensure_ascii=False),
                "raw_response": json.dumps(
                    without_reasoning_traces(response.get("raw_response")),
                    ensure_ascii=False,
                ),
                "correctness": evaluation.get("correctness"),
                "reference_classification": evaluation.get(
                    "reference_classification",
                    evaluation.get("hallucination_label"),
                ),
                "abstention_label": evaluation.get("abstention_label"),
                "evaluator": evaluation.get("evaluator"),
                "evaluation_metadata": json.dumps(
                    evaluation.get("evaluation_metadata"), ensure_ascii=False
                ),
            }
        )
        writer.writerow(row)

    return Response(
        content="\ufeff" + output.getvalue(),
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="{experiment_id}.csv"'
        },
    )


@router.post("/{experiment_id}/generate")
async def generate_experiment_report(experiment_id: str):
    _validate_experiment_id(experiment_id)
    try:
        result = generate_report(
            [experiment_id],
            output_dir=PROJECT_ROOT / "results" / "reports",
            db_path=PROJECT_ROOT / "results" / "benchmark.db",
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return result


@router.get("/{experiment_id}/markdown")
async def report_markdown(experiment_id: str):
    _validate_experiment_id(experiment_id)
    try:
        result = generate_report(
            [experiment_id],
            output_dir=PROJECT_ROOT / "results" / "reports",
            db_path=PROJECT_ROOT / "results" / "benchmark.db",
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    path = Path(result["markdown"])
    return FileResponse(
        path,
        media_type="text/markdown",
        filename=f"{experiment_id}.md",
    )
