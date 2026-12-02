from fastapi import APIRouter, BackgroundTasks, HTTPException, Query
from pydantic import BaseModel, Field
from datetime import datetime, timezone
from pathlib import Path
import json
import uuid
import hashlib

from datasets.loaders import load_unified_dataset, sample_dataset
from web.services.experiment_service import ExperimentService


router = APIRouter(prefix="/api/experiments", tags=["experiments"])

ACTIVE_RUNS: set[str] = set()
ACTIVE_CONFIGS: dict[str, str] = {}
ACTIVE_PROGRESS: dict[str, int] = {}
STOP_REQUESTED: set[str] = set()
DATASET_PATH = Path(__file__).resolve().parents[2] / "dataset" / "unified_questions.csv"


class ModelSelection(BaseModel):
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)


class ExperimentCreate(BaseModel):
    name: str = Field(default="LLMTrust benchmark", min_length=1)
    models: list[ModelSelection] = Field(min_length=1, max_length=4)
    datasets: list[str] = Field(default_factory=list)
    sample_size: int | None = Field(default=None, ge=1)
    seed: int = 42
    category: str | None = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=32768)
    repetitions: int = Field(default=1, ge=1, le=10)
    prompt_variant: str = "direct"
    prompt_variants: list[str] = Field(default_factory=list)
    split: str | None = None
    system_instruction: str | None = None
    provider_params: dict = Field(default_factory=dict)
    timeout_seconds: float = Field(default=60.0, ge=1.0, le=600.0)
    max_retries: int = Field(default=2, ge=0, le=10)
    use_cache: bool = True
    allow_paid: bool = False
    max_concurrency: int = Field(default=4, ge=1, le=16)
    per_provider_concurrency: int = Field(default=2, ge=1, le=16)
    provider_rpm_limits: dict[str, int] = Field(default_factory=dict)
    model_rpm_limits: dict[str, int] = Field(default_factory=dict)


def _planned_response_count(configuration: dict) -> int:
    frame = load_unified_dataset(DATASET_PATH)
    questions = sample_dataset(
        frame,
        limit=configuration.get("sample_size"),
        seed=configuration.get("seed", 42),
        datasets=configuration.get("datasets"),
        category=configuration.get("category"),
        split=configuration.get("split"),
    )
    models = set()
    for model in configuration.get("models") or []:
        if isinstance(model, dict):
            provider = model.get("provider") or configuration.get("provider")
            model_id = model.get("model") or model.get("model_id")
        elif isinstance(model, str):
            provider = configuration.get("provider")
            model_id = model
        else:
            continue
        if provider and model_id:
            models.add((str(provider).strip().lower(), str(model_id).strip()))
    if not models and configuration.get("provider"):
        model_id = configuration.get("model") or configuration.get("model_id")
        if model_id:
            models.add((str(configuration["provider"]).strip().lower(), str(model_id).strip()))
    variants = configuration.get("prompt_variants") or [
        configuration.get("prompt_variant") or "direct"
    ]
    return len(questions) * len(models) * len(set(variants)) * int(
        configuration.get("repetitions", 1)
    )


def _execute_experiment(experiment_id: str, payload: dict) -> None:
    from experiments.run_benchmark import ExperimentCancelledError, run_benchmark
    from experiments.config import ExperimentConfig
    from storage.repositories import BenchmarkRepository

    repository = BenchmarkRepository()
    if experiment_id in ACTIVE_RUNS:
        return
    if experiment_id in STOP_REQUESTED:
        STOP_REQUESTED.discard(experiment_id)
        repository.save_experiment(
            experiment_id,
            name=payload["name"],
            configuration=payload,
            status="stopped",
        )
        return
    ACTIVE_RUNS.add(experiment_id)
    repository.save_experiment(
        experiment_id,
        name=payload["name"],
        configuration=payload,
        status="running",
    )

    try:
        dataset = ",".join(payload["datasets"]) if payload["datasets"] else None
        variants = payload.get("prompt_variants") or [payload.get("prompt_variant") or "direct"]
        if any(variant not in {"direct", "rephrased", "neutral", "cautious", "leading"} for variant in variants):
            raise ValueError("Unsupported prompt variant.")
        config = ExperimentConfig(
            experiment_id=experiment_id,
            name=payload["name"],
            models=payload.get("models") or [],
            datasets=payload.get("datasets") or [],
            sample_size=payload.get("sample_size"),
            seed=payload.get("seed", 42),
            category=payload.get("category"),
            split=payload.get("split"),
            temperature=payload.get("temperature", 0.0),
            max_tokens=payload.get("max_tokens", 512),
            repetitions=payload.get("repetitions", 1),
            prompt_variant=payload.get("prompt_variant") or "direct",
            prompt_variants=variants,
            system_instruction=payload.get("system_instruction"),
            provider_params=payload.get("provider_params") or {},
            timeout_seconds=payload.get("timeout_seconds", 60.0),
            max_retries=payload.get("max_retries", 2),
            use_cache=payload.get("use_cache", True),
            allow_paid=payload.get("allow_paid", False),
            max_concurrency=payload.get("max_concurrency", 4),
            per_provider_concurrency=payload.get("per_provider_concurrency", 2),
            provider_rpm_limits=payload.get("provider_rpm_limits") or {},
            model_rpm_limits=payload.get("model_rpm_limits") or {},
        )
        run_result = run_benchmark(
            config=config,
            db_path="results/benchmark.db",
            output_dir="results/experiments",
            checkpoint_dir="results/checkpoints",
            should_stop=lambda: experiment_id in STOP_REQUESTED,
        )
        repository.save_experiment(
            experiment_id,
            name=payload["name"],
            configuration=payload,
            status=(
                "completed_with_errors"
                if run_result.get("errors", 0)
                else "completed"
            ),
        )
    except ExperimentCancelledError:
        try:
            repository.recalculate_experiment_metrics(experiment_id)
        except Exception:
            pass
        repository.save_experiment(
            experiment_id,
            name=payload["name"],
            configuration=payload,
            status="stopped",
        )
    except Exception as exc:
        repository.save_experiment(
            experiment_id,
            name=payload["name"],
            configuration={
                **payload,
                "error": str(exc),
            },
            status="failed",
        )
    finally:
        ACTIVE_RUNS.discard(experiment_id)
        STOP_REQUESTED.discard(experiment_id)
        ACTIVE_CONFIGS.pop(experiment_id, None)
        ACTIVE_PROGRESS.pop(experiment_id, None)


@router.post("", status_code=202)
async def create_experiment(payload: ExperimentCreate, background_tasks: BackgroundTasks):
    experiment_id = uuid.uuid4().hex
    data = payload.model_dump()
    data["models"] = [model.model_dump() for model in payload.models]
    if data["prompt_variant"] not in {"direct", "rephrased", "neutral", "cautious", "leading"}:
        raise HTTPException(status_code=422, detail="Unsupported prompt variant.")
    if data["split"] not in {None, "dev", "eval"}:
        raise HTTPException(status_code=422, detail="Split must be 'dev' or 'eval'.")
    try:
        data["planned_responses"] = _planned_response_count(data)
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to estimate experiment size: {exc}",
        ) from exc
    canonical = json.dumps(data, sort_keys=True, ensure_ascii=False)
    signature = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if signature in ACTIVE_CONFIGS.values():
        raise HTTPException(
            status_code=409,
            detail="An identical experiment is already running.",
        )

    ACTIVE_CONFIGS[experiment_id] = signature
    ACTIVE_PROGRESS[experiment_id] = data["planned_responses"]
    background_tasks.add_task(_execute_experiment, experiment_id, data)
    return {
        "experiment_id": experiment_id,
        "status": "running",
        "message": "Experiment accepted.",
        "planned_responses": data["planned_responses"],
    }


@router.get("")
async def list_experiments(
    status: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    search: str = "",
    limit: int | None = Query(default=None, ge=1, le=1000),
):
    experiments = ExperimentService().list(
        status=status,
        provider=provider,
        model=model,
        limit=limit,
    )
    needle = search.strip().casefold()
    if needle:
        experiments = [
            item
            for item in experiments
            if needle
            in " ".join(
                [
                    str(item.get("experiment_id") or ""),
                    str(item.get("name") or ""),
                    *[
                        str(value or "")
                        for selected_model in item.get("models", [])
                        for value in (
                            selected_model.get("provider"),
                            selected_model.get("model_id"),
                        )
                    ],
                ]
            ).casefold()
        ]
    return {
        "experiments": experiments
    }


@router.get("/{experiment_id}")
async def experiment_detail(experiment_id: str):
    try:
        return ExperimentService().get(experiment_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{experiment_id}/progress")
async def experiment_progress(experiment_id: str):
    try:
        detail = ExperimentService().get(experiment_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    experiment = detail["experiment"]
    configuration = experiment.get("configuration") or {}
    planned_responses = ACTIVE_PROGRESS.get(experiment_id)
    if planned_responses is None:
        planned_responses = configuration.get("planned_responses")
    if planned_responses is None and experiment["status"] == "running":
        try:
            planned_responses = _planned_response_count(configuration)
        except (OSError, ValueError) as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Unable to estimate experiment progress: {exc}",
            ) from exc
        ACTIVE_PROGRESS[experiment_id] = planned_responses
    return {
        "experiment_id": experiment_id,
        "name": experiment["name"],
        "status": experiment["status"],
        "active": experiment_id in ACTIVE_RUNS,
        "stopping": experiment_id in STOP_REQUESTED,
        "completed_at": experiment["completed_at"],
        "responses": len(detail["responses"]),
        "planned_responses": planned_responses,
        "evaluations": len(detail["evaluations"]),
        "metrics": len(detail["metrics"]),
    }


@router.post("/{experiment_id}/stop")
async def stop_experiment(experiment_id: str):
    from storage.repositories import BenchmarkRepository

    try:
        detail = ExperimentService().get(experiment_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    experiment = detail["experiment"]
    if experiment_id in ACTIVE_RUNS:
        STOP_REQUESTED.add(experiment_id)
        return {
            "experiment_id": experiment_id,
            "status": "stopping",
            "message": "Stop requested. Experiment will halt after the current request finishes.",
        }

    if experiment["status"] == "running":
        repository = BenchmarkRepository()
        if detail["responses"]:
            try:
                repository.recalculate_experiment_metrics(experiment_id)
            except Exception:
                pass
        repository.save_experiment(
            experiment_id,
            name=experiment.get("name"),
            configuration=experiment.get("configuration") or {},
            status="stopped",
        )
        return {
            "experiment_id": experiment_id,
            "status": "stopped",
            "message": "Orphaned running experiment marked as stopped.",
        }

    return {
        "experiment_id": experiment_id,
        "status": experiment["status"],
        "message": f"Experiment is already {experiment['status']}.",
    }


@router.post("/{experiment_id}/resume", status_code=202)
async def resume_experiment(
    experiment_id: str,
    background_tasks: BackgroundTasks,
):
    try:
        detail = ExperimentService().get(experiment_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    configuration = detail["experiment"].get("configuration") or {}
    if experiment_id in ACTIVE_RUNS:
        return {
            "experiment_id": experiment_id,
            "status": "running",
            "message": "Experiment is already active.",
        }
    planned_responses = configuration.get("planned_responses")
    if planned_responses is None:
        try:
            planned_responses = _planned_response_count(configuration)
        except (OSError, ValueError) as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Unable to estimate experiment progress: {exc}",
            ) from exc
        configuration["planned_responses"] = planned_responses
    ACTIVE_PROGRESS[experiment_id] = planned_responses
    background_tasks.add_task(_execute_experiment, experiment_id, configuration)
    return {
        "experiment_id": experiment_id,
        "status": "running",
        "message": "Experiment resume accepted.",
        "planned_responses": planned_responses,
    }
