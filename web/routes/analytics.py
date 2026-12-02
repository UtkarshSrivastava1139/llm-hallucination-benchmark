from fastapi import APIRouter, HTTPException, Query

from web.services.analytics_service import AnalyticsService, summarize_responses
from web.services.dashboard_service import DashboardService
from web.public_payload import without_reasoning_traces


router = APIRouter(prefix="/api", tags=["analytics"])


@router.get("/dashboard")
async def dashboard():
    return DashboardService().get_dashboard()


@router.get("/analytics/comparison")
async def comparison(
    experiment_id: str | None = None,
    experiment_ids: list[str] = Query(default=[]),
    dataset: str | None = None,
    model_experiment: list[str] = Query(default=[]),
    provider: list[str] = Query(default=[]),
    model: list[str] = Query(default=[]),
    prompt_variant: str | None = None,
):
    service = AnalyticsService()
    run_ids = list(dict.fromkeys(experiment_ids))
    if len(run_ids) == 1 and "," in run_ids[0] and not model_experiment:
        legacy_ids = [item.strip() for item in run_ids[0].split(",") if item.strip()]
        experiments = []
        for selected_id in legacy_ids[:4]:
            try:
                experiments.append(
                    service.repository.load_experiment_details(selected_id)
                )
            except ValueError:
                continue
        return without_reasoning_traces({"experiments": experiments})
    if not run_ids and experiment_id:
        run_ids = [experiment_id]
    if not run_ids:
        return {
            "experiments": [],
            "datasets": [],
            "prompt_variants": [],
            "model_options": [],
            "models": [],
            "questions": [],
        }
    if not model_experiment and provider and model:
        model_experiment = [run_ids[0]] * len(provider)
    if len(provider) != len(model) or len(model_experiment) != len(provider):
        raise HTTPException(
            status_code=422,
            detail="Each selected model must include its experiment, provider, and model ID.",
        )
    if len(provider) > 4:
        raise HTTPException(
            status_code=422,
            detail="At most four models can be compared.",
        )
    try:
        return without_reasoning_traces(service.get_comparison(
            experiment_id=experiment_id,
            experiment_ids=run_ids,
            dataset=dataset,
            providers=provider,
            models=model,
            model_experiment_ids=model_experiment,
            prompt_variant=prompt_variant,
        ))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/analytics/trends")
async def trends(limit: int = 50):
    service = AnalyticsService()
    experiments = service.repository.list_experiments(
        limit=max(1, min(limit, 200))
    )
    items = []
    for experiment in reversed(experiments):
        try:
            detail = service.repository.load_experiment_details(
                experiment["experiment_id"]
            )
        except ValueError:
            continue
        evaluations = service._evaluation_map(detail)
        metrics = summarize_responses(detail["responses"], evaluations)
        items.append({
            "experiment_id": experiment["experiment_id"],
            "name": experiment["name"],
            "status": experiment["status"],
            "created_at": experiment["created_at"],
            "accuracy": metrics["accuracy"]["value"],
            "accuracy_numerator": metrics["accuracy"]["correct"],
            "accuracy_denominator": metrics["accuracy"]["denominator"],
            "attempted_accuracy": metrics["attempted_accuracy"]["value"],
            "reference_mismatch": metrics["reference_mismatch_rate"]["value"],
            "reference_mismatch_numerator": metrics[
                "reference_mismatch_rate"
            ]["reference_mismatches"],
            "reference_mismatch_denominator": metrics[
                "reference_mismatch_rate"
            ]["denominator"],
            "hallucination": None,
            "consistency": metrics["consistency"]["value"],
            "latency": metrics["latency"]["mean"],
            "response_count": len(detail["responses"]),
        })
    return {"trends": items}


@router.get("/analytics/datasets")
async def dataset_analytics():
    return {"datasets": AnalyticsService().get_dataset_analytics()}


@router.get("/analytics/hallucinations")
async def hallucination_analytics(experiment_id: str = ""):
    try:
        return without_reasoning_traces(
            AnalyticsService().get_hallucination_findings(experiment_id or None)
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
