import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, HTTPException

from providers.config import PROVIDERS, get_provider_config


router = APIRouter(prefix="/api/models", tags=["models"])
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
logger = logging.getLogger(__name__)
_discovery_lock = threading.Lock()
_discovery_state: dict[str, Any] = {
    "status": "idle",
    "started_at": None,
    "completed_at": None,
    "model_count": 0,
    "message": None,
}

_CATALOG_FIELDS = (
    "provider",
    "model_id",
    "display_name",
    "discovered_at",
    "eligibility_status",
    "input_modalities",
    "output_modalities",
    "supported_actions",
)
_ELIGIBILITY_FIELDS = (
    "provider",
    "model_id",
    "status",
    "verified_at",
    "evidence",
    "estimated_cost",
    "access_test",
    "allowed",
    "block_reason",
)


def _read_json(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.exception("Could not read model data file %s", path.name)
        return None


def _catalog_payload() -> tuple[list[dict[str, Any]], str | None]:
    payload = _read_json(RESULTS_DIR / "model_catalog.json")
    if isinstance(payload, list):
        models, discovered_at = payload, None
    elif isinstance(payload, dict):
        models = payload.get("models", [])
        discovered_at = payload.get("discovered_at")
    else:
        return [], None

    if not isinstance(models, list):
        return [], None
    safe_models = [
        {key: model[key] for key in _CATALOG_FIELDS if key in model}
        for model in models
        if isinstance(model, dict)
        and model.get("provider")
        and model.get("model_id")
    ]
    return safe_models, discovered_at


@router.get("/providers")
async def providers():
    provider_status = []
    for name in PROVIDERS:
        config = get_provider_config(name)
        requires_api_key = bool(config.get("requires_api_key"))
        configured = (
            bool(str(config.get("api_key") or "").strip())
            if requires_api_key
            else bool(str(config.get("base_url") or "").strip())
        )
        provider_status.append(
            {
                "name": name,
                "requires_api_key": requires_api_key,
                "configured": configured,
            }
        )
    return {"providers": provider_status}


@router.get("/catalog")
async def catalog():
    models, discovered_at = _catalog_payload()
    return {"models": models, "discovered_at": discovered_at}


def _run_discovery() -> None:
    global _discovery_state
    try:
        from providers.discovery import discover_all_models

        models = discover_all_models(output_dir=RESULTS_DIR)
        with _discovery_lock:
            _discovery_state = {
                "status": "completed",
                "started_at": _discovery_state["started_at"],
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "model_count": len(models),
                "message": "Discovery completed.",
            }
    except (ImportError, OSError, TypeError, ValueError):
        logger.exception("Model discovery failed")
        with _discovery_lock:
            _discovery_state = {
                "status": "failed",
                "started_at": _discovery_state["started_at"],
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "model_count": 0,
                "message": "Discovery failed. Check the server logs for details.",
            }


@router.post("/discover", status_code=202)
async def discover_models(background_tasks: BackgroundTasks):
    global _discovery_state
    with _discovery_lock:
        if _discovery_state["status"] == "running":
            return dict(_discovery_state)
        _discovery_state = {
            "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "completed_at": None,
            "model_count": 0,
            "message": "Model discovery started.",
        }
    background_tasks.add_task(_run_discovery)
    return dict(_discovery_state)


@router.get("/discovery")
async def discovery_status():
    with _discovery_lock:
        return dict(_discovery_state)


@router.get("/eligibility")
async def eligibility():
    payload = _read_json(RESULTS_DIR / "model_eligibility.json")
    source = "eligibility_results"
    if isinstance(payload, dict):
        records = payload.get("models", [])
        generated_at = payload.get("generated_at")
    elif isinstance(payload, list):
        records = payload
        generated_at = None
    else:
        records = []
        generated_at = None

    if not isinstance(records, list) or not records:
        records, generated_at = _catalog_payload()
        source = "discovery_catalog"
        records = [
            {
                "provider": entry.get("provider"),
                "model_id": entry.get("model_id"),
                "status": entry.get("eligibility_status", "unknown"),
                "verified_at": entry.get("discovered_at") or generated_at,
                "evidence": "Eligibility classification recorded during model discovery.",
                "access_test": "not_tested",
            }
            for entry in records
        ]

    safe_records = [
        {key: record[key] for key in _ELIGIBILITY_FIELDS if key in record}
        for record in records
        if isinstance(record, dict)
        and record.get("provider")
        and record.get("model_id")
    ]
    return {
        "eligibility": safe_records,
        "verified": bool(safe_records),
        "source": source if safe_records else None,
        "generated_at": generated_at,
    }


@router.post("/eligibility/refresh")
async def refresh_eligibility():
    models, _ = _catalog_payload()
    if not models:
        raise HTTPException(
            status_code=409,
            detail="Discover models before refreshing eligibility.",
        )

    from providers.eligibility import classify_model_eligibility, save_eligibility_results

    records = [
        classify_model_eligibility(
            model["provider"],
            model["model_id"],
            allow_paid=True,
            catalog_path=RESULTS_DIR / "openrouter_catalog.json",
        )
        for model in models
    ]
    save_eligibility_results(
        records,
        output_path=RESULTS_DIR / "model_eligibility.json",
    )
    serialized = [record.to_dict() for record in records]
    return {
        "eligibility": [
            {key: record[key] for key in _ELIGIBILITY_FIELDS if key in record}
            for record in serialized
        ],
        "verified": bool(records),
        "source": "eligibility_results",
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
