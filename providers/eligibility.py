import json
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from providers.base import ProviderError

ELIGIBILITY_STATUSES = (
    "explicitly_free",
    "free_tier",
    "free_but_rate_limited",
    "paid",
    "unknown",
    "temporarily_unavailable",
)

FREE_ALLOWED_STATUSES = {
    "explicitly_free",
    "free_tier",
    "free_but_rate_limited",
}

KNOWN_NVIDIA_FREE_MODELS = {
    "bigcode/starcoder2-15b",
    "google/gemma-3-4b-it",
    "google/gemma-3-12b-it",
    "google/gemma-4-31b-it",
    "meta/muse-glimmer-30b",
    "minimaxai/minimax-m3.1-flash",
    "mistralai/mistral-large-4-1t-a52b",
    "moonshotai/kimi-k3.1-pro",
    "nvidia/cosmos-reason2-8b",
    "nvidia/ising-calibration-1.5-31b",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
    "nvidia/nemotron-3-ultra-550b-a55b",
    "nvidia/nemotron-3.5-bolt-e4b",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nvidia/riva-translate-4b-instruct-v2",
    "poolside/laguna-xs-2.1",
    "stepfun-ai/step-5-preview",
    "z-ai/glm-5.3-flash",
}

KNOWN_GEMINI_FREE_MODELS = {
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-pro",
    "gemma-4-26b-a4b-it",
    "gemma-4-31b-it",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-omni-flash-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gemini-4-argon",
    "gemini-4-carbon",
    "gemini-4-hydrogen",
    "gemini-4-neon",
}

KNOWN_GROQ_FREE_MODELS = {
    "allam-2-7b",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
}


@dataclass
class ModelEligibility:
    provider: str
    model_id: str
    status: str
    verified_at: str
    evidence: str
    estimated_cost: Optional[float] = None
    access_test: str = "not_tested"
    allowed: bool = True
    block_reason: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_openrouter_catalog_index(catalog_path: str | Path) -> dict[str, dict[str, Any]]:
    path = Path(catalog_path)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}

    entries = data.get("models", []) if isinstance(data, dict) else data
    if not isinstance(entries, list):
        return {}

    index: dict[str, dict[str, Any]] = {}
    for item in entries:
        if isinstance(item, dict) and item.get("model_id"):
            index[str(item["model_id"])] = item
    return index


def _load_eligibility_override(
    provider: str,
    model_id: str,
    eligibility_path: Optional[str | Path],
) -> Optional[dict[str, Any]]:
    if not eligibility_path:
        return None
    path = Path(eligibility_path)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    models = payload.get("models", []) if isinstance(payload, dict) else payload
    if not isinstance(models, list):
        return None

    norm_target = model_id.removeprefix("models/") if provider == "gemini" else model_id
    for entry in models:
        if not isinstance(entry, dict):
            continue
        if str(entry.get("provider", "")).strip().lower() != provider:
            continue
        entry_id = str(entry.get("model_id", ""))
        norm_entry = entry_id.removeprefix("models/") if provider == "gemini" else entry_id
        if entry_id == model_id or norm_entry == norm_target:
            return entry
    return None


def classify_model_eligibility(
    provider: str,
    model_id: str,
    allow_paid: bool = False,
    catalog_path: str | Path = "results/openrouter_catalog.json",
    eligibility_path: Optional[str | Path] = None,
) -> ModelEligibility:
    norm_provider = provider.strip().lower() if isinstance(provider, str) else str(provider).lower()
    raw_model_id = (model_id or "").strip()
    verified_at = utc_now()
    access_test = "not_tested"

    override = _load_eligibility_override(norm_provider, raw_model_id, eligibility_path)
    if override and override.get("access_test"):
        access_test = str(override["access_test"])

    if override and override.get("status") == "temporarily_unavailable":
        status = "temporarily_unavailable"
        evidence = str(
            override.get("evidence")
            or f"Model '{norm_provider}/{raw_model_id}' recorded as temporarily unavailable."
        )
        estimated_cost = override.get("estimated_cost")
    elif norm_provider == "ollama":
        status = "explicitly_free"
        estimated_cost = 0.0
        evidence = "Local Ollama provider (OLLAMA_BASE_URL; zero API cost)"
    elif norm_provider == "openrouter":
        if raw_model_id.endswith(":free") or raw_model_id == "openrouter/free":
            status = "explicitly_free"
            estimated_cost = 0.0
            evidence = "OpenRouter explicit :free model variant"
        else:
            catalog_index = _load_openrouter_catalog_index(catalog_path)
            catalog_entry = catalog_index.get(raw_model_id)
            if catalog_entry:
                pricing_status = catalog_entry.get("pricing_status")
                if pricing_status == "free_variant":
                    status = "explicitly_free"
                    estimated_cost = 0.0
                    evidence = "OpenRouter catalog pricing_status='free_variant'"
                elif pricing_status == "zero_price_check_account_requirements":
                    status = "free_tier"
                    estimated_cost = 0.0
                    evidence = (
                        "OpenRouter catalog zero prompt/completion pricing "
                        "(check account requirements)"
                    )
                elif pricing_status == "paid":
                    status = "paid"
                    estimated_cost = None
                    prompt_p = catalog_entry.get("prompt_price")
                    comp_p = catalog_entry.get("completion_price")
                    evidence = (
                        f"OpenRouter catalog pricing_status='paid' "
                        f"(prompt={prompt_p}, completion={comp_p})"
                    )
                else:
                    status = "unknown"
                    estimated_cost = None
                    evidence = f"OpenRouter catalog pricing_status='{pricing_status}'"
            else:
                status = "unknown"
                estimated_cost = None
                evidence = "No matching OpenRouter catalog pricing metadata found"
    elif norm_provider == "nvidia":
        if raw_model_id in KNOWN_NVIDIA_FREE_MODELS:
            status = "free_tier"
            estimated_cost = 0.0
            evidence = "NVIDIA NIM developer free-tier hosted inference"
        else:
            status = "unknown"
            estimated_cost = None
            evidence = "Unverified NVIDIA NIM model eligibility"
    elif norm_provider == "gemini":
        norm_id = raw_model_id.removeprefix("models/")
        if norm_id in KNOWN_GEMINI_FREE_MODELS:
            status = "free_but_rate_limited"
            estimated_cost = 0.0
            evidence = "Gemini API free tier with RPM/RPD rate limits"
        else:
            status = "unknown"
            estimated_cost = None
            evidence = "Unverified Gemini model eligibility"
    elif norm_provider == "groq":
        if raw_model_id in KNOWN_GROQ_FREE_MODELS:
            status = "free_but_rate_limited"
            estimated_cost = 0.0
            evidence = "Groq developer free tier (rate-limited; verify quotas before scaling)"
        else:
            status = "unknown"
            estimated_cost = None
            evidence = "Unverified Groq model eligibility"
    else:
        status = "unknown"
        estimated_cost = None
        evidence = f"Unknown provider '{norm_provider}'"

    is_allowed = (status in FREE_ALLOWED_STATUSES) or (
        allow_paid and status in {"paid", "unknown"}
    )
    block_reason = None
    if not is_allowed:
        block_reason = (
            f"Model '{norm_provider}/{raw_model_id}' has eligibility status '{status}'; "
            "pass allow_paid=True to permit non-free or unverified inference."
        )

    return ModelEligibility(
        provider=norm_provider,
        model_id=raw_model_id,
        status=status,
        verified_at=verified_at,
        evidence=evidence,
        estimated_cost=estimated_cost,
        access_test=access_test,
        allowed=is_allowed,
        block_reason=block_reason,
    )


def check_model_eligibility(
    provider: str,
    model_id: str,
    allow_paid: bool = False,
    catalog_path: str | Path = "results/openrouter_catalog.json",
    eligibility_path: Optional[str | Path] = None,
) -> ModelEligibility:
    eligibility = classify_model_eligibility(
        provider=provider,
        model_id=model_id,
        allow_paid=allow_paid,
        catalog_path=catalog_path,
        eligibility_path=eligibility_path,
    )
    if not eligibility.allowed:
        raise ProviderError(
            message=eligibility.block_reason
            or f"Model '{provider}/{model_id}' is blocked by free-inference policy.",
            category="permanent",
            retryable=False,
        )
    return eligibility


def save_eligibility_results(
    records: Iterable[ModelEligibility | dict[str, Any]],
    output_path: str | Path = "results/model_eligibility.json",
) -> Path:
    serialized: list[dict[str, Any]] = []
    for item in records:
        if isinstance(item, ModelEligibility):
            serialized.append(item.to_dict())
        elif isinstance(item, dict):
            serialized.append(dict(item))
        else:
            raise TypeError(f"Unsupported eligibility record type: {type(item)!r}")

    status_counts = dict(Counter(item.get("status", "unknown") for item in serialized))
    provider_counts = dict(Counter(item.get("provider", "unknown") for item in serialized))

    payload = {
        "generated_at": utc_now(),
        "total_models": len(serialized),
        "summary": {
            "by_status": status_counts,
            "by_provider": provider_counts,
        },
        "models": serialized,
    }

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=4), encoding="utf-8")
    return path


def load_eligibility_results(
    output_path: str | Path = "results/model_eligibility.json",
) -> dict[str, Any]:
    path = Path(output_path)
    if not path.exists():
        return {"generated_at": None, "total_models": 0, "summary": {}, "models": []}
    return json.loads(path.read_text(encoding="utf-8"))


def explicit_free(model_id: str, provider: str) -> ModelEligibility:
    is_free = model_id.endswith(":free")
    return ModelEligibility(
        provider=provider,
        model_id=model_id,
        status="explicitly_free" if is_free else "unknown",
        verified_at=utc_now(),
        evidence=(
            "Model identifier ends in :free"
            if is_free
            else "No eligibility evidence"
        ),
        estimated_cost=0.0 if is_free else None,
        allowed=is_free,
        block_reason=None if is_free else "Model identifier does not end in :free",
    )
