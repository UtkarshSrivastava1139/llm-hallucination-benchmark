
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Optional

from google import genai
from openai import APIConnectionError, APITimeoutError, OpenAI

from providers.config import get_provider_config
from providers.eligibility import classify_model_eligibility, utc_now

try:
    import httpx2 as _httpx
except ImportError:  # pragma: no cover
    try:
        import httpx as _httpx  # type: ignore[no-redef]
    except ImportError:  # pragma: no cover
        _httpx = None  # type: ignore[assignment]

_HTTPX_ERRORS: tuple[type[BaseException], ...] = (
    (_httpx.TransportError, _httpx.TimeoutException)
    if _httpx is not None
    and hasattr(_httpx, "TransportError")
    and hasattr(_httpx, "TimeoutException")
    else ()
)

NON_TEXT_ID_KEYWORDS = (
    "image",
    "nano-banana",
    "audio",
    "tts",
    "whisper",
    "orpheus",
    "lyria",
    "voxtral",
    "embed",
    "embedding",
    "embedqa",
    "nemoretriever",
    "nvclip",
    "clip",
    "guard",
    "safeguard",
    "nemoguard",
    "safety-guard",
    "content-safety",
    "moderation",
    "gliner2-pii",
    "video-detector",
)

_TOKEN_ONLY_KEYWORDS = {
    "image",
    "audio",
    "tts",
    "whisper",
    "orpheus",
    "lyria",
    "voxtral",
    "embed",
    "embedding",
    "embedqa",
    "nemoretriever",
    "nvclip",
    "clip",
    "guard",
    "safeguard",
    "nemoguard",
    "moderation",
}

_PHRASE_KEYWORDS = (
    "nano-banana",
    "safety-guard",
    "content-safety",
    "gliner2-pii",
    "video-detector",
)


def is_text_generation_model(
    model_id: str,
    *,
    input_modalities: Optional[Iterable[str]] = None,
    output_modalities: Optional[Iterable[str]] = None,
    supported_actions: Optional[Iterable[str]] = None,
    exclude_batch: bool = True,
) -> bool:
    if not model_id:
        return False

    lower_id = model_id.lower().strip()
    if exclude_batch and ":batch" in lower_id:
        return False

    if output_modalities is not None:
        out_mods = {str(m).lower() for m in output_modalities if m}
        if out_mods:
            if "text" not in out_mods:
                return False
            if out_mods & {"audio", "image", "video"}:
                return False

    if supported_actions is not None:
        actions = {str(a).lower() for a in supported_actions if a}
        if actions and "generatecontent" not in actions:
            return False

    for phrase in _PHRASE_KEYWORDS:
        if phrase in lower_id:
            return False

    tokens = {tok for tok in re.split(r"[/\-_:.]+", lower_id) if tok}
    if tokens & _TOKEN_ONLY_KEYWORDS:
        return False

    return True


def filter_text_models(
    models: list[dict[str, Any]],
    exclude_batch: bool = True,
) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for entry in models:
        model_id = str(entry.get("model_id", ""))
        if is_text_generation_model(
            model_id,
            input_modalities=entry.get("input_modalities"),
            output_modalities=entry.get("output_modalities"),
            supported_actions=entry.get("supported_actions"),
            exclude_batch=exclude_batch,
        ):
            filtered.append(entry)
    return filtered


def discover_openai_compatible(
    provider_name: str,
    timeout: float = 15.0,
) -> list[dict[str, Any]]:
    config = get_provider_config(provider_name)
    requires_api_key = bool(config.get("requires_api_key", True))
    api_key = config.get("api_key")

    if requires_api_key and not api_key:
        raise ValueError(f"Missing API key for {provider_name}")

    effective_key = api_key if api_key else ("ollama" if not requires_api_key else "")
    client = OpenAI(
        api_key=effective_key,
        base_url=config.get("base_url"),
        timeout=timeout,
        max_retries=0,
    )

    response = client.models.list()
    timestamp = utc_now()
    return [
        {
            "provider": provider_name,
            "model_id": model.id,
            "discovered_at": timestamp,
        }
        for model in getattr(response, "data", []) or []
    ]


def discover_ollama(timeout: float = 3.0) -> list[dict[str, Any]]:
    try:
        return discover_openai_compatible("ollama", timeout=timeout)
    except (
        APIConnectionError,
        APITimeoutError,
        ConnectionError,
        TimeoutError,
        OSError,
        *_HTTPX_ERRORS,
    ) as error:
        print(f"Ollama discovery skipped (offline/unreachable): {error}")
        return []


def discover_gemini() -> list[dict[str, Any]]:
    config = get_provider_config("gemini")
    if not config.get("api_key"):
        raise ValueError("Missing API key for gemini")

    client = genai.Client(api_key=config["api_key"])
    models = client.models.list()
    timestamp = utc_now()

    return [
        {
            "provider": "gemini",
            "model_id": model.name,
            "display_name": getattr(model, "display_name", None),
            "supported_actions": list(getattr(model, "supported_actions", None) or []),
            "discovered_at": timestamp,
        }
        for model in models
    ]


def discover_all_models(output_dir: str | Path = "results") -> list[dict[str, Any]]:
    raw_discovered: list[dict[str, Any]] = []

    for provider in ["openrouter", "nvidia", "groq"]:
        print(f"\nDiscovering {provider}...")
        try:
            models = discover_openai_compatible(provider)
            raw_discovered.extend(models)
            print(f"Found {len(models)} models.")
        except Exception as error:
            print(f"Discovery failed: {error}")

    print("\nDiscovering Gemini...")
    try:
        models = discover_gemini()
        raw_discovered.extend(models)
        print(f"Found {len(models)} models.")
    except Exception as error:
        print(f"Discovery failed: {error}")

    print("\nDiscovering Ollama...")
    try:
        ollama_models = discover_ollama()
        raw_discovered.extend(ollama_models)
        print(f"Found {len(ollama_models)} models.")
    except Exception as error:
        print(f"Ollama discovery failed: {error}")

    filtered = filter_text_models(raw_discovered)
    catalog_timestamp = utc_now()

    enriched_filtered: list[dict[str, Any]] = []
    for item in filtered:
        entry = dict(item)
        entry.setdefault("discovered_at", catalog_timestamp)
        eligibility = classify_model_eligibility(
            entry["provider"],
            entry["model_id"],
            allow_paid=True,
        )
        entry["eligibility_status"] = eligibility.status
        enriched_filtered.append(entry)

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    discovered_path = out_root / "discovered_models.json"
    discovered_path.write_text(json.dumps(enriched_filtered, indent=4), encoding="utf-8")

    provider_counts = dict(Counter(item["provider"] for item in enriched_filtered))
    eligibility_counts = dict(
        Counter(item["eligibility_status"] for item in enriched_filtered)
    )
    catalog_envelope = {
        "discovered_at": catalog_timestamp,
        "total_raw": len(raw_discovered),
        "total_filtered": len(enriched_filtered),
        "excluded_count": len(raw_discovered) - len(enriched_filtered),
        "providers": provider_counts,
        "eligibility_summary": eligibility_counts,
        "models": enriched_filtered,
    }
    catalog_path = out_root / "model_catalog.json"
    catalog_path.write_text(json.dumps(catalog_envelope, indent=4), encoding="utf-8")

    print("\n===== DISCOVERY SUMMARY =====")
    print("Total raw models discovered:", len(raw_discovered))
    print("Total filtered text models:", len(enriched_filtered))
    print("Saved list to:", discovered_path)
    print("Saved catalog to:", catalog_path)

    return enriched_filtered


if __name__ == "__main__":
    discover_all_models()
