
import json
from pathlib import Path

import requests

from providers.config import get_provider_config
from providers.discovery import is_text_generation_model
from providers.eligibility import utc_now

API_URL = "https://openrouter.ai/api/v1/models"


def get_price(pricing, field):
    value = pricing.get(field)

    if value is None:
        return None

    return float(value)


def classify_pricing(model_id, pricing):
    prompt = get_price(pricing, "prompt")
    completion = get_price(pricing, "completion")
    request = get_price(pricing, "request")

    if model_id.endswith(":free"):
        return "free_variant"

    if prompt is None or completion is None:
        return "unknown"

    if prompt == 0 and completion == 0 and request in (None, 0):
        return "zero_price_check_account_requirements"

    return "paid"


def fetch_catalog():
    api_key = get_provider_config("openrouter").get("api_key")

    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    params = {
        "output_modalities": "text",
        "endpoints": "/api/v1/chat/completions",
    }

    response = requests.get(
        API_URL,
        headers=headers,
        params=params,
        timeout=30,
    )

    response.raise_for_status()

    return response.json()["data"]


def build_catalog():
    raw_models = fetch_catalog()
    catalog = []
    timestamp = utc_now()

    for model in raw_models:
        architecture = model.get("architecture") or {}
        pricing = model.get("pricing") or {}
        top_provider = model.get("top_provider") or {}

        model_id = model["id"]
        input_modalities = architecture.get("input_modalities", [])
        output_modalities = architecture.get("output_modalities", [])

        if not is_text_generation_model(
            model_id,
            input_modalities=input_modalities,
            output_modalities=output_modalities,
        ):
            continue

        entry = {
            "provider": "openrouter",
            "model_id": model_id,
            "name": model.get("name"),
            "description": model.get("description"),
            "context_length": model.get("context_length"),
            "input_modalities": input_modalities,
            "output_modalities": output_modalities,
            "prompt_price": get_price(pricing, "prompt"),
            "completion_price": get_price(pricing, "completion"),
            "request_price": get_price(pricing, "request"),
            "supported_parameters": model.get("supported_parameters", []),
            "max_completion_tokens": top_provider.get("max_completion_tokens"),
            "expiration_date": model.get("expiration_date"),
            "pricing_status": classify_pricing(model_id, pricing),
            "discovered_at": timestamp,
        }

        catalog.append(entry)

    return catalog


def main():
    catalog = build_catalog()

    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    with open(
        output_dir / "openrouter_catalog.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(catalog, file, indent=4)

    free_models = [
        model for model in catalog
        if model["pricing_status"] == "free_variant"
    ]

    with open(
        output_dir / "openrouter_free_candidates.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(free_models, file, indent=4)

    print("\n===== OPENROUTER CATALOG =====")
    print("Total text chat models:", len(catalog))
    print("Explicit free variants:", len(free_models))

    print("\nFree candidates:")

    for model in free_models:
        print("-", model["model_id"])

    print("\nSaved enriched catalog successfully!")


if __name__ == "__main__":
    main()
