
from typing import Optional

from providers.base import BaseProvider
from providers.config import PROVIDERS, get_provider_config
from providers.gemini import GeminiProvider
from providers.openai_compatible import OpenAICompatibleProvider


def get_provider(
    provider_name: str,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> BaseProvider:
    if not isinstance(provider_name, str) or not provider_name.strip():
        raise ValueError(f"Unsupported provider: {provider_name}")

    key = provider_name.strip().lower()
    if key not in PROVIDERS:
        raise ValueError(f"Unsupported provider: {provider_name}")

    config = get_provider_config(key)
    resolved_api_key = api_key if api_key is not None else config.get("api_key")
    resolved_base_url = (
        (base_url.strip() or config.get("base_url"))
        if base_url is not None
        else config.get("base_url")
    )
    timeout_seconds = float(config.get("timeout_seconds", 60.0))
    max_retries = int(config.get("max_retries", 2))
    retry_backoff_seconds = float(config.get("retry_backoff_seconds", 1.0))
    requires_api_key = bool(config.get("requires_api_key", True))

    if config.get("interface") == "google-genai" or key == "gemini":
        return GeminiProvider(
            api_key=resolved_api_key,
            base_url=resolved_base_url,
            default_timeout_seconds=timeout_seconds,
            default_max_retries=max_retries,
            default_retry_backoff_seconds=retry_backoff_seconds,
        )

    return OpenAICompatibleProvider(
        provider_name=key,
        api_key=resolved_api_key,
        base_url=resolved_base_url,
        requires_api_key=requires_api_key,
        default_timeout_seconds=timeout_seconds,
        default_max_retries=max_retries,
        default_retry_backoff_seconds=retry_backoff_seconds,
    )
