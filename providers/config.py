
import os
from typing import Any
from dotenv import load_dotenv

load_dotenv()

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"


def _normalize_optional_env(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


PROVIDERS: dict[str, dict[str, Any]] = {
    "openrouter": {
        "api_key": _normalize_optional_env(os.getenv("OPENROUTER_API_KEY")),
        "base_url": "https://openrouter.ai/api/v1",
        "interface": "openai",
        "requires_api_key": True,
        "timeout_seconds": 60.0,
        "max_retries": 2,
        "retry_backoff_seconds": 1.0,
        "api_key_env": "OPENROUTER_API_KEY",
        "base_url_env": None,
    },
    "nvidia": {
        "api_key": _normalize_optional_env(os.getenv("NVIDIA_API_KEY")),
        "base_url": "https://integrate.api.nvidia.com/v1",
        "interface": "openai",
        "requires_api_key": True,
        "timeout_seconds": 60.0,
        "max_retries": 2,
        "retry_backoff_seconds": 1.0,
        "api_key_env": "NVIDIA_API_KEY",
        "base_url_env": None,
    },
    "groq": {
        "api_key": _normalize_optional_env(os.getenv("GROQ_API_KEY")),
        "base_url": "https://api.groq.com/openai/v1",
        "interface": "openai",
        "requires_api_key": True,
        "timeout_seconds": 60.0,
        "max_retries": 2,
        "retry_backoff_seconds": 1.0,
        "api_key_env": "GROQ_API_KEY",
        "base_url_env": None,
    },
    "gemini": {
        "api_key": _normalize_optional_env(os.getenv("GEMINI_API_KEY")),
        "base_url": None,
        "interface": "google-genai",
        "requires_api_key": True,
        "timeout_seconds": 60.0,
        "max_retries": 2,
        "retry_backoff_seconds": 1.0,
        "api_key_env": "GEMINI_API_KEY",
        "base_url_env": None,
    },
    "ollama": {
        "api_key": _normalize_optional_env(os.getenv("OLLAMA_API_KEY")),
        "base_url": _normalize_optional_env(os.getenv("OLLAMA_BASE_URL")) or DEFAULT_OLLAMA_BASE_URL,
        "interface": "openai",
        "requires_api_key": False,
        "timeout_seconds": 60.0,
        "max_retries": 2,
        "retry_backoff_seconds": 1.0,
        "api_key_env": "OLLAMA_API_KEY",
        "base_url_env": "OLLAMA_BASE_URL",
    },
}

_INITIAL_SNAPSHOT: dict[str, tuple[Any, Any]] = {
    name: (cfg["api_key"], cfg["base_url"]) for name, cfg in PROVIDERS.items()
}


def get_provider_config(provider_name: str) -> dict[str, Any]:
    key = provider_name.strip().lower()
    if key not in PROVIDERS:
        raise ValueError(f"Unsupported provider: {provider_name}")

    base_cfg = dict(PROVIDERS[key])
    orig_api_key, orig_base_url = _INITIAL_SNAPSHOT.get(key, (None, None))

    api_key_env = base_cfg.get("api_key_env")
    if api_key_env and base_cfg.get("api_key") == orig_api_key:
        base_cfg["api_key"] = _normalize_optional_env(os.getenv(api_key_env))

    base_url_env = base_cfg.get("base_url_env")
    if base_url_env and base_cfg.get("base_url") == orig_base_url:
        base_cfg["base_url"] = (
            _normalize_optional_env(os.getenv(base_url_env)) or DEFAULT_OLLAMA_BASE_URL
        )

    return base_cfg


def check_provider_configuration() -> dict[str, str]:
    statuses: dict[str, str] = {}
    for name in PROVIDERS:
        config = get_provider_config(name)
        requires_key = config.get("requires_api_key", True)
        has_api_key = bool(str(config.get("api_key") or "").strip())
        has_base_url = bool(str(config.get("base_url") or "").strip())
        if not requires_key:
            if has_base_url:
                status = "CONFIGURED" if has_api_key else "CONFIGURED (OPTIONAL KEY)"
            else:
                status = "MISSING BASE URL"
        else:
            status = "CONFIGURED" if has_api_key else "MISSING"
        statuses[name] = status
        print(f"{name.upper()}: {status}")
    return statuses


if __name__ == "__main__":
    check_provider_configuration()
