
import email.utils
import json
import random
import re
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any, Optional

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from providers.base import BaseProvider, GenerationOptions, ModelResponse, ProviderError

try:
    import httpx2 as _httpx
except ImportError:  # pragma: no cover - fallback if httpx is used instead of httpx2
    try:
        import httpx as _httpx  # type: ignore[no-redef]
    except ImportError:  # pragma: no cover
        _httpx = None  # type: ignore[assignment]

_HTTPX_TIMEOUT_ERRORS: tuple[type[BaseException], ...] = (
    (_httpx.TimeoutException,) if _httpx is not None and hasattr(_httpx, "TimeoutException") else ()
)
_HTTPX_TRANSPORT_ERRORS: tuple[type[BaseException], ...] = (
    (_httpx.TransportError,) if _httpx is not None and hasattr(_httpx, "TransportError") else ()
)


class GeminiProvider(BaseProvider):

    def __init__(
        self,
        api_key: Optional[str],
        base_url: Optional[str] = None,
        default_timeout_seconds: float = 60.0,
        default_max_retries: int = 2,
        default_retry_backoff_seconds: float = 1.0,
    ):
        super().__init__("gemini")

        cleaned_api_key = api_key.strip() if isinstance(api_key, str) else api_key
        if not cleaned_api_key:
            raise ValueError("Missing Gemini API key")

        self.base_url = base_url
        self.default_timeout_seconds = float(default_timeout_seconds)
        self.default_max_retries = int(default_max_retries)
        self.default_retry_backoff_seconds = float(default_retry_backoff_seconds)

        client_kwargs: dict[str, Any] = {"api_key": cleaned_api_key}
        if base_url:
            client_kwargs["http_options"] = types.HttpOptions(base_url=base_url)

        self.client = genai.Client(**client_kwargs)

    @staticmethod
    def _extract_retry_after(error: BaseException) -> Optional[float]:
        response = getattr(error, "response", None)
        headers = getattr(response, "headers", None)
        raw_value = None
        if headers and hasattr(headers, "items"):
            for k, v in headers.items():
                if str(k).lower() == "retry-after":
                    raw_value = v
                    break
        elif headers and hasattr(headers, "get"):
            raw_value = headers.get("retry-after") or headers.get("Retry-After")

        if raw_value is not None:
            text_val = str(raw_value).strip()
            if text_val:
                try:
                    return max(0.0, float(text_val))
                except ValueError:
                    try:
                        dt = email.utils.parsedate_to_datetime(text_val)
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=timezone.utc)
                        delta = (dt - datetime.now(timezone.utc)).total_seconds()
                        return max(0.0, delta)
                    except (TypeError, ValueError, OverflowError):
                        pass

        def parse_delay(value: Any) -> Optional[float]:
            if isinstance(value, (int, float)):
                return max(0.0, float(value))
            if not isinstance(value, str):
                return None
            match = re.fullmatch(
                r"\s*(-?\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)?\s*",
                value,
                re.IGNORECASE,
            )
            return max(0.0, float(match.group(1))) if match else None

        def find_delay(value: Any) -> Optional[float]:
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except json.JSONDecodeError:
                    return None
            if isinstance(value, Mapping):
                for key, child in value.items():
                    if str(key).replace("_", "").casefold() in {
                        "retrydelay",
                        "retryafter",
                    }:
                        delay = parse_delay(child)
                        if delay is not None:
                            return delay
                for child in value.values():
                    delay = find_delay(child)
                    if delay is not None:
                        return delay
            elif isinstance(value, (list, tuple)):
                for child in value:
                    delay = find_delay(child)
                    if delay is not None:
                        return delay
            return None

        for body in (
            getattr(error, "details", None),
            getattr(error, "body", None),
        ):
            delay = find_delay(body)
            if delay is not None:
                return delay
        return None

    @staticmethod
    def _classify_error(error: BaseException) -> tuple[str, Optional[int], bool]:
        if isinstance(error, (TimeoutError, *_HTTPX_TIMEOUT_ERRORS)):
            return "timeout", None, True

        if isinstance(error, (ConnectionError, *_HTTPX_TRANSPORT_ERRORS)):
            return "connection_error", None, True

        if isinstance(error, genai_errors.APIError):
            code = getattr(error, "code", None)
            if code == 429:
                return "rate_limit", 429, True
            if code == 408:
                return "timeout", 408, True
            if code in (401, 403):
                return "auth_error", code, False
            if code == 404:
                return "model_not_found", 404, False
            if code is not None and 500 <= code < 600:
                return "server_error", code, True
            if code is not None and 400 <= code < 500:
                return "permanent", code, False
            return "unknown", code, False

        return "unknown", None, False

    def generate(
        self,
        model: str,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
        system_instruction: Optional[str] = None,
        seed: Optional[int] = None,
        timeout_seconds: Optional[float] = None,
        max_retries: Optional[int] = None,
        provider_params: Optional[dict[str, Any]] = None,
        extra_body: Optional[dict[str, Any]] = None,
        options: Optional[GenerationOptions] = None,
    ) -> ModelResponse:
        resolved_system = (
            system_instruction
            if system_instruction is not None
            else (options.system_instruction if options is not None else None)
        )
        resolved_seed = (
            seed
            if seed is not None
            else (options.seed if options is not None else None)
        )
        resolved_timeout = (
            float(timeout_seconds)
            if timeout_seconds is not None
            else (float(options.timeout_seconds) if options is not None else self.default_timeout_seconds)
        )
        resolved_max_retries = (
            int(max_retries)
            if max_retries is not None
            else (int(options.max_retries) if options is not None else self.default_max_retries)
        )
        resolved_backoff = (
            float(options.retry_backoff_seconds)
            if options is not None
            else self.default_retry_backoff_seconds
        )

        merged_params: dict[str, Any] = {}
        if options is not None and options.provider_params:
            merged_params.update(dict(options.provider_params))
        if provider_params:
            merged_params.update(provider_params)
        if extra_body:
            merged_params.update(extra_body)

        allowed_config_fields = set(types.GenerateContentConfig.model_fields.keys())
        filtered_config_params: dict[str, Any] = {}
        http_extra_body: dict[str, Any] = {}

        for key, value in merged_params.items():
            if key in allowed_config_fields:
                filtered_config_params[key] = value
            else:
                http_extra_body[key] = value

        http_options_kwargs: dict[str, Any] = {
            "timeout": max(1, int(round(resolved_timeout * 1000))),
            "retry_options": types.HttpRetryOptions(attempts=1),
        }
        if self.base_url:
            http_options_kwargs["base_url"] = self.base_url
        if http_extra_body:
            http_options_kwargs["extra_body"] = http_extra_body

        config_kwargs: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
            "http_options": types.HttpOptions(**http_options_kwargs),
        }
        if resolved_system is not None:
            config_kwargs["system_instruction"] = resolved_system
        if resolved_seed is not None:
            config_kwargs["seed"] = resolved_seed
        config_kwargs.update(filtered_config_params)

        config = types.GenerateContentConfig(**config_kwargs)

        retry_count = 0
        while True:
            start_time = time.perf_counter()
            try:
                response = self.client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=config,
                )
                break
            except Exception as error:
                category, status_code, retryable = self._classify_error(error)

                if not retryable or retry_count >= resolved_max_retries:
                    raise ProviderError(
                        message=str(error),
                        category=category,
                        status_code=status_code,
                        retryable=retryable,
                        retry_count=retry_count,
                        body=getattr(error, "details", None) or getattr(error, "body", None),
                    ) from error

                retry_count += 1
                base_delay = resolved_backoff * (2 ** (retry_count - 1))
                jittered_delay = base_delay * (0.8 + random.random() * 0.4)
                retry_after = self._extract_retry_after(error)
                delay = max(jittered_delay, retry_after if retry_after is not None else 0.0)
                time.sleep(delay)

        latency = time.perf_counter() - start_time
        if response is None or (not hasattr(response, "candidates") and not hasattr(response, "text")):
            raise ProviderError(
                message="Malformed response from Gemini: missing candidates and text",
                category="malformed_response",
                status_code=200,
                retryable=False,
                retry_count=retry_count,
            )

        candidates = getattr(response, "candidates", None) or []
        thought_parts: list[str] = []
        non_thought_parts: list[str] = []

        if candidates:
            content = getattr(candidates[0], "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                part_text = getattr(part, "text", None)
                if not isinstance(part_text, str):
                    continue
                if getattr(part, "thought", False) is True:
                    thought_parts.append(part_text)
                else:
                    non_thought_parts.append(part_text)

        reasoning_text = "\n".join(thought_parts) if thought_parts else None

        raw_text = getattr(response, "text", None)
        if raw_text is not None and not isinstance(raw_text, str):
            raise ProviderError(
                message="Malformed response from Gemini: non-string text",
                category="malformed_response",
                status_code=200,
                retryable=False,
                retry_count=retry_count,
            )

        if raw_text is not None:
            text = raw_text
        elif non_thought_parts:
            text = "".join(non_thought_parts)
        else:
            text = ""

        usage = getattr(response, "usage_metadata", None)
        sdk_http = getattr(response, "sdk_http_response", None)
        sdk_headers = getattr(sdk_http, "headers", None) or {}
        request_id = getattr(response, "response_id", None) or (
            sdk_headers.get("x-request-id") if hasattr(sdk_headers, "get") else None
        )
        finish_reason = (
            str(candidates[0].finish_reason)
            if candidates and getattr(candidates[0], "finish_reason", None) is not None
            else None
        )
        api_status = "success" if text.strip() else "empty_response"

        return ModelResponse(
            provider=self.provider_name,
            model=model,
            text=text,
            input_tokens=getattr(usage, "prompt_token_count", None) if usage else None,
            output_tokens=getattr(usage, "candidates_token_count", None) if usage else None,
            latency_seconds=round(latency, 3),
            finish_reason=finish_reason,
            request_id=request_id,
            reasoning_text=reasoning_text,
            reasoning_tokens=getattr(usage, "thoughts_token_count", None) if usage else None,
            api_status=api_status,
            http_status=200,
            error_category=None,
            retry_count=retry_count,
            raw_metadata={
                "model_version": getattr(response, "model_version", None),
                "prompt_feedback": (
                    str(getattr(response, "prompt_feedback", None))
                    if getattr(response, "prompt_feedback", None)
                    else None
                ),
            },
        )
