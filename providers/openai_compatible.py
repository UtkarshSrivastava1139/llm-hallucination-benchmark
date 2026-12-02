
import email.utils
import random
import time
from datetime import datetime, timezone
from typing import Any, Optional

from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    NotFoundError,
    OpenAI,
    PermissionDeniedError,
    RateLimitError,
)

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


class OpenAICompatibleProvider(BaseProvider):

    def __init__(
        self,
        provider_name: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        requires_api_key: bool = True,
        default_timeout_seconds: float = 60.0,
        default_max_retries: int = 2,
        default_retry_backoff_seconds: float = 1.0,
    ):
        super().__init__(provider_name)

        cleaned_api_key = api_key.strip() if isinstance(api_key, str) else api_key
        if requires_api_key and not cleaned_api_key:
            raise ValueError(f"Missing API key for {provider_name}")

        self.base_url = base_url
        self.requires_api_key = requires_api_key
        self.default_timeout_seconds = float(default_timeout_seconds)
        self.default_max_retries = int(default_max_retries)
        self.default_retry_backoff_seconds = float(default_retry_backoff_seconds)

        effective_api_key = (
            cleaned_api_key if cleaned_api_key else ("ollama" if not requires_api_key else "")
        )
        self.client = OpenAI(
            api_key=effective_api_key,
            base_url=base_url,
            max_retries=0,
        )

    @staticmethod
    def _extract_retry_after(error: BaseException) -> Optional[float]:
        response = getattr(error, "response", None)
        headers = getattr(response, "headers", None)
        if not headers:
            return None

        raw_value = None
        if hasattr(headers, "items"):
            for k, v in headers.items():
                if str(k).lower() == "retry-after":
                    raw_value = v
                    break
        elif hasattr(headers, "get"):
            raw_value = headers.get("retry-after") or headers.get("Retry-After")

        if raw_value is None:
            return None

        text_val = str(raw_value).strip()
        if not text_val:
            return None

        try:
            return max(0.0, float(text_val))
        except ValueError:
            pass

        try:
            dt = email.utils.parsedate_to_datetime(text_val)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            delta = (dt - datetime.now(timezone.utc)).total_seconds()
            return max(0.0, delta)
        except (TypeError, ValueError, OverflowError):
            return None

    @staticmethod
    def _classify_error(error: BaseException) -> tuple[str, Optional[int], bool]:
        if isinstance(error, (APITimeoutError, TimeoutError, *_HTTPX_TIMEOUT_ERRORS)):
            return "timeout", None, True

        if isinstance(error, (APIConnectionError, ConnectionError, *_HTTPX_TRANSPORT_ERRORS)):
            return "connection_error", None, True

        response = getattr(error, "response", None)
        status_code = getattr(error, "status_code", None)
        if status_code is None and response is not None:
            status_code = getattr(response, "status_code", None)

        if isinstance(error, RateLimitError) or status_code == 429:
            return "rate_limit", status_code or 429, True

        if status_code == 408:
            return "timeout", 408, True

        if isinstance(error, (AuthenticationError, PermissionDeniedError)) or status_code in (401, 403):
            return "auth_error", status_code, False

        if isinstance(error, NotFoundError) or status_code == 404:
            return "model_not_found", status_code or 404, False

        if status_code is not None and 500 <= status_code < 600:
            return "server_error", status_code, True

        if status_code is not None and 400 <= status_code < 500:
            return "permanent", status_code, False

        return "unknown", status_code, False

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

        messages = []
        if resolved_system:
            messages.append({"role": "system", "content": resolved_system})
        messages.append({"role": "user", "content": prompt})

        request_extra: dict[str, Any] = {}
        if options is not None and options.provider_params:
            request_extra.update(dict(options.provider_params))
        if provider_params:
            request_extra.update(provider_params)
        if extra_body:
            request_extra.update(extra_body)

        retry_count = 0
        while True:
            start_time = time.perf_counter()
            try:
                request: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "timeout": resolved_timeout,
                }
                if resolved_seed is not None:
                    request["seed"] = resolved_seed
                if request_extra:
                    request["extra_body"] = request_extra

                response = self.client.chat.completions.create(**request)
                break
            except Exception as error:
                category, status_code, retryable = self._classify_error(error)

                if not retryable or retry_count >= resolved_max_retries:
                    err_message = str(error)
                    if self.provider_name == "ollama" and category in {"connection_error", "timeout"}:
                        err_message = (
                            f"Ollama request failed ({category}) at {self.base_url}: {error}"
                        )
                    raise ProviderError(
                        message=err_message,
                        category=category,
                        status_code=status_code,
                        retryable=retryable,
                        retry_count=retry_count,
                        body=getattr(error, "body", None),
                    ) from error

                retry_count += 1
                base_delay = resolved_backoff * (2 ** (retry_count - 1))
                jittered_delay = base_delay * (0.8 + random.random() * 0.4)
                retry_after = self._extract_retry_after(error)
                delay = max(jittered_delay, retry_after if retry_after is not None else 0.0)
                time.sleep(delay)

        latency = time.perf_counter() - start_time
        if response is None:
            raise ProviderError(
                message="Malformed response from provider: response is None",
                category="malformed_response",
                status_code=200,
                retryable=False,
                retry_count=retry_count,
            )

        choices = getattr(response, "choices", None)
        if not choices or not isinstance(choices, (list, tuple)):
            raise ProviderError(
                message="Malformed response from provider: missing or empty choices",
                category="malformed_response",
                status_code=200,
                retryable=False,
                retry_count=retry_count,
            )

        choice = choices[0]
        message = getattr(choice, "message", None)
        if message is None:
            raise ProviderError(
                message="Malformed response from provider: missing choice message",
                category="malformed_response",
                status_code=200,
                retryable=False,
                retry_count=retry_count,
            )

        raw_content = getattr(message, "content", None)
        if raw_content is not None and not isinstance(raw_content, str):
            raise ProviderError(
                message="Malformed response from provider: non-string message content",
                category="malformed_response",
                status_code=200,
                retryable=False,
                retry_count=retry_count,
            )

        text = raw_content if raw_content is not None else ""
        model_extra = getattr(message, "model_extra", None) or {}
        reasoning_text = (
            getattr(message, "reasoning_content", None)
            or getattr(message, "reasoning", None)
            or (model_extra.get("reasoning_content") if isinstance(model_extra, dict) else None)
            or (model_extra.get("reasoning") if isinstance(model_extra, dict) else None)
        )

        usage = getattr(response, "usage", None)
        completion_details = getattr(usage, "completion_tokens_details", None) if usage else None
        reasoning_tokens = getattr(completion_details, "reasoning_tokens", None) if completion_details else None
        output_tokens = getattr(usage, "completion_tokens", None) if usage else None
        visible_output_tokens = (
            max(0, int(output_tokens) - int(reasoning_tokens))
            if output_tokens is not None and reasoning_tokens is not None
            else output_tokens
        )
        finish_reason = getattr(choice, "finish_reason", None)
        request_id = getattr(response, "_request_id", None) or getattr(response, "id", None)
        api_status = "success" if text.strip() else "empty_response"

        return ModelResponse(
            provider=self.provider_name,
            model=model,
            text=text,
            input_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
            output_tokens=output_tokens,
            latency_seconds=round(latency, 3),
            finish_reason=finish_reason,
            request_id=request_id,
            reasoning_text=reasoning_text,
            reasoning_tokens=reasoning_tokens,
            api_status=api_status,
            http_status=200,
            error_category=None,
            retry_count=retry_count,
            raw_metadata={
                "usage": str(usage) if usage else None,
                "model_returned": getattr(response, "model", None),
                "base_url": self.base_url,
                "visible_output_tokens": visible_output_tokens,
                "is_truncated": str(finish_reason or "").strip().lower() == "length",
            },
        )
