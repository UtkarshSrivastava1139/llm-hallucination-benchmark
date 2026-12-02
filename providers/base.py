
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional


@dataclass
class GenerationOptions:
    system_instruction: Optional[str] = None
    seed: Optional[int] = None
    timeout_seconds: float = 60.0
    max_retries: int = 2
    retry_backoff_seconds: float = 1.0
    provider_params: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class ProviderError(Exception):
    message: str
    category: str = "unknown"
    status_code: Optional[int] = None
    retryable: bool = False
    retry_count: int = 0
    body: Optional[Any] = None

    def __post_init__(self) -> None:
        super().__init__(self.message)

    def __str__(self) -> str:
        return self.message


@dataclass
class ModelResponse:
    provider: str
    model: str
    text: str
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    latency_seconds: Optional[float] = None
    finish_reason: Optional[str] = None
    request_id: Optional[str] = None
    reasoning_text: Optional[str] = None
    reasoning_tokens: Optional[int] = None
    time_to_first_token: Optional[float] = None
    api_status: Optional[str] = None
    http_status: Optional[int] = None
    error_category: Optional[str] = None
    retry_count: int = 0
    estimated_cost: Optional[float] = None
    raw_metadata: dict[str, Any] = field(default_factory=dict)


class BaseProvider(ABC):

    def __init__(self, provider_name: str):
        self.provider_name = provider_name

    @abstractmethod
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
        pass
