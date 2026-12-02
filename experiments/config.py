from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class ExperimentConfig:
    experiment_id: str = ""
    name: str = ""
    provider: str = ""
    model: str = ""
    models: Optional[list] = None
    datasets: list[str] = field(default_factory=list)
    sample_size: Optional[int] = None
    limit: Optional[int] = None
    seed: int = 42
    category: Optional[str] = None
    split: Optional[str] = None
    temperature: float = 0.0
    max_tokens: int = 512
    repetitions: int = 1
    prompt_variant: str = "direct"
    prompt_variants: Optional[list[str]] = None
    system_instruction: Optional[str] = None
    provider_params: dict = field(default_factory=dict)
    timeout_seconds: float = 60.0
    max_retries: int = 2
    allow_paid: bool = False
    max_concurrency: int = 4
    per_provider_concurrency: int = 2
    per_provider_limits: Optional[dict] = None
    provider_rpm_limits: dict[str, int] = field(default_factory=dict)
    model_rpm_limits: dict[str, int] = field(default_factory=dict)
    use_cache: bool = True
    output_dir: str = "results/experiments"
    checkpoint_dir: str = "results/checkpoints"

    def __post_init__(self):
        if len(self.models or []) > 4:
            raise ValueError("At most 4 models may be compared in one experiment.")
        if self.limit is not None and self.sample_size is None:
            self.sample_size = self.limit

    def to_dict(self):
        return asdict(self)
