from pathlib import Path

from storage.repositories import BenchmarkRepository


class ExperimentService:
    def __init__(self, db_path: str = "results/benchmark.db") -> None:
        self.repository = BenchmarkRepository(db_path)

    def list(
        self,
        status: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        limit: int | None = None,
    ) -> list[dict]:
        return self.repository.list_experiments(
            status=status,
            provider=provider,
            model_id=model,
            limit=limit,
        )

    def get(self, experiment_id: str) -> dict:
        return self.repository.load_experiment_details(experiment_id)
