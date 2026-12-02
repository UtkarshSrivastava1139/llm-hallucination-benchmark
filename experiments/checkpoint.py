import json
from pathlib import Path


def checkpoint_path(experiment_id: str, directory: str | Path = "results/checkpoints"):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    return path / f"{experiment_id}.json"


def load_checkpoint(experiment_id: str, directory: str | Path = "results/checkpoints"):
    path = checkpoint_path(experiment_id, directory)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_checkpoint(experiment_id: str, state: dict, directory: str | Path = "results/checkpoints"):
    path = checkpoint_path(experiment_id, directory)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(state, file, indent=2, ensure_ascii=False)
