import pandas as pd

from web.routes import experiments


def test_planned_response_count_uses_sample_size_not_seed(monkeypatch):
    frame = pd.DataFrame(
        [
            {"question_id": "q1", "dataset": "SimpleQA", "category": "history"},
            {"question_id": "q2", "dataset": "SimpleQA", "category": "history"},
            {"question_id": "q3", "dataset": "SimpleQA", "category": "history"},
        ]
    )
    monkeypatch.setattr(experiments, "load_unified_dataset", lambda _path: frame)
    configuration = {
        "models": [
            {"provider": "one", "model": "model-a"},
            {"provider": "two", "model": "model-b"},
        ],
        "seed": 42,
        "repetitions": 2,
        "prompt_variants": ["direct", "neutral"],
    }

    assert experiments._planned_response_count(configuration) == 24
    assert experiments._planned_response_count(
        {**configuration, "sample_size": 2}
    ) == 16
