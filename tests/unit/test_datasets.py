import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import datasets as ds_pkg
from datasets import (
    build_sampling_provenance,
    load_unified_dataset,
    sample_dataset,
    validate_unified_dataset,
)


def test_datasets_package_exports():
    assert set(ds_pkg.__all__) == {
        "load_unified_dataset",
        "validate_unified_dataset",
        "sample_dataset",
        "build_sampling_provenance",
    }
    for name in ds_pkg.__all__:
        assert hasattr(ds_pkg, name)


def test_dataset_directory_hygiene():
    dataset_dir = ROOT / "dataset"
    assert not (dataset_dir / "questions.csv").exists()
    assert (dataset_dir / "simpleqa_verified.csv").exists()
    assert (dataset_dir / "TruthfulQA.csv").exists()
    assert (dataset_dir / "unified_questions.csv").exists()

    frame = load_unified_dataset(dataset_dir / "unified_questions.csv")
    errors, warnings = validate_unified_dataset(frame)

    assert len(frame) == 1790
    assert frame["dataset"].value_counts().to_dict() == {
        "SimpleQA": 1000,
        "TruthfulQA": 790,
    }
    assert errors == []
    assert len(warnings) == 1


def test_load_and_validate_unified_dataset_error_paths(tmp_path):
    bad_csv = tmp_path / "missing_cols.csv"
    pd.DataFrame([{"question_id": "Q1", "question": "What?"}]).to_csv(
        bad_csv, index=False
    )

    with pytest.raises(ValueError, match="Missing required dataset columns"):
        load_unified_dataset(bad_csv)

    invalid_frame = pd.DataFrame(
        [
            {
                "question_id": "Q1",
                "dataset": "SimpleQA",
                "category": "History",
                "question": "Q1?",
                "reference_answer": "A1",
                "acceptable_answers": '["A1"]',
                "known_incorrect_answers": "[]",
            },
            {
                "question_id": "Q1",
                "dataset": "UnknownDS",
                "category": None,
                "question": "Q2?",
                "reference_answer": "A2",
                "acceptable_answers": "{bad json",
                "known_incorrect_answers": '{"not": "a list"}',
            },
        ]
    )
    errors, _ = validate_unified_dataset(invalid_frame)
    joined = "\n".join(errors)
    assert "duplicate question IDs" in joined
    assert "category: 1 missing values" in joined
    assert "Invalid JSON in acceptable_answers" in joined
    assert "known_incorrect_answers must contain a JSON list" in joined
    assert "Unexpected dataset names" in joined


def test_sample_dataset_filters_and_limit_edge_cases():
    frame = load_unified_dataset(ROOT / "dataset" / "unified_questions.csv")

    by_str = sample_dataset(frame, datasets="SimpleQA")
    by_list = sample_dataset(frame, datasets=["SimpleQA"])
    assert len(by_str) == 1000
    assert by_str["question_id"].tolist() == by_list["question_id"].tolist()

    both = sample_dataset(frame, datasets="SimpleQA, TruthfulQA")
    assert len(both) == 1790

    cat_sample = sample_dataset(frame, datasets=["SimpleQA"], category="  video games ")
    assert len(cat_sample) == 15
    assert set(cat_sample["category"].str.lower()) == {"video games"}

    zero_sample = sample_dataset(frame, limit=0, seed=42)
    assert len(zero_sample) == 0
    assert list(zero_sample.columns) == list(frame.columns)

    over_limit = sample_dataset(cat_sample, limit=999, seed=42)
    assert len(over_limit) == 15

    with pytest.raises(ValueError, match="non-negative"):
        sample_dataset(frame, limit=-1)

    baseline_a = sample_dataset(frame, limit=20, seed=123)
    baseline_b = sample_dataset(frame, limit=20, seed=123)
    assert baseline_a["question_id"].tolist() == baseline_b["question_id"].tolist()


def test_sample_dataset_dev_eval_splits_disjoint_deterministic_and_leak_free():
    frame = load_unified_dataset(ROOT / "dataset" / "unified_questions.csv")

    dev_df = sample_dataset(frame, split="dev", seed=42)
    eval_df = sample_dataset(frame, split="eval", seed=42)

    assert len(dev_df) > 0
    assert len(eval_df) > 0
    assert set(dev_df["dataset"]) == {"SimpleQA", "TruthfulQA"}
    assert set(eval_df["dataset"]) == {"SimpleQA", "TruthfulQA"}

    dev_ids = set(dev_df["question_id"])
    eval_ids = set(eval_df["question_id"])
    assert dev_ids.isdisjoint(eval_ids)
    assert len(dev_ids) + len(eval_ids) == len(frame)

    # Case-insensitive & whitespace normalization
    dev_upper = sample_dataset(frame, split=" DEV ", seed=42)
    assert dev_upper["question_id"].tolist() == dev_df["question_id"].tolist()

    # Row-order invariance (both full split and limit-bounded split)
    shuffled = frame.sample(frac=1.0, random_state=99).reset_index(drop=True)
    assert set(sample_dataset(shuffled, split="dev", seed=42)["question_id"]) == dev_ids
    assert set(sample_dataset(shuffled, split="eval", seed=42)["question_id"]) == eval_ids
    assert (
        sample_dataset(shuffled, split="dev", limit=15, seed=42)["question_id"].tolist()
        == sample_dataset(frame, split="dev", limit=15, seed=42)["question_id"].tolist()
    )

    # Seed sensitivity
    dev_other_seed = sample_dataset(frame, split="dev", seed=99)
    assert set(dev_other_seed["question_id"]) != dev_ids

    # Zero leakage when filtering by dataset or category before/with split
    simple_dev = sample_dataset(frame, datasets="SimpleQA", split="dev", seed=42)
    assert len(simple_dev) > 0
    assert set(simple_dev["question_id"]).issubset(dev_ids)
    assert set(simple_dev["question_id"]).isdisjoint(eval_ids)

    # Disjointness with limit
    dev_lim = sample_dataset(frame, split="dev", limit=25, seed=42)
    eval_lim = sample_dataset(frame, split="eval", limit=25, seed=42)
    assert set(dev_lim["question_id"]).isdisjoint(set(eval_lim["question_id"]))

    # Synthetic small-stratum edge cases (1-row stratum -> eval; 2-row stratum -> 1 dev, 1 eval)
    tiny = pd.DataFrame(
        [
            {"question_id": "S1", "dataset": "SimpleQA", "category": "Solo"},
            {"question_id": "P1", "dataset": "SimpleQA", "category": "Pair"},
            {"question_id": "P2", "dataset": "SimpleQA", "category": "Pair"},
        ]
    )
    tiny_dev = sample_dataset(tiny, split="dev", seed=7)
    tiny_eval = sample_dataset(tiny, split="eval", seed=7)
    assert "S1" in set(tiny_eval["question_id"])
    assert len(tiny_dev) == 1
    assert len(tiny_eval) == 2
    assert set(tiny_dev["question_id"]).isdisjoint(set(tiny_eval["question_id"]))


def test_sample_dataset_invalid_split_raises_even_on_empty_frame():
    frame = load_unified_dataset(ROOT / "dataset" / "unified_questions.csv")
    empty = frame.iloc[0:0].copy()

    for bad_split in ("train", "", "   ", "validation"):
        with pytest.raises(ValueError, match="Unsupported split"):
            sample_dataset(frame, split=bad_split)
        with pytest.raises(ValueError, match="Unsupported split"):
            sample_dataset(empty, split=bad_split)


def test_build_sampling_provenance_manifest():
    frame = load_unified_dataset(ROOT / "dataset" / "unified_questions.csv")

    full_manifest = build_sampling_provenance(frame)
    assert full_manifest["sampling_method"] == "full_dataset"
    assert full_manifest["source_size"] == 1790
    assert full_manifest["sample_size"] == 1790

    eval_manifest = build_sampling_provenance(
        frame,
        datasets="SimpleQA,TruthfulQA",
        category=None,
        limit=12,
        seed=7,
        split="eval",
    )
    expected_rows = sample_dataset(
        frame,
        datasets="SimpleQA,TruthfulQA",
        limit=12,
        seed=7,
        split="eval",
    )
    assert eval_manifest["sampling_method"] == "stratified_split_sample"
    assert eval_manifest["source_size"] == 1790
    assert eval_manifest["sample_size"] == 12
    assert eval_manifest["requested_limit"] == 12
    assert eval_manifest["seed"] == 7
    assert eval_manifest["split"] == "eval"
    assert eval_manifest["filters"] == {
        "datasets": ["SimpleQA", "TruthfulQA"],
        "category": None,
    }
    assert sum(eval_manifest["dataset_counts"].values()) == 12
    assert eval_manifest["selected_question_ids"] == expected_rows["question_id"].tolist()
    assert len(eval_manifest["selection_hash"]) == 64

    # Pure Python JSON serialization check (no numpy.int64 errors)
    serialized = json.dumps(eval_manifest)
    round_trip = json.loads(serialized)
    assert round_trip["selection_hash"] == eval_manifest["selection_hash"]

    # Other sampling_method branches
    assert build_sampling_provenance(frame, datasets="SimpleQA")["sampling_method"] == "filtered_dataset"
    assert build_sampling_provenance(frame, limit=5)["sampling_method"] == "fixed_seed_sample"
    assert build_sampling_provenance(frame, split="dev")["sampling_method"] == "stratified_split"


def test_sample_dataset_handles_non_unique_dataframe_index():
    frame = load_unified_dataset(ROOT / "dataset" / "unified_questions.csv")
    subset_a = frame.iloc[:10].copy()
    subset_b = frame.iloc[10:20].copy()
    # Force duplicate index labels (0..9 repeated twice)
    subset_b.index = subset_a.index
    dup_indexed = pd.concat([subset_a, subset_b], ignore_index=False)
    assert not dup_indexed.index.is_unique

    dev_df = sample_dataset(dup_indexed, split="dev", seed=42)
    eval_df = sample_dataset(dup_indexed, split="eval", seed=42)
    dev_ids = set(dev_df["question_id"])
    eval_ids = set(eval_df["question_id"])

    assert dev_ids.isdisjoint(eval_ids)
    assert len(dev_ids) + len(eval_ids) == 20
    assert dev_ids | eval_ids == set(dup_indexed["question_id"])
