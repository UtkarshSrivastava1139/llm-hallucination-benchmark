import hashlib
import json
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd


REQUIRED_COLUMNS = {
    "question_id",
    "dataset",
    "category",
    "question",
    "reference_answer",
    "acceptable_answers",
    "known_incorrect_answers",
}

DEFAULT_DEV_RATIO = 0.2
VALID_SPLITS = {"dev", "eval"}


def load_unified_dataset(path: str | Path = "dataset/unified_questions.csv") -> pd.DataFrame:
    frame = pd.read_csv(Path(path))
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required dataset columns: {sorted(missing)}")
    return frame


def validate_unified_dataset(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    errors = []
    warnings = []

    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        errors.append(f"Missing required columns: {sorted(missing)}")
        return errors, warnings

    duplicates = frame["question_id"].duplicated().sum()
    if duplicates:
        errors.append(f"{duplicates} duplicate question IDs found.")

    for column in REQUIRED_COLUMNS:
        missing_count = int(frame[column].isna().sum())
        if missing_count:
            errors.append(f"{column}: {missing_count} missing values.")

    for index, row in frame.iterrows():
        for column in ("acceptable_answers", "known_incorrect_answers"):
            try:
                value = json.loads(row[column])
                if not isinstance(value, list):
                    errors.append(f"Row {index}: {column} must contain a JSON list.")
            except (TypeError, json.JSONDecodeError):
                errors.append(f"Row {index}: Invalid JSON in {column}.")

    unexpected = set(frame["dataset"].dropna()) - {"SimpleQA", "TruthfulQA"}
    if unexpected:
        errors.append(f"Unexpected dataset names: {unexpected}")

    if "reference_source" in frame.columns:
        count = int(frame["reference_source"].isna().sum())
        if count:
            warnings.append(f"{count} questions have no reference source.")

    return errors, warnings


def _normalize_datasets_arg(
    datasets: Optional[Iterable[str] | str],
) -> Optional[list[str]]:
    if datasets is None:
        return None
    if isinstance(datasets, str):
        items = [part.strip() for part in datasets.split(",") if part.strip()]
        return items or None
    items = [str(value).strip() for value in datasets if value is not None and str(value).strip()]
    return items or None


def _normalize_split(split: Optional[str]) -> Optional[str]:
    if split is None:
        return None
    if not isinstance(split, str):
        raise ValueError(
            f"Unsupported split: {split!r}. Expected None, 'dev', or 'eval'."
        )
    normalized = split.strip().lower()
    if normalized not in VALID_SPLITS:
        raise ValueError(
            f"Unsupported split: {split!r}. Expected None, 'dev', or 'eval'."
        )
    return normalized


def _assign_split(
    frame: pd.DataFrame,
    seed: int,
    dev_ratio: float = DEFAULT_DEV_RATIO,
) -> pd.Series:
    if frame.empty:
        return pd.Series(dtype=object, index=frame.index)

    work = frame.reset_index(drop=True)
    assignments: list[str] = ["eval"] * len(work)
    grouping_cols = [col for col in ("dataset", "category") if col in work.columns]
    if grouping_cols:
        groups = [group.index for _, group in work.groupby(grouping_cols, sort=True, dropna=False)]
    else:
        groups = [work.index]

    has_question_id = "question_id" in work.columns
    for group_indices in groups:
        keyed = []
        for pos_idx in group_indices:
            qid = str(work.at[pos_idx, "question_id"]) if has_question_id else str(pos_idx)
            digest = hashlib.sha256(f"{seed}:{qid}".encode("utf-8")).hexdigest()
            keyed.append((digest, qid, pos_idx))
        keyed.sort(key=lambda item: (item[0], item[1]))

        total = len(keyed)
        if total <= 1:
            dev_count = 0
        else:
            dev_count = max(1, min(total - 1, int(round(total * dev_ratio))))

        for pos, (_, _, pos_idx) in enumerate(keyed):
            assignments[pos_idx] = "dev" if pos < dev_count else "eval"

    return pd.Series(assignments, index=frame.index, dtype=object)


def sample_dataset(
    frame: pd.DataFrame,
    limit: Optional[int] = None,
    seed: int = 42,
    datasets: Optional[Iterable[str] | str] = None,
    category: Optional[str] = None,
    split: Optional[str] = None,
) -> pd.DataFrame:
    normalized_split = _normalize_split(split)
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative.")

    sampled = frame.copy()

    normalized_datasets = _normalize_datasets_arg(datasets)
    if normalized_datasets and not sampled.empty:
        names = {value.lower() for value in normalized_datasets}
        sampled = sampled[
            sampled["dataset"].astype(str).str.strip().str.lower().isin(names)
        ].copy()

    if isinstance(category, str) and category.strip() and not sampled.empty:
        target_category = category.strip().lower()
        sampled = sampled[
            sampled["category"].astype(str).str.strip().str.lower() == target_category
        ].copy()

    if normalized_split is not None and not sampled.empty:
        split_labels = _assign_split(sampled, seed=seed)
        sampled = sampled[split_labels == normalized_split].copy()
        if "question_id" in sampled.columns:
            sampled = sampled.sort_values("question_id", kind="mergesort")

    if limit is not None and not sampled.empty:
        sampled = sampled.sample(n=min(limit, len(sampled)), random_state=seed)

    return sampled.reset_index(drop=True)


def build_sampling_provenance(
    frame: pd.DataFrame,
    datasets: Optional[Iterable[str] | str] = None,
    category: Optional[str] = None,
    limit: Optional[int] = None,
    seed: int = 42,
    split: Optional[str] = None,
) -> dict:
    normalized_datasets = _normalize_datasets_arg(datasets)
    normalized_category = (
        category.strip() if isinstance(category, str) and category.strip() else None
    )
    normalized_split = _normalize_split(split)

    sampled = sample_dataset(
        frame,
        limit=limit,
        seed=seed,
        datasets=normalized_datasets,
        category=normalized_category,
        split=normalized_split,
    )

    if normalized_split is not None:
        sampling_method = (
            "stratified_split_sample" if limit is not None else "stratified_split"
        )
    elif limit is not None:
        sampling_method = "fixed_seed_sample"
    elif normalized_datasets or normalized_category:
        sampling_method = "filtered_dataset"
    else:
        sampling_method = "full_dataset"

    question_ids = (
        sampled["question_id"].astype(str).tolist()
        if "question_id" in sampled.columns
        else []
    )
    selection_hash = hashlib.sha256(
        json.dumps(question_ids).encode("utf-8")
    ).hexdigest()
    dataset_counts = (
        {
            str(key): int(val)
            for key, val in sampled["dataset"].value_counts().to_dict().items()
        }
        if "dataset" in sampled.columns and not sampled.empty
        else {}
    )

    return {
        "sampling_method": sampling_method,
        "source_size": int(len(frame)),
        "sample_size": int(len(sampled)),
        "requested_limit": int(limit) if limit is not None else None,
        "seed": int(seed),
        "split": normalized_split,
        "filters": {
            "datasets": normalized_datasets,
            "category": normalized_category,
        },
        "dataset_counts": dataset_counts,
        "selected_question_ids": question_ids,
        "selection_hash": selection_hash,
    }
