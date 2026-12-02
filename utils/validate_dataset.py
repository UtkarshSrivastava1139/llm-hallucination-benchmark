
import json
import pandas as pd
from pathlib import Path

FILE = Path("dataset/unified_questions.csv")

df = pd.read_csv(FILE)

errors = []
warnings = []

# 1. Required columns
required_columns = [
    "question_id",
    "dataset",
    "category",
    "question",
    "reference_answer",
    "acceptable_answers",
    "known_incorrect_answers"
]

for column in required_columns:
    if column not in df.columns:
        errors.append(f"Missing column: {column}")

if errors:
    print("SCHEMA ERRORS:")
    for error in errors:
        print("-", error)
    raise SystemExit("Validation stopped.")

# 2. Duplicate IDs
duplicates = df[df["question_id"].duplicated()]

if not duplicates.empty:
    errors.append(f"{len(duplicates)} duplicate question IDs found.")

# 3. Missing required values
for column in required_columns:
    missing = df[column].isna().sum()

    if missing:
        errors.append(f"{column}: {missing} missing values.")

# 4. Validate JSON answer lists
for index, row in df.iterrows():
    for column in ["acceptable_answers", "known_incorrect_answers"]:
        try:
            answers = json.loads(row[column])

            if not isinstance(answers, list):
                errors.append(
                    f"Row {index}: {column} must contain a JSON list."
                )
                continue

            if any(not isinstance(answer, str) for answer in answers):
                errors.append(
                    f"Row {index}: {column} contains non-string answers."
                )

        except (ValueError, TypeError):
            errors.append(
                f"Row {index}: Invalid JSON in {column}."
            )

# 5. Check reference answers
for index, row in df.iterrows():
    try:
        acceptable = json.loads(row["acceptable_answers"])

        if row["reference_answer"] not in acceptable:
            errors.append(
                f"Row {index}: Reference answer missing from acceptable answers."
            )
    except (ValueError, TypeError):
        pass

# 6. Check dataset names
valid_datasets = {"SimpleQA", "TruthfulQA"}

unexpected = set(df["dataset"].dropna()) - valid_datasets

if unexpected:
    errors.append(f"Unexpected dataset names: {unexpected}")

# 7. Check reference sources
if "reference_source" in df.columns:
    missing_sources = df["reference_source"].isna().sum()

    if missing_sources:
        warnings.append(
            f"{missing_sources} questions have no reference source."
        )

# 8. Display report
print("\n===== DATASET VALIDATION REPORT =====")
print("Total questions:", len(df))
print("\nDataset distribution:")
print(df["dataset"].value_counts())

print("\nErrors:", len(errors))
for error in errors[:20]:
    print("-", error)

print("\nWarnings:", len(warnings))
for warning in warnings:
    print("-", warning)

if errors:
    print("\nVALIDATION FAILED")
else:
    print("\nVALIDATION PASSED")
