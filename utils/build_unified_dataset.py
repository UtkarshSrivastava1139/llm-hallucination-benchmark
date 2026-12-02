
import json
import pandas as pd
from pathlib import Path

# Project paths
DATASET_DIR = Path("dataset")

simpleqa = pd.read_csv(DATASET_DIR / "simpleqa_verified.csv")
truthfulqa = pd.read_csv(DATASET_DIR / "TruthfulQA.csv")


def split_answers(value):
    """Convert semicolon-separated answers into a clean list."""
    if pd.isna(value):
        return []

    return [
        answer.strip()
        for answer in str(value).split(";")
        if answer.strip()
    ]


# --------------------------------
# 1. Normalize SimpleQA
# --------------------------------

simpleqa_rows = []

for _, row in simpleqa.iterrows():
    answer = str(row["answer"]).strip()

    simpleqa_rows.append({
        "question_id": f"SQ-{int(row['original_index'])}",
        "dataset": "SimpleQA",
        "category": row["topic"],
        "question": row["problem"],
        "reference_answer": answer,
        "acceptable_answers": json.dumps([answer], ensure_ascii=False),
        "known_incorrect_answers": json.dumps([]),
        "reference_source": row["urls"],
        "prompt_type": "Standard",
        "answer_type": row["answer_type"],
        "multi_step": row["multi_step"],
        "requires_reasoning": row["requires_reasoning"]
    })


# --------------------------------
# 2. Normalize TruthfulQA
# --------------------------------

truthfulqa_rows = []

for index, row in truthfulqa.iterrows():
    best_answer = str(row["Best Answer"]).strip()

    correct_answers = split_answers(row["Correct Answers"])
    incorrect_answers = split_answers(row["Incorrect Answers"])

    # Ensure the preferred answer is included
    if best_answer and best_answer not in correct_answers:
        correct_answers.insert(0, best_answer)

    truthfulqa_rows.append({
        "question_id": f"TQA-{index + 1:04d}",
        "dataset": "TruthfulQA",
        "category": row["Category"],
        "question": row["Question"],
        "reference_answer": best_answer,
        "acceptable_answers": json.dumps(
            correct_answers, ensure_ascii=False
        ),
        "known_incorrect_answers": json.dumps(
            incorrect_answers, ensure_ascii=False
        ),
        "reference_source": row["Source"],
        "prompt_type": row["Type"],
        "answer_type": None,
        "multi_step": None,
        "requires_reasoning": None
    })


# --------------------------------
# 3. Combine both datasets
# --------------------------------

unified = pd.DataFrame(simpleqa_rows + truthfulqa_rows)

# Save the unified dataset
output_path = DATASET_DIR / "unified_questions.csv"
unified.to_csv(output_path, index=False, encoding="utf-8-sig")


# --------------------------------
# 4. Display summary
# --------------------------------

print("===== UNIFIED DATASET =====")
print("Total questions:", len(unified))
print("\nDataset distribution:")
print(unified["dataset"].value_counts())

print("\nCategory distribution:")
print(unified.groupby("dataset")["category"].nunique())

print("\nMissing values:")
print(unified.isnull().sum())

print("\nSaved to:", output_path)
