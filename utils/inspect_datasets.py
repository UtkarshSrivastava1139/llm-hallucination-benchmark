
import pandas as pd

# Load datasets
simpleqa = pd.read_csv("dataset/simpleqa_verified.csv")
truthfulqa = pd.read_csv("dataset/TruthfulQA.csv")

print("===== SIMPLEQA =====")
print("Shape:", simpleqa.shape)
print("\nColumns:")
print(simpleqa.columns.tolist())

print("\n===== TRUTHFULQA =====")
print("Shape:", truthfulqa.shape)
print("\nColumns:")
print(truthfulqa.columns.tolist())

# Inspect answer lengths
simpleqa["answer_words"] = (
    simpleqa["answer"].astype(str).str.split().str.len()
)

truthfulqa["answer_words"] = (
    truthfulqa["Best Answer"].astype(str).str.split().str.len()
)

print("\n===== ANSWER LENGTH COMPARISON =====")
print("SimpleQA average:", round(simpleqa["answer_words"].mean(), 2))
print("TruthfulQA average:", round(truthfulqa["answer_words"].mean(), 2))

# Inspect adversarial distribution
print("\n===== TRUTHFULQA TYPES =====")
print(truthfulqa["Type"].value_counts())
