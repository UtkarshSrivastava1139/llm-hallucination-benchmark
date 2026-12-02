
from evaluation.accuracy import calculate_accuracy
from evaluation.hallucination import calculate_hallucination_rate
from evaluation.consistency import calculate_consistency
from evaluation.prompt_sensitivity import (
    calculate_prompt_error_rate,
    calculate_correctness_flip_rate
)

# Sample experiment data

accuracy = calculate_accuracy(8, 10)

hallucination = calculate_hallucination_rate(2, 10)

consistency = calculate_consistency([
    "Canberra",
    "Canberra",
    "Sydney"
])

prompt_results = [True, True, False]

prompt_error = calculate_prompt_error_rate(prompt_results)

prompt_flip = calculate_correctness_flip_rate(prompt_results)


# Display results

print("\n===== LLM EVALUATION REPORT =====")

print(f"Accuracy: {accuracy}%")
print(f"Hallucination Rate: {hallucination}%")
print(f"Consistency: {consistency}%")
print(f"Prompt Error Rate: {prompt_error}%")
print(f"Correctness Flip Rate: {prompt_flip}%")

print("\nEvaluation completed!")
