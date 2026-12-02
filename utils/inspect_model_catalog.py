
import json
from collections import defaultdict

with open("results/discovered_models.json", "r", encoding="utf-8") as file:
    models = json.load(file)

grouped = defaultdict(list)

for model in models:
    grouped[model["provider"]].append(model)

print("===== MODEL CATALOG INSPECTION =====")

for provider, provider_models in grouped.items():
    print(f"\n{provider.upper()} — {len(provider_models)} models")

    for model in provider_models[:5]:
        print("  ", model["model_id"])

    if len(provider_models) > 5:
        print(f"   ... and {len(provider_models) - 5} more")
