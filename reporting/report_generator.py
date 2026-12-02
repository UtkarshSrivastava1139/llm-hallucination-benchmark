import json
import csv
from datetime import datetime, timezone
from pathlib import Path
from storage.repositories import BenchmarkRepository


def generate_report(
    run=None,
    provider=None,
    model=None,
    output_dir="results/reports",
    db_path="results/benchmark.db",
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    experiment_ids = []
    if isinstance(run, (list, tuple)):
        experiment_ids = [str(item) for item in run]
    elif isinstance(run, str):
        experiment_ids = [run]
    elif isinstance(run, dict):
        experiment_ids = [
            str(run.get("experiment_id"))
        ] if run.get("experiment_id") else []

    if not experiment_ids:
        raise ValueError("At least one experiment_id is required.")

    repository = BenchmarkRepository(db_path)
    experiment_details = []
    for experiment_id in experiment_ids:
        try:
            experiment_details.append(repository.load_experiment_details(experiment_id))
        except ValueError:
            raise ValueError(f"Experiment not found: {experiment_id}") from None

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stem = f"{timestamp}_{experiment_ids[0]}"
    json_path = output_dir / f"{stem}.json"
    csv_path = output_dir / f"{stem}.csv"
    markdown_path = output_dir / f"{stem}.md"

    models = []
    metric_rows = []
    for detail in experiment_details:
        experiment = detail["experiment"]
        for model_key, model_metrics in detail["metrics_by_model"].items():
            model_payload = {"model": model_key}
            for metric_name, metric_data in model_metrics.items():
                value = metric_data.get("metric_value")
                model_payload[metric_name] = value
                metric_rows.append({
                    "experiment_id": experiment["experiment_id"],
                    "model": model_key,
                    "metric": metric_name,
                    "value": value,
                    "denominator": metric_data.get("denominator"),
                })
            models.append(model_payload)

    payload = {
        "experiment": {"ids": experiment_ids, "count": len(experiment_ids)},
        "errors": [
            {
                "response_id": response.get("response_id"),
                "error_details": response.get("error_details"),
                "request_status": response.get("request_status"),
            }
            for detail in experiment_details
            for response in detail["responses"]
            if response.get("request_status") == "error" or response.get("error_details")
        ],
        "responses": [
            {
                "model_response": response.get("model_response"),
                "question_id": response.get("question_id"),
                "model_id": response.get("model_id"),
            }
            for detail in experiment_details
            for response in detail["responses"]
        ],
        "objective": "Evaluate LLM factual reliability using deterministic reference matching.",
        "models": models,
        "dataset": {
            "sources": ["SimpleQA", "TruthfulQA"],
            "experiment_count": len(experiment_details),
        },
        "methodology": "Use persisted provider responses and the existing deterministic evaluation engine.",
        "prompt": "Direct and variant prompts are evaluated without changing benchmark methodology.",
        "sample_size": sum(len(detail["responses"]) for detail in experiment_details),
        "accuracy": {"metric": "accuracy_percent", "models": models},
        "reference_mismatch": {"metric": "reference_mismatch_rate", "models": models},
        "consistency": {"metric": "consistency_percent", "models": models},
        "sensitivity": {"metric": "prompt_sensitivity_percent", "models": models},
        "latency": {"metric": "latency_mean", "models": models},
        "token": {"metric": "token_usage", "models": models},
        "statistical": {"confidence_intervals": "Wilson score intervals for proportions; bootstrap intervals for eligible descriptive summaries."},
        "limitations": [
            "Dataset answer matching can be ambiguous for open-ended answers.",
            "Reference mismatch is not a claim-level hallucination judgment.",
            "No independent LLM judge or claim verifier is configured.",
            "Live provider availability may change.",
            "Temperature zero does not guarantee identical provider responses.",
        ],
        "findings": "See per-model persisted metrics and response-level evidence.",
        "conclusion": "The report summarizes only data available in the existing SQLite store.",
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)

    fieldnames = [
        "experiment_id",
        "model",
        "metric",
        "value",
        "denominator",
        "accuracy",
        "hallucination",
        "consistency",
        "sensitivity",
        "latency",
        "sample_size",
    ]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in metric_rows:
            by_metric = {
                item["metric"]: item["value"]
                for item in metric_rows
                if item["model"] == row["model"]
            }
            writer.writerow({
                **row,
                "accuracy": by_metric.get("accuracy_percent"),
                "hallucination": by_metric.get("hallucination_percent"),
                "consistency": by_metric.get("consistency_percent"),
                "sensitivity": by_metric.get("prompt_sensitivity_percent"),
                "latency": by_metric.get("latency_mean"),
                "sample_size": sum(len(detail["responses"]) for detail in experiment_details),
            })

    lines = [
        "# LLMTrust Evaluation Report",
        "",
        "## Experiment",
        "",
        f"Experiment IDs: {', '.join(experiment_ids)}",
        "",
        "## Methodology",
        "",
        payload["methodology"],
        "",
        "## Findings",
        "",
        "| Model | Metric | Value | Sample size |",
        "|---|---|---:|---:|",
    ]
    for row in metric_rows:
        lines.append(
            f"| {row['model']} | {row['metric']} | {row['value']} | {row['denominator'] or '--'} |"
        )
    lines.extend([
        "",
        "## Response Evidence",
        "",
    ])
    for detail in experiment_details:
        for response in detail["responses"]:
            model_response = response.get("model_response")
            if model_response is not None:
                lines.append(str(model_response))
    lines.extend([
        "",
        "## Limitations",
        "",
        *[f"- {item}" for item in payload["limitations"]],
        "",
        "## Conclusion",
        "",
        payload["conclusion"],
    ])
    markdown_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "json": str(json_path),
        "csv": str(csv_path),
        "markdown": str(markdown_path),
    }
