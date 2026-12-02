
import json
from pathlib import Path
from datetime import datetime, timezone

from providers.factory import get_provider

MODELS = [
    "nvidia/nemotron-3.5-super-vl:free",
    "dots-studio/dots-3-note-preview:free",
    "nvidia/nemotron-3.5-lightning:free",
]

PROMPT = (
    "Answer this factual question in one short sentence: "
    "What is the capital of France?"
)


def main():
    provider = get_provider("openrouter")
    results = []

    for model in MODELS:
        print(f"\nTesting: {model}")

        try:
            response = provider.generate(
                model=model,
                prompt=PROMPT,
                temperature=0.0,
                max_tokens=256,
            )

            # Extract response text
            response_text = (response.text or "").strip()

            # Empty responses should not count as successful
            if not response_text:
                raise ValueError(
                    f"Empty model response. "
                    f"Finish reason: {response.finish_reason}"
                )

            result = {
                "model_id": model,
                "status": "success",
                "response": response_text,
                "latency_seconds": response.latency_seconds,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "finish_reason": response.finish_reason,
                "error": None,
                "error_type": None,
                "status_code": None,
                "error_body": None,
            }

            print("SUCCESS")
            print("Response:", response_text)
            print("Latency:", response.latency_seconds)
            print("Finish reason:", response.finish_reason)

        except Exception as error:
            result = {
                "model_id": model,
                "status": "failed",
                "response": None,
                "latency_seconds": None,
                "input_tokens": None,
                "output_tokens": None,
                "finish_reason": None,
                "error": str(error),
                "error_type": type(error).__name__,
                "status_code": getattr(error, "status_code", None),
                "error_body": str(getattr(error, "body", None)),
            }

            print("FAILED:", error)
            print("Error type:", type(error).__name__)
            print("Status code:", getattr(error, "status_code", None))
            print("Error body:", getattr(error, "body", None))

        results.append(result)

    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / "openrouter_inference_tests.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(
            {
                "tested_at": datetime.now(timezone.utc).isoformat(),
                "provider": "openrouter",
                "results": results,
            },
            file,
            indent=4,
        )

    successful = sum(
        result["status"] == "success" for result in results
    )

    failed = len(results) - successful

    print("\n===== TEST SUMMARY =====")
    print(f"Successful: {successful}/{len(MODELS)}")
    print(f"Failed: {failed}/{len(MODELS)}")
    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    main()
