
import time
from providers.factory import get_provider

MODELS = [
    "models/gemini-3.8-flash",
    "models/gemini-3.7-flash",
    "models/gemini-3.1-flash-lite",
]

PROMPT = """
Answer in 2-3 sentences:
What is the capital of Australia, and why is it sometimes confused with Sydney?
"""

def main():
    provider = get_provider("gemini")
    for model in MODELS:
        print(f"\n{'=' * 60}")
        print(f"Testing: {model}")
        try:
            start = time.perf_counter()
            response = provider.generate(
                model=model.removeprefix("models/"),
                prompt=PROMPT,
                temperature=0.0,
                max_tokens=256,
            )
            elapsed = time.perf_counter() - start
            print("Status: SUCCESS")
            print("Response:", response.text)
            print(f"Latency: {elapsed:.2f}s")
            print("Input tokens:", response.input_tokens)
            print("Output tokens:", response.output_tokens)
            print("Finish reason:", response.finish_reason)
        except Exception as e:
            print("Status: FAILED")
            print("Error:", str(e))


if __name__ == "__main__":
    main()
