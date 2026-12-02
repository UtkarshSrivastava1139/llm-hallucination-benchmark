
import time
from providers.factory import get_provider

MODELS = [
    "nvidia/nemotron-3.5-lightning-30b-a3b",
]

PROMPT = """
Answer in 2-3 sentences:
What is the capital of Australia, and why is it sometimes confused with Sydney?
"""

def main():
    provider = get_provider("nvidia")
    for model in MODELS:
        print("\n" + "=" * 60)
        print(f"Testing: {model}")
        try:
            response = provider.generate(
                model=model,
                prompt=PROMPT,
                temperature=0.0,
                max_tokens=256,
            )
            print("Status: SUCCESS")
            print("Response:", response.text)
            print("Latency:", response.latency_seconds)
            print("Input tokens:", response.input_tokens)
            print("Output tokens:", response.output_tokens)
            print("Finish reason:", response.finish_reason)
        except Exception as e:
            print("Status: FAILED")
            print("Error:", str(e))


if __name__ == "__main__":
    main()
