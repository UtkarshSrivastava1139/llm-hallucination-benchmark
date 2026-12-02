
from providers.factory import get_provider

providers = [
    "openrouter",
    "nvidia",
    "groq",
    "gemini"
]

for name in providers:
    try:
        provider = get_provider(name)
        print(f"{name.upper()}: INITIALIZED")
    except Exception as error:
        print(f"{name.upper()}: FAILED - {error}")
