from collections.abc import Mapping


_PRIVATE_REASONING_FIELDS = {
    "reasoning",
    "reasoning_content",
    "reasoning_text",
    "thought",
    "thoughts",
}


def without_reasoning_traces(value):
    if isinstance(value, Mapping):
        return {
            key: without_reasoning_traces(item)
            for key, item in value.items()
            if str(key).casefold() not in _PRIVATE_REASONING_FIELDS
        }
    if isinstance(value, (list, tuple)):
        return [without_reasoning_traces(item) for item in value]
    return value
