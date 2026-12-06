"""Read model-service settings from the caller's environment."""

import os
from functools import lru_cache

from openai import OpenAI


def require_env(name):
    value = os.getenv(name)
    if not value or not value.strip():
        raise RuntimeError(f"Set the {name} environment variable before running this workflow.")
    return value


@lru_cache(maxsize=16)
def _openai_client(base_url, api_key):
    return OpenAI(base_url=base_url, api_key=api_key)


def model_client(prefix):
    return _openai_client(
        require_env(f"{prefix}_BASE_URL"),
        require_env(f"{prefix}_API_KEY"),
    )


def chat_completion(prefix, messages, *, model=None, **kwargs):
    model = model or require_env(f"{prefix}_MODEL")
    response = model_client(prefix).chat.completions.create(
        model=model,
        messages=messages,
        **kwargs,
    )
    return response.choices[0].message.content
