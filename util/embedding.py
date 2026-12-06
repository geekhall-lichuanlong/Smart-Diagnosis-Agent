"""Embedding API used by the MedChain retrieval components."""

from typing import Sequence

from util.config import model_client, require_env


def llm_embedding(text: str) -> Sequence[float]:
    model = require_env("EMBEDDING_MODEL")
    response = model_client("EMBEDDING").embeddings.create(input=str(text), model=model)
    return response.data[0].embedding
