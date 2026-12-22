import asyncio
import logging
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class LocalGemmaEmbeddingModel:
    def __init__(
        self,
        model_name: str = "google/embeddinggemma-300m",
        device: str | None = None,
        output_dim: int | None = 768,
    ):
        self.model_name = model_name
        self.output_dim = output_dim
        self.model = SentenceTransformer(model_name, device=device)

    def _encode_sync(self, texts: list[str], normalize: bool = True) -> list[list[float]]:
        kwargs = {"normalize_embeddings": normalize, "show_progress_bar": False}
        if self.output_dim is not None:
            kwargs["truncate_dim"] = self.output_dim
        vectors = self.model.encode(texts, **kwargs)
        return np.asarray(vectors, dtype=np.float32).tolist()

    async def embedding_human_query(self, human_query: str) -> list[float]:
        if not human_query or not human_query.strip():
            raise ValueError("Human query Cannot Be Empty")
        try:
            vecs = await asyncio.to_thread(self._encode_sync, [human_query])
            return vecs[0]
        except Exception:
            logger.exception("Embedding Human Query Failed")
            raise

    async def embedding_chunks(self, chunk: str) -> list[float]:
        if not chunk or not chunk.strip():
            raise ValueError("Chunk Cannot Be Empty")
        try:
            vecs = await asyncio.to_thread(self._encode_sync, [chunk])
            return vecs[0]
        except Exception:
            logger.exception("Embedding Chunk Failed")
            raise

    async def embedding_chunks_batch(self, chunks: list[str]) -> list[list[float]]:
        if not chunks:
            raise ValueError("Chunks cannot be empty")
        try:
            return await asyncio.to_thread(self._encode_sync, chunks)
        except Exception:
            logger.exception("Batch Embedding Failed")
            raise

    def close(self) -> None:
        del self.model

