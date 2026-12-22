from google import genai
from google.genai.types import EmbedContentResponse
import logging
from google.genai import types


logger = logging.getLogger(__name__)

class EmbeddingModel:
    def __init__(self , model_name , api_key):
        self.model_name = model_name
        self.client = genai.Client(api_key=api_key)

    async def embedding_human_query(self , human_query:str) -> EmbedContentResponse:
        if not human_query or not human_query.strip():
            raise ValueError("Human query Cannot Be Empty")

        try :
            response = await self.client.aio.models.embed_content(
                model = self.model_name,
                contents=human_query,
                config=types.EmbedContentConfig(
                    output_dimensionality=768
                )
            )

            return response

        except Exception:
            logger.exception(
                "Embedding Human Query Failed",
            )
            raise


    async def embedding_chunks(self,chunk):
        if not chunk or not chunk.strip():
            raise ValueError("Chunk Cannot Be Empty")

        try:

            embeddings = await self.client.aio.models.embed_content(
                model = self.model_name,
                contents=chunk,
                config=types.EmbedContentConfig(
                    output_dimensionality=768
                )
            )

            return embeddings

        except Exception:
            logger.exception(
                "Embedding Chunk Failed",
            )
            raise

    async def embedding_chunks_batch(self,chunks: list[str]) -> list[list[float| int]]:

        if not chunks:
            raise ValueError("Chunks cannot be empty")

        try:
            contents = [
                types.Content(
                    parts=[types.Part.from_text(text=chunk)]
                )
                for chunk in chunks
            ]

            response = await self.client.aio.models.embed_content(
                model=self.model_name,
                contents=contents,
                config=types.EmbedContentConfig(
                    output_dimensionality=768
                )
            )

            return [
                list(embedding.values) #type:ignore
                for embedding in response.embeddings
            ]

        except Exception:
            logger.exception("Batch Embedding Failed")
            raise

    def close(self):
        self.client.close()