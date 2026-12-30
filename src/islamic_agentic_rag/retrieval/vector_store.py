import hashlib
from typing import Any
import chromadb
import logging
from islamic_agentic_rag.retrieval.reranker import Reranker

logger = logging.getLogger(__name__)

class VectorStore:
    def __init__(self, persist_directory: str, embedding_model, collection_name: str = "stories_of_prophets"):
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.embedding_model = embedding_model
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        self.collection_name = collection_name

        logger.info(
            "VectorStore init | path=%s | collection=%s | count=%d",
            persist_directory,
            collection_name,
            self.collection.count(),
        )


    async def store(self, chunks: list[str], source: str = "stories_of_prophets", metadatas: list[dict[str, Any]] | None = None) -> int:
        try:
            if not chunks:
                raise ValueError("chunks must not be empty")

            ids = [
                f"{source}_{i}_{hashlib.sha256(f'{i}:{c}'.encode()).hexdigest()[:12]}"
                for i, c in enumerate(chunks)
            ]
            meta = metadatas or [{"source": source, "chunk_index": i} for i in range(len(chunks))]

            # print(len(chunks)) # 7699
            all_vectors = []
            batch_size = 100
            for i in range(0,len(chunks),batch_size):
                batch = chunks[i:i+batch_size]
                batch_vectors = await self.embedding_model.embedding_chunks_batch(batch)
                all_vectors.extend(batch_vectors)

            chroma_vector_store_batch = 2500
            for i in range(0,len(all_vectors),chroma_vector_store_batch):
                 end = i + chroma_vector_store_batch


                 self.collection.upsert(
                    ids=ids[i:end],
                    documents=chunks[i:end],
                    embeddings=all_vectors[i:end],#type:ignore
                    metadatas=meta[i:end],#type:ignore
                     )
            return len(chunks)
        except Exception:
            logger.exception("Storing The Embedding Failed")
            raise


    async def search(self, query: str, n_results: int = 5):
        # try:
        #     response = await self.embedding_model.embedding_human_query(query)
        #     query_vector = list(response.embeddings[0].values)
        #     return self.collection.query(
        #         query_embeddings=[query_vector],
        #         n_results=n_results
        #     )

        try :
            query_vector = await self.embedding_model.embedding_human_query(query)
            print("DEBUG emb:", type(query_vector), getattr(query_vector, "shape", None), len(query_vector) if hasattr(query_vector, "__len__") else query_vector)
            if not query_vector:
              raise ValueError("embedding_human_query returned an empty vector")
            if isinstance(query_vector[0],list):
              query_vector = query_vector[0]
            
            return self.collection.query(
                query_embeddings=[query_vector],
                n_results=n_results,
                include=["documents", "metadatas", "distances"]
            )

            

        except Exception:
            logger.exception("Search Failed")
            raise


    def get_collection_name(self, collection_name:str | None=None)-> str:
        return self.collection_name or collection_name