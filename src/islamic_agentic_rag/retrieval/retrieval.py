from islamic_agentic_rag.retrieval.vector_store import VectorStore
from islamic_agentic_rag.retrieval.reranker import Reranker
import logging

logger = logging.getLogger(__name__)


class Retriever:
  def __init__(self,vector_store : VectorStore , reranker : Reranker)-> None:
    self.vector_store = vector_store
    self.reranker = reranker


  async def retrieve(self,query:str ,n_results: int = 5):
    try : 
      raw = await self.vector_store.search(
        query = query
      )

      docs = raw["documents"][0]
      if not docs:
        return []

      metas = raw["metadatas"][0]
      ids = raw["ids"][0]
      distances = raw["distances"][0]

      ranked = self.reranker.reranking(query=query, retrieved_docs=docs)

      return [
        {
          "id": ids[idx],
          "document": doc,
          "metadata": metas[idx],
          "distance": distances[idx],
          "rerank_score": score,
        }
        for score, idx, doc in ranked[:n_results]
      ]
    
    except Exception:
      logger.exception("Retrieve Failed")
      raise