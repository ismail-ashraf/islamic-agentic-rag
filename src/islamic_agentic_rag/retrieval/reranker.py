from transformers import AutoModelForSequenceClassification,AutoTokenizer
import torch 
import logging

logger = logging.getLogger(__name__)


class Reranker:
  def __init__(self)->None:
    self.tokenizer = AutoTokenizer.from_pretrained("NAMAA-Space/GATE-Reranker-V1")
    self.model = AutoModelForSequenceClassification.from_pretrained(
      "NAMAA-Space/GATE-Reranker-V1"
    )
    self.device = "cuda" if torch.cuda.is_available() else "cpu"
    self.model.to(self.device)
    self.model.eval()

  
  def reranking(self,query:str , retrieved_docs:list[str] , top_k : int = 5):
    if not retrieved_docs:
      return []
    try :
      pairs = [[query,doc] for doc in retrieved_docs]
      with torch.inference_mode():
        inputs = self.tokenizer(pairs , padding=True , truncation=True , return_tensors="pt" , max_length=2048).to(self.device)
        scores = self.model(**inputs).logits.view(-1).float()
      
      ranked = sorted(
            zip(scores.tolist(), range(len(retrieved_docs)), retrieved_docs),
            key=lambda item: item[0],
            reverse=True,
        )[:top_k]

      return [
          {"index": idx, "score": score, "document": doc}
          for score, idx, doc in ranked
        ]

    except Exception:
      logger.exception("Reranker Failed")
      raise


