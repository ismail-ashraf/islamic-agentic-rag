import pyarabic.araby as araby
import logging

logger = logging.getLogger(__name__)

class TashkeelNormalizer:
    def remove_tashkeel(self,paragraphs:str)-> str:
        try:
            if not paragraphs or not paragraphs.strip():
                raise ValueError("Empty text provided")

            return araby.strip_tashkeel(text=paragraphs)

        except Exception:
            logger.exception("Tashkeel Normalizer failed")
            raise
