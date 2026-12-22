from langchain_text_splitters import RecursiveCharacterTextSplitter
import logging

logger = logging.getLogger(__name__)


class Chunker:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1024,
            chunk_overlap=64
        )

    def split_into_chunks(self, normalized_paragraphs: list[str]) -> list[str]:
        if not normalized_paragraphs:
            raise ValueError("Content cannot be empty")

        try:

            chunks = []
            for chunk in normalized_paragraphs:
                chunking = self.text_splitter.split_text(chunk)
                chunks.extend(chunking)
            return chunks

        except Exception:
            logger.exception("Chunk splitting failed")
            raise

