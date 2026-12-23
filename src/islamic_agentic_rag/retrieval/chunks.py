from langchain_text_splitters import RecursiveCharacterTextSplitter
import logging

logger = logging.getLogger(__name__)


class Chunker:
    def __init__(
        self,
        chunk_size: int = 1200,
        chunk_overlap: int = 180,
        min_chunk_chars: int = 200,
    ):
        self.min_chunk_chars = min_chunk_chars
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", "، ", " ", ""],
        )

    def split_into_chunks(self, normalized_paragraphs: list[str]) -> list[str]:
        if not normalized_paragraphs:
            raise ValueError("Content cannot be empty")

        try:
            cleaned = [p.strip() for p in normalized_paragraphs if p and p.strip()]
            if not cleaned:
                raise ValueError("Content cannot be empty after stripping")

            merged_doc = "\n\n".join(cleaned)
            raw_chunks = self.text_splitter.split_text(merged_doc)

            chunks: list[str] = []
            for piece in raw_chunks:
                piece = piece.strip()
                if not piece:
                    continue
                if chunks and len(piece) < self.min_chunk_chars and len(chunks[-1]) + len(piece) + 2 <= self.text_splitter._chunk_size:
                    chunks[-1] = f"{chunks[-1]}\n\n{piece}"
                else:
                    chunks.append(piece)

            return chunks

        except Exception:
            logger.exception("Chunk splitting failed")
            raise
