from islamic_agentic_rag.config.configrations import settings
from islamic_agentic_rag.retrieval.embedding_sentence_transformer import BGEEmbeddingModel
from islamic_agentic_rag.retrieval.document_loader import DocumentLoader
from islamic_agentic_rag.retrieval.tashkel_normalizer import TashkeelNormalizer
from islamic_agentic_rag.retrieval.vector_store import VectorStore
from islamic_agentic_rag.retrieval.chunks import Chunker
import logging
import asyncio

logger = logging.getLogger(__name__)

async def main():
    document_loader = DocumentLoader()

    tashkeel_normalizer = TashkeelNormalizer()

    chunker = Chunker()

    embedding_model = BGEEmbeddingModel()

    vector_store = VectorStore(
        persist_directory=settings.RETRIEVAL_PERSIST_DIRECTORY,
        embedding_model=embedding_model,
    )

    try :
        paragraphs = document_loader.load_docx(
            settings.DATA_FILE_PATH
        )

        normalized_paragraphs = [
            tashkeel_normalizer.remove_tashkeel(paragraph)
            for paragraph in paragraphs
        ]

        chunks = chunker.split_into_chunks(
            normalized_paragraphs=normalized_paragraphs
        )

        lengths = [
            len(c.page_content if hasattr(c, "page_content") else c)
            for c in chunks
        ]
        print(f"count: {len(lengths)} | min: {min(lengths)} | max: {max(lengths)} | avg: {sum(lengths) / len(lengths):.1f}")
        print("under 100 chars:", sum(1 for x in lengths if x < 100))

        storing = await vector_store.store(
            chunks=chunks
        )

        return storing


    except Exception:
        logger.exception("Ingest Script Failed")
        raise

    finally:
        embedding_model.close()


if __name__ == "__main__":
    asyncio.run(main())
