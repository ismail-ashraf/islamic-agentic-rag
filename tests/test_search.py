import asyncio
from islamic_agentic_rag.retrieval.vector_store import VectorStore

# عدّل الاستيراد ده لاسم الكلاس والملف الفعلي عندك في المشروع
from islamic_agentic_rag.retrieval.embedding_sentence_transformer import LocalGemmaEmbeddingModel  # مثال

PERSIST_DIR = (
    "/content/islamic-agentic-rag/src/islamic_agentic_rag/ingestion/data/retrieval"
)
COLLECTION_NAME = "stories_of_prophets"


async def main() -> None:
    embedding_model = LocalGemmaEmbeddingModel()
    store = VectorStore(
        persist_directory=PERSIST_DIR,
        embedding_model=embedding_model,
        collection_name=COLLECTION_NAME,
    )

    query = "إدريس عليه السلام: ما الاسم الآخر لإدريس في النص، وفي أي سماء مرّ به النبي صلى الله عليه وسلم في حديث الإسراء؟"
    print("Query : ",query)
    results = await store.search(query=query, n_results=3)

    ids = results["ids"][0]
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    distances = results["distances"][0]

    print("Count:", store.collection.count())
    for i in range(len(ids)):
        print("-" * 50)
        print("ID:", ids[i])
        print("Distance:", distances[i])
        print("Metadata:", metas[i])
        print("Text:", docs[i][:1200])


if __name__ == "__main__":
    asyncio.run(main())


