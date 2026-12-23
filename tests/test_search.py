import asyncio
from islamic_agentic_rag.retrieval.vector_store import VectorStore

# عدّل الاستيراد ده لاسم الكلاس والملف الفعلي عندك في المشروع
from islamic_agentic_rag.retrieval.embedding_sentence_transformer import (
    BGEEmbeddingModel,
)

PERSIST_DIR = (
    "/content/islamic-agentic-rag/src/islamic_agentic_rag/ingestion/data/retrieval"
)
COLLECTION_NAME = "stories_of_prophets"
TOP_K = 3

EVAL_DATASET = [
    {
        "id": "q01",
        "expected_ids": [
            "stories_of_prophets_75_eb9d957c0726",
            "stories_of_prophets_78_0e16511bcf8d",
        ],
        "expected_chunks": [75, 78],
        "question": "ما العلاقة بين إدريس وخنوخ بحسب المقاطع المستخرجة؟",
    },
    {
        "id": "q02",
        "expected_ids": ["stories_of_prophets_75_eb9d957c0726"],
        "expected_chunks": [75],
        "question": "ما الآية التي استُهل بها ذكر إدريس عليه السلام في النص؟",
    },
    {
        "id": "q03",
        "expected_ids": ["stories_of_prophets_76_7cfabc0fc5ef"],
        "expected_chunks": [76],
        "question": "بماذا رُبط قوله تعالى ورفعناه مكانا عليا في حديث الإسراء؟",
    },
    {
        "id": "q04",
        "expected_ids": ["stories_of_prophets_77_662ef583154b"],
        "expected_chunks": [77],
        "question": "ما الذي ذكره النص عن قول ابن أبي نجيح عن مجاهد في رفع إدريس؟",
    },
    {
        "id": "q05",
        "expected_ids": ["stories_of_prophets_64_492271aaf9f4"],
        "expected_chunks": [64],
        "question": "ماذا ذكر أهل التواريخ والسير عن موقف آدم من مقتل هابيل؟",
    },
    {
        "id": "q06",
        "expected_ids": ["stories_of_prophets_65_333d9441a3bc"],
        "expected_chunks": [65],
        "question": "من هو ابل بحسب المقطع المذكور؟",
    },
    {
        "id": "q07",
        "expected_ids": ["stories_of_prophets_74_87120eea4aee"],
        "expected_chunks": [74],
        "question": "ما المدينتان المذكورتان في المقطع رقم 74؟",
    },
    {
        "id": "q08",
        "expected_ids": ["stories_of_prophets_380_9bf44fa8befa"],
        "expected_chunks": [380],
        "question": "ما الخلاف المذكور في بداية قصة ذي الكفل؟",
    },
    {
        "id": "q09",
        "expected_ids": ["stories_of_prophets_675_f17cff43cb7e"],
        "expected_chunks": [675],
        "question": "في أي سورة ورد ذكر اليسع مع الأنبياء بحسب المقطع؟",
    },
    {
        "id": "q10",
        "expected_ids": ["stories_of_prophets_795_df1a1de21ee6"],
        "expected_chunks": [795],
        "question": "ما الصفة التي غلبت على يحيى عليه السلام في هذا المقطع؟",
    },
]


async def main() -> None:
    embedding_model = BGEEmbeddingModel()
    store = VectorStore(
        persist_directory=PERSIST_DIR,
        embedding_model=embedding_model,
        collection_name=COLLECTION_NAME,
    )

    print("Collection:", COLLECTION_NAME)
    print("Count:", store.collection.count())
    print("Top-K:", TOP_K)
    print("=" * 60)

    hits = 0
    mrr_sum = 0.0

    for item in EVAL_DATASET:
        qid = item["id"]
        query = item["question"]
        expected_ids = set(item["expected_ids"])

        results = await store.search(query=query, n_results=TOP_K)

        ids = results["ids"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]

        retrieved_chunks = [m.get("chunk_index") for m in metas]

        # حساب أول رتبة ظهر فيها ID صحيح (للـ Hit@K و MRR)
        first_rank = None
        for rank, doc_id in enumerate(ids, start=1):
            if doc_id in expected_ids:
                first_rank = rank
                break

        is_hit = first_rank is not None
        if is_hit:
            hits += 1
            mrr_sum += 1.0 / first_rank

        status = f"HIT (rank {first_rank})" if is_hit else "MISS"
        print(f"[{qid}] {status}")
        print(f"  Q: {query}")
        print(f"  Expected Chunks: {item['expected_chunks']} | Retrieved: {retrieved_chunks}")
        print(f"  Expected IDs: {sorted(expected_ids)}")
        for i in range(len(ids)):
            print(
                f"    #{i+1} chunk={metas[i].get('chunk_index')} | dist={distances[i]:.4f} | id={ids[i]}"
            )
        print("-" * 60)

    total = len(EVAL_DATASET)
    print("=" * 60)
    print(f"Model: {embedding_model.__class__.__name__}")
    print(f"Hit@{TOP_K}: {hits}/{total} ({hits / total:.2%})")
    print(f"MRR@{TOP_K}: {mrr_sum / total:.4f}")


if __name__ == "__main__":
    asyncio.run(main())
