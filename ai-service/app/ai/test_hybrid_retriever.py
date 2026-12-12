from app.ai.embedding_service import EmbeddingService
from app.ai.vector_store import VectorStore
from app.ai.retriever import Retriever
from app.ai.bm25_retriever import BM25Retriever
from app.ai.rrf import ReciprocalRankFusion
from app.ai.hybrid_retriever import HybridRetriever


def main():

    # 1. Initialize shared components
    embedding_service = EmbeddingService()
    vector_store = VectorStore()

    # 2. Initialize the vector retriever
    vector_retriever = Retriever(
        embedding_service=embedding_service,
        vector_store=vector_store
    )

    # 3. Build BM25 index using documents already stored in ChromaDB
    bm25_retriever = BM25Retriever()

    documents = vector_store.get_all_documents()

    print("Total documents fetched:", len(documents))

    bm25_retriever.build_index(documents)

    # 4. Initialize RRF
    rrf = ReciprocalRankFusion(k=60)

    # 5. Initialize HybridRetriever
    hybrid_retriever = HybridRetriever(
        bm25_retriever=bm25_retriever,
        vector_retriever=vector_retriever,
        rrf=rrf
    )

    # 6. Execute hybrid search
    question = "How does Kafka handle message delivery?"

    results = hybrid_retriever.retrieve(
        question=question,
        top_k=5,
        candidate_k=10
    )

    # 7. Display results
    print("\n========== HYBRID SEARCH RESULTS ==========")

    for rank, result in enumerate(results, start=1):
        print(f"\nFinal Rank: {rank}")
        print("Chunk ID:", result["id"])
        print("RRF Score:", round(result["rrf_score"], 6))
        print("BM25 Rank:", result["bm25_rank"])
        print("Vector Rank:", result["vector_rank"])
        print("Text:", result["text"][:300])
        print("Metadata:", result["metadata"])


if __name__ == "__main__":
    main()
