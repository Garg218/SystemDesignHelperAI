from app.ai.embedding_service import EmbeddingService
from app.ai.vector_store import VectorStore
from app.ai.retriever import Retriever
from app.ai.bm25_retriever import BM25Retriever
from app.ai.rrf import ReciprocalRankFusion


def display_bm25_results(results):

    print("\n========== BM25 RESULTS ==========")

    for rank, result in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print("Chunk ID:", result["id"])
        print("BM25 Score:", round(result["score"], 6))
        print("Text:", result["text"][:200])


def display_vector_results(results):

    print("\n========== VECTOR RESULTS ==========")

    ids = results.get("ids", [[]])[0]
    documents = results.get("documents", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for rank, (chunk_id, text, distance) in enumerate(
        zip(ids, documents, distances), start=1
    ):
        print(f"\nRank: {rank}")
        print("Chunk ID:", chunk_id)
        print("Vector Distance:", round(distance, 6))
        print("Text:", text[:200])


def display_hybrid_results(results):

    print("\n========== HYBRID RESULTS ==========")

    for rank, result in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print("Chunk ID:", result["id"])
        print("RRF Score:", round(result["rrf_score"], 6))
        print("BM25 Rank:", result["bm25_rank"])
        print("Vector Rank:", result["vector_rank"])
        print("Text:", result["text"][:200])


def main():

    question = "How does Kafka handle message delivery?"

    # Initialize components
    embedding_service = EmbeddingService()
    vector_store = VectorStore()

    vector_retriever = Retriever(
        embedding_service,
        vector_store
    )

    bm25_retriever = BM25Retriever()
    rrf = ReciprocalRankFusion(k=60)

    # Build BM25 index from the same corpus as vector search
    documents = vector_store.get_all_documents()
    bm25_retriever.build_index(documents)

    # Run BM25 once
    bm25_results = bm25_retriever.retrieve(
        question,
        top_k=10
    )

    # Run vector search once
    vector_results = vector_retriever.retrieve(
        question,
        top_k=10
    )

    # Fuse the two rankings
    hybrid_results = rrf.fuse(
        bm25_results,
        vector_results
    )[:5]

    # Display all three
    print("\nQuestion:", question)

    display_bm25_results(bm25_results[:5])
    display_vector_results(vector_results)
    display_hybrid_results(hybrid_results)


if __name__ == "__main__":
    main()
