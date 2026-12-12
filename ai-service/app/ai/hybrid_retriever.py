
from app.ai.bm25_retriever import BM25Retriever
from app.ai.retriever import Retriever
from app.ai.rrf import ReciprocalRankFusion


class HybridRetriever:

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        vector_retriever: Retriever,
        rrf: ReciprocalRankFusion
    ):
        self.bm25_retriever = bm25_retriever
        self.vector_retriever = vector_retriever
        self.rrf = rrf

    def retrieve(
        self,
        question: str,
        top_k: int = 5,
        candidate_k: int = 10
    ) -> list[dict]:

        # Step 1: Retrieve keyword-based results
        bm25_results = self.bm25_retriever.retrieve(
            question,
            top_k=candidate_k
        )

        # Step 2: Retrieve semantic results
        vector_results = self.vector_retriever.retrieve(
            question,
            top_k=candidate_k
        )

        # Step 3: Combine both rankings using RRF
        hybrid_results = self.rrf.fuse(
            bm25_results,
            vector_results
        )

        # Step 4: Return only the final top-k chunks
        return hybrid_results[:top_k]
