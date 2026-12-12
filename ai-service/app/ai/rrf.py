
class ReciprocalRankFusion:

    def __init__(self, k: int = 60):
        self.k = k

    def _normalize_vector_results(self, results: dict) -> list[dict]:

        normalized = []

        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]

        for chunk_id, text, metadata in zip(
            ids, documents, metadatas
        ):
            if text is None:
                continue

            normalized.append({
                "id": chunk_id,
                "text": text,
                "metadata": metadata or {}
            })

        return normalized

    def fuse(
        self,
        bm25_results: list[dict],
        vector_results: dict
    ) -> list[dict]:

        vector_documents = self._normalize_vector_results(
            vector_results
        )

        fused_results = {}

        # 1. Process BM25 results
        for rank, document in enumerate(bm25_results, start=1):

            chunk_id = document["id"]

            if chunk_id not in fused_results:
                fused_results[chunk_id] = {
                    "id": chunk_id,
                    "text": document["text"],
                    "metadata": document.get("metadata", {}),
                    "rrf_score": 0.0,
                    "bm25_rank": None,
                    "vector_rank": None
                }

            fused_results[chunk_id]["rrf_score"] += (
                1 / (self.k + rank)
            )

            fused_results[chunk_id]["bm25_rank"] = rank

        # 2. Process vector results
        for rank, document in enumerate(
            vector_documents, start=1
        ):

            chunk_id = document["id"]

            if chunk_id not in fused_results:
                fused_results[chunk_id] = {
                    "id": chunk_id,
                    "text": document["text"],
                    "metadata": document.get("metadata", {}),
                    "rrf_score": 0.0,
                    "bm25_rank": None,
                    "vector_rank": None
                }

            fused_results[chunk_id]["rrf_score"] += (
                1 / (self.k + rank)
            )

            fused_results[chunk_id]["vector_rank"] = rank

        # 3. Sort by combined RRF score
        ranked_results = sorted(
            fused_results.values(),
            key=lambda document: document["rrf_score"],
            reverse=True
        )

        return ranked_results


if __name__ == "__main__":

    # 1. Sample results from BM25
    bm25_results = [
        {
            "id": "A",
            "text": "Chunk A",
            "metadata": {},
            "score": 8.5
        },
        {
            "id": "B",
            "text": "Chunk B",
            "metadata": {},
            "score": 6.2
        },
        {
            "id": "C",
            "text": "Chunk C",
            "metadata": {},
            "score": 4.1
        }
    ]

    # 2. Sample results from Vector Search (ChromaDB format)
    vector_results = {
        "ids": [["B", "D", "A"]],
        "documents": [[
            "Chunk B",
            "Chunk D",
            "Chunk A"
        ]],
        "metadatas": [[
            {},
            {},
            {}
        ]],
        "distances": [[0.09, 0.13, 0.18]]
    }

    # 3. Create RRF object
    rrf = ReciprocalRankFusion(k=60)

    # 4. Combine both result lists
    fused_results = rrf.fuse(
        bm25_results,
        vector_results
    )

    # 5. Print final results
    print("\n========== RRF RESULTS ==========")

    for rank, result in enumerate(fused_results, start=1):

        print(f"\nFinal Rank: {rank}")
        print("Chunk ID:", result["id"])
        print("RRF Score:", round(result["rrf_score"], 6))
        print("BM25 Rank:", result["bm25_rank"])
        print("Vector Rank:", result["vector_rank"])

    # 6. Basic correctness checks
    assert len(fused_results) == 4

    assert fused_results[0]["id"] == "B"
    assert fused_results[1]["id"] == "A"
    assert fused_results[2]["id"] == "D"
    assert fused_results[3]["id"] == "C"

    assert fused_results[0]["bm25_rank"] == 2
    assert fused_results[0]["vector_rank"] == 1

    print("\nAll RRF tests passed!")
