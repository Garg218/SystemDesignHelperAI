import re
import hashlib
from rank_bm25 import BM25Okapi
from app.ai.vector_store import VectorStore

STOP_WORDS = {
    "what", "is", "the", "a", "an",
    "how", "does", "do", "in", "on",
    "of", "to", "for", "and", "or",
    "are", "was", "were", "with", "by"
}
def tokenize(text: str) -> list[str]:

    tokens = re.findall(
        r"[a-zA-Z0-9_]+(?:[./:=+-][a-zA-Z0-9_]+)*",
        text.lower()
    )

    return [
        token
        for token in tokens
        if token not in STOP_WORDS
    ]


class BM25Retriever:

    def __init__(self):
        self.bm25 = None
        self.documents = []

    def build_index(self, documents: list[dict]):
     """
     Build BM25 index after removing duplicate chunks.
     """

     unique_documents = []
     seen_hashes = set()

     for document in documents:

        text = document["text"]

        chunk_hash = document.get("metadata", {}).get("chunk_hash")

        # Generate hash if metadata does not contain chunk_hash.
        if not chunk_hash:
            chunk_hash = hashlib.sha256(
                text.encode("utf-8")
            ).hexdigest()

        # Skip duplicate chunks.
        if chunk_hash in seen_hashes:
            continue

        seen_hashes.add(chunk_hash)
        unique_documents.append(document)

     self.documents = unique_documents

     tokenized_documents = [
        tokenize(document["text"])
        for document in self.documents
     ]

     self.bm25 = BM25Okapi(tokenized_documents)

    #  print("Original chunks:", len(documents))
    #  print("Unique chunks:", len(self.documents))
    #  print("Duplicates removed:", len(documents) - len(self.documents))

    def inspect_duplicates(self, documents: list[dict]):
     """
     Display duplicate chunks based on chunk_hash.
     """

     hash_groups = {}

     for document in documents:
        text = document["text"]

        chunk_hash = document.get("metadata", {}).get("chunk_hash")

        if not chunk_hash:
            chunk_hash = hashlib.sha256(
                text.encode("utf-8")
            ).hexdigest()

        hash_groups.setdefault(chunk_hash, []).append(document)

     duplicates = {
        chunk_hash: group
        for chunk_hash, group in hash_groups.items()
        if len(group) > 1
     }

    #  print("\n========== DUPLICATE CHUNKS ==========")
    #  print("Total duplicate groups:", len(duplicates))

     for chunk_hash, group in duplicates.items():
        # print("\nChunk hash:", chunk_hash)
        # print("Occurrences:", len(group))

        for document in group:
            print("ID:", document["id"])
            # print("Source:", document.get("metadata", {}).get("source"))
            # print("Document ID:", document.get("metadata", {}).get("document_id"))
            # print("Text:", document["text"][:150])


    def retrieve(self, question: str, top_k: int = 3) -> list[dict]:
        """
        Retrieve the top K chunks using BM25.
        """

        if self.bm25 is None:
            raise RuntimeError(
                "BM25 index is not built. Call build_index() first."
            )

        tokenized_query = tokenize(question)

        scores = self.bm25.get_scores(tokenized_query)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True
        )

        results = []

        for index in ranked_indices[:top_k]:
            score = float(scores[index])

            # Ignore documents with no positive BM25 score.
            if score <= 0:
                continue
            document = self.documents[index]

            results.append({
                "id": document.get("id"),
                "text": document["text"],
                "metadata": document.get("metadata", {}),
                "score": float(scores[index])
            })

        return results

if __name__ == "__main__":

    # 1. Initialize VectorStore
    vector_store = VectorStore()

    # 2. Fetch chunks from ChromaDB
    documents = vector_store.get_all_documents()

    print("\n========== REDIS DOCUMENT CHECK ==========")

    redis_documents = [
      document
     for document in documents
     if "redis" in document["text"].lower()
     or "ttl" in document["text"].lower()
    ]

    print("Redis-related chunks found:", len(redis_documents))

    for document in redis_documents:
     print("\nID:", document["id"])
     print("Text:", document["text"][:300])
     print("Metadata:", document["metadata"])
     # print("\n========== ORIGINAL DATA ==========")
     # print("Total documents fetched:", len(documents))

    # 3. Initialize BM25 retriever
    bm25_retriever = BM25Retriever()

    # 4. Inspect duplicate chunks BEFORE building index
    bm25_retriever.inspect_duplicates(documents)

    # 5. Build BM25 index (duplicates removed internally)
    bm25_retriever.build_index(documents)

    # print("\n========== INDEX SUMMARY ==========")
    # print("BM25 index created successfully!")
    # print("Documents in BM25 index:", len(bm25_retriever.documents))

    # 6. Search
    
    test_cases = [
        {
            "question": "What is Retrieval Augmented Generation?",
            "expected_keywords": ["retrieval", "generation"]
        },
        {
            "question": "What is Kafka?",
            "expected_keywords": ["kafka", "producer", "consumer"]
        },
        {
            "question": "How does Redis TTL work?",
            "expected_keywords": ["redis", "ttl", "expiration"]
        }
    ]

    for test in test_cases:

        question = test["question"]
        expected_keywords = test["expected_keywords"]

        print(f"\n========== QUERY: {question} ==========")

        results = bm25_retriever.retrieve(question, top_k=5)

        if not results:
            print("No matching documents found.")
            continue

        for rank, result in enumerate(results, start=1):

            text = result["text"].lower()

            matched_keywords = [
                keyword for keyword in expected_keywords
                if keyword in text
            ]

            print(f"\nRank: {rank}")
            print("ID:", result["id"])
            print("Score:", round(result["score"], 4))
            print("Matched keywords:", matched_keywords)
            print("Text:", result["text"][:250])
