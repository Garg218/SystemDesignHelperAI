
import hashlib
import chromadb


class EmbeddingCache:

    def __init__(self, path="./chroma_db"):

        self.client = chromadb.PersistentClient(
            path=path
        )

        self.collection = (
            self.client.get_or_create_collection(
                name="embedding_cache"
            )
        )

    def calculate_cache_key(
        self,
        chunk_hash: str,
        embedding_config_hash: str
    ) -> str:

        raw_key = (
            f"{embedding_config_hash}:{chunk_hash}"
        )

        return hashlib.sha256(
            raw_key.encode("utf-8")
        ).hexdigest()

    def get_many(
        self,
        chunk_hashes: list[str],
        embedding_config_hash: str
    ) -> dict:

        if not chunk_hashes:
            return {}

        keys = [
            self.calculate_cache_key(
                chunk_hash,
                embedding_config_hash
            )
            for chunk_hash in chunk_hashes
        ]

        result = self.collection.get(
            ids=list(set(keys)),
            include=["embeddings"]
        )

        embeddings = result["embeddings"]

        if embeddings is None:
            return {}

        return {
            key: (
                embedding.tolist()
                if hasattr(embedding, "tolist")
                else list(embedding)
            )
            for key, embedding in zip(
                result["ids"],
                embeddings
            )
        }

    def put_many(
        self,
        chunks: list[str],
        chunk_hashes: list[str],
        embeddings: list,
        embedding_config_hash: str
    ):

        if not chunks:
            return

        keys = [
            self.calculate_cache_key(
                chunk_hash,
                embedding_config_hash
            )
            for chunk_hash in chunk_hashes
        ]

        self.collection.upsert(
            ids=keys,
            documents=chunks,
            embeddings=embeddings,
            metadatas=[
                {
                    "chunk_hash": chunk_hash,
                    "embedding_config_hash": (
                        embedding_config_hash
                    )
                }
                for chunk_hash in chunk_hashes
            ]
        )
