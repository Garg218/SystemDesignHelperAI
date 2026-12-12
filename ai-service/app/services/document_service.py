
import hashlib
import json


class DocumentService:

    EMBEDDING_MODEL = "gemini-embedding-001"
    EMBEDDING_DIMENSIONS = 3072
    EMBEDDING_TASK_TYPE = "RETRIEVAL_DOCUMENT"
    CHUNKER_VERSION = "v1"

    def __init__(
        self,
        chunker,
        embedding_service,
        vector_store,
        embedding_cache
    ):
        self.chunker = chunker
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.embedding_cache = embedding_cache

    @staticmethod
    def hash_json(data: dict) -> str:
        encoded = json.dumps(
            data,
            sort_keys=True
        ).encode("utf-8")

        return hashlib.sha256(encoded).hexdigest()

    def calculate_hash(self, content: bytes) -> str:
        return hashlib.sha256(content).hexdigest()

    def calculate_chunk_hash(self, chunk: str) -> str:
        return hashlib.sha256(
            chunk.encode("utf-8")
        ).hexdigest()

    def calculate_chunking_config_hash(self) -> str:
        return self.hash_json({
            "chunker": type(self.chunker).__name__,
            "chunk_size": self.chunker.chunk_size,
            "overlap": self.chunker.overlap,
            "chunker_version": self.CHUNKER_VERSION
        })

    def calculate_embedding_config_hash(self) -> str:
        return self.hash_json({
            "embedding_model": self.EMBEDDING_MODEL,
            "embedding_dimensions": self.EMBEDDING_DIMENSIONS,
            "embedding_task_type": self.EMBEDDING_TASK_TYPE
        })

    def calculate_index_config_hash(self) -> str:
        # Retained for compatibility with old records.
        return self.hash_json({
            "chunker": type(self.chunker).__name__,
            "chunk_size": self.chunker.chunk_size,
            "overlap": self.chunker.overlap,
            "chunker_version": self.CHUNKER_VERSION,
            "embedding_model": self.EMBEDDING_MODEL
        })

    def can_reuse_old_embeddings(
        self,
        metadata: dict,
        new_embedding_config_hash: str
    ) -> bool:

        old_embedding_hash = metadata.get(
            "embedding_config_hash"
        )

        if old_embedding_hash is not None:
            return (
                old_embedding_hash
                == new_embedding_config_hash
            )

        # Legacy metadata has only index_config_hash.
        # Permit reuse only when the legacy config
        # matches the currently configured pipeline.
        #
        # This is conservative: changing chunking
        # settings on a legacy record forces fresh
        # embeddings during the migration.
        return (
            metadata.get("index_config_hash")
            == self.calculate_index_config_hash()
        )

    def index_document(
        self,
        document_id: str,
        filename: str,
        content: bytes
    ):

        # STEP 1: Calculate all configuration hashes
        new_document_hash = self.calculate_hash(content)

        new_chunking_hash = (
            self.calculate_chunking_config_hash()
        )

        new_embedding_hash = (
            self.calculate_embedding_config_hash()
        )

        new_index_hash = (
            self.calculate_index_config_hash()
        )

        # STEP 2: Check existing document
        existing = self.vector_store.get_document(
            document_id
        )

        document_exists = bool(existing["ids"])

        old_metadata = {}

        if document_exists:
            old_metadata = existing["metadatas"][0] or {}

            same_document = (
                old_metadata.get("document_hash")
                == new_document_hash
            )

            old_chunking_hash = old_metadata.get(
                "chunking_config_hash"
            )

            old_embedding_hash = old_metadata.get(
                "embedding_config_hash"
            )

            # New metadata format
            if (
                old_chunking_hash is not None
                and old_embedding_hash is not None
            ):
                same_config = (
                    old_chunking_hash == new_chunking_hash
                    and old_embedding_hash == new_embedding_hash
                )

            else:
                # Legacy metadata format
                same_config = (
                    old_metadata.get("index_config_hash")
                    == new_index_hash
                )

            if same_document and same_config:
                return {
                    "document_id": document_id,
                    "status": "SKIPPED",
                    "message": "Document already indexed",
                    "reused_embeddings": 0,
                    "global_cache_hits": 0,
                    "new_embeddings_generated": 0
                }

        # STEP 3: Decode and split document
        text = content.decode("utf-8")

        chunks = [
            chunk
            for chunk in self.chunker.split(text)
            if chunk.strip()
        ]

        if not chunks:
            raise ValueError(
                "Document contains no text"
            )

        # STEP 4: Calculate hashes for new chunks
        chunk_hashes = [
            self.calculate_chunk_hash(chunk)
            for chunk in chunks
        ]

        # STEP 5: Load reusable old embeddings
        old_embeddings_by_hash = {}

        if document_exists:

            old_data = (
                self.vector_store.get_document_with_embeddings(
                    document_id
                )
            )

            old_documents = old_data["documents"]
            old_metadatas = old_data["metadatas"]
            old_embeddings = old_data["embeddings"]

            if old_embeddings is None:
                raise ValueError(
                    "Existing embeddings could not be loaded"
                )

            if not (
                len(old_documents)
                == len(old_metadatas)
                == len(old_embeddings)
            ):
                raise ValueError(
                    "Existing ChromaDB records are inconsistent"
                )

            for old_chunk, metadata, old_embedding in zip(
                old_documents,
                old_metadatas,
                old_embeddings
            ):
                if not self.can_reuse_old_embeddings(
                    metadata or {},
                    new_embedding_hash
                ):
                    continue

                chunk_hash = self.calculate_chunk_hash(
                    old_chunk
                )

                old_embeddings_by_hash[chunk_hash] = (
                    old_embedding.tolist()
                    if hasattr(old_embedding, "tolist")
                    else list(old_embedding)
                )


        # STEP 6: Identify unique chunks not already reusable
        new_chunks_by_hash = {}
        for chunk, chunk_hash in zip(chunks, chunk_hashes):
            if chunk_hash not in old_embeddings_by_hash:
                new_chunks_by_hash.setdefault(chunk_hash, chunk)

        # STEP 7: Look up missing embeddings in the global cache
        cache_keys = {
            chunk_hash: self.embedding_cache.calculate_cache_key(
                chunk_hash, new_embedding_hash
            )
            for chunk_hash in new_chunks_by_hash
        }
        cached_embeddings = self.embedding_cache.get_many(
            list(new_chunks_by_hash), new_embedding_hash
        ) if new_chunks_by_hash else {}

        # STEP 8: Batch-embed only global cache misses
        uncached_chunks_by_hash = {
            chunk_hash: chunk
            for chunk_hash, chunk in new_chunks_by_hash.items()
            if cache_keys[chunk_hash] not in cached_embeddings
        }
        uncached_hashes = list(uncached_chunks_by_hash)
        uncached_chunks = list(uncached_chunks_by_hash.values())
        new_embeddings = (
            self.embedding_service.embed_batch(uncached_chunks)
            if uncached_chunks else []
        )
        if len(new_embeddings) != len(uncached_chunks):
            raise ValueError("Embedding count does not match uncached chunk count")

        # STEP 9: Cache newly generated vectors
        if uncached_chunks:
            self.embedding_cache.put_many(
                chunks=uncached_chunks,
                chunk_hashes=uncached_hashes,
                embeddings=new_embeddings,
                embedding_config_hash=new_embedding_hash
            )

        # STEP 10: Reconstruct all vectors in document order
        new_embeddings_by_hash = {
            chunk_hash: cached_embeddings[cache_key]
            for chunk_hash, cache_key in cache_keys.items()
            if cache_key in cached_embeddings
        }
        new_embeddings_by_hash.update(zip(uncached_hashes, new_embeddings))

        embeddings = [
            old_embeddings_by_hash[chunk_hash]
            if chunk_hash in old_embeddings_by_hash
            else new_embeddings_by_hash[chunk_hash]
            for chunk_hash in chunk_hashes
        ]
        reused_count = sum(
            chunk_hash in old_embeddings_by_hash
            for chunk_hash in chunk_hashes
        )
        cached_count = sum(
            chunk_hash not in old_embeddings_by_hash
            and cache_keys.get(chunk_hash) in cached_embeddings
            for chunk_hash in chunk_hashes
        )
        embedded_count = len(uncached_chunks)

        # STEP 9: Build IDs and metadata
        ids = []
        metadatas = []

        for i, chunk in enumerate(chunks):

            chunk_id = f"{document_id}_chunk_{i}"

            metadata = {
                "document_id": document_id,
                "source": filename,
                "chunk_index": i,
                "document_hash": new_document_hash,
                "chunk_hash": chunk_hashes[i],
                "chunking_config_hash": new_chunking_hash,
                "embedding_config_hash": new_embedding_hash,
                "index_config_hash": new_index_hash,
                "chunking_strategy": type(self.chunker).__name__,
                "chunk_size": self.chunker.chunk_size,
                "chunk_overlap": self.chunker.overlap,
                "embedding_model": self.EMBEDDING_MODEL
            }

            ids.append(chunk_id)
            metadatas.append(metadata)

        # STEP 10: Replace old records
        # Learning implementation: not atomic.
        if document_exists:
            self.vector_store.delete_document(
                document_id
            )

        self.vector_store.add_documents(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas
        )

        # STEP 11: Return result
        return {
            "document_id": document_id,
            "status": (
                "UPDATED" if document_exists else "CREATED"
            ),
            "total_chunks": len(chunks),
            "reused_embeddings": reused_count,
            "global_cache_hits": cached_count,
            "new_embeddings_generated": embedded_count,
            "document_hash": new_document_hash,
            "chunking_config_hash": new_chunking_hash,
            "embedding_config_hash": new_embedding_hash
        }
    def delete_document(self, document_id: str):

    # Check whether the document exists
     existing = self.vector_store.get_document(
        document_id
     )

     if not existing["ids"]:
        raise ValueError(
            f"Document '{document_id}' not found"
        )

     # Delete all chunks from ChromaDB
     deleted_chunks = len(existing["ids"])

     self.vector_store.delete_document(
         document_id
     )

     return {
        "document_id": document_id,
        "status": "DELETED",
        "deleted_chunks": deleted_chunks
     }
