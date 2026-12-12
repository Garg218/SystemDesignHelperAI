import chromadb


class VectorStore:

    # def __init__(self):
    #     self.client = chromadb.PersistentClient(
    #         path="./chroma_db"
    #     )

    #     self.collection = self.client.get_or_create_collection(
    #         name="system_design",
    #         configuration={
    #     "hnsw": {
    #         "space": "cosine"
    #     }
    #     }
    #     )

    # def add_documents(
    #     self,
    #     ids,
    #     documents,
    #     embeddings,
    #     metadatas=None
    # ):
    #     existing = self.collection.get(
    #         ids=ids
    #     )

    #     existing_ids = set(existing["ids"])

    #     new_ids = []
    #     new_documents = []
    #     new_embeddings = []
    #     new_metadatas = []

    #     for i, id in enumerate(ids):

    #         if id in existing_ids:
    #             continue

    #         new_ids.append(id)
    #         new_documents.append(documents[i])
    #         new_embeddings.append(embeddings[i])

    #         if metadatas:
    #             new_metadatas.append(metadatas[i])

    #     if not new_ids:
    #         return {
    #             "added": 0,
    #             "skipped": len(ids)
    #         }

    #     self.collection.add(
    #         ids=new_ids,
    #         documents=new_documents,
    #         embeddings=new_embeddings,
    #         metadatas=new_metadatas if metadatas else None
    #     )

    #     return {
    #         "added": len(new_ids),
    #         "skipped": len(ids) - len(new_ids)
    #     }


    
    # def search(self, query_embedding, top_k=3):

    #     return self.collection.query(
    #         query_embeddings=[query_embedding],
    #         n_results=top_k
    #     )

    # def get_existing_ids(self, ids):

    #     existing = self.collection.get(
    #         ids=ids
    #     )

    #     return set(existing["ids"])    


    def __init__(self):
        self.client = chromadb.PersistentClient(
            path="./chroma_db"
        )

        self.collection = self.client.get_or_create_collection(
            name="system_design"
        )

    def get_document(self, document_id: str):

        return self.collection.get(
            where={
                "document_id": document_id
            },
            include=["documents", "metadatas"]
        )

    def delete_document(self, document_id: str):

        existing = self.get_document(document_id)

        if existing["ids"]:
            self.collection.delete(
                ids=existing["ids"]
            )

    def add_documents(
        self,
        ids,
        documents,
        embeddings,
        metadatas
    ):

        self.collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

    def search(self, query_embedding, top_k=3):

        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

    def get_document_with_embeddings(self, document_id: str):

       return self.collection.get(
          where={"document_id": document_id},
          include=[
            "documents",
            "metadatas",
            "embeddings"
          ]
        )

    def get_all_documents(self, batch_size: int = 500):
     """
     Fetch all stored chunks from ChromaDB in batches.

     Returns a list of dictionaries containing:
     - id
     - text
    - metadata
     """

     total_count = self.collection.count()

     all_documents = []

     for offset in range(0, total_count, batch_size):

        results = self.collection.get(
            limit=batch_size,
            offset=offset,
            include=["documents", "metadatas"]
        )

        ids = results["ids"]
        documents = results["documents"] or []
        metadatas = results["metadatas"] or []

        for chunk_id, text, metadata in zip(
            ids, documents, metadatas
        ):
            if text is None:
                continue

            all_documents.append({
                "id": chunk_id,
                "text": text,
                "metadata": metadata or {}
            })

     return all_documents

vector_store = VectorStore()

documents = vector_store.get_all_documents()

print("Total chunks:", len(documents))

for document in documents[:3]:
    print("\nID:", document["id"])
    print("Text:", document["text"][:200])
    print("Metadata:", document["metadata"])    