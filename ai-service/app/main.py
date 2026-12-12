from fastapi import FastAPI
from pydantic import BaseModel
from app.ai.gemini_service import GeminiService
from app.ai.embedding_service import EmbeddingService
from app.ai.similarity import cosine_similarity
from app.ai.vector_store import VectorStore
from app.ai.chunker import TextChunker
from app.ai.rag_service import RagService
from app.ai.retriever import Retriever
from app.ai.context_builder import ContextBuilder
from pathlib import Path
from fastapi import UploadFile, File, HTTPException
from app.services.document_service import DocumentService
from app.ai.chunkers.recursive_chunker import RecursiveChunker
from app.ai.chunkers.fixed_size_chunker import FixedSizeChunker
from app.ai.embedding_cache import EmbeddingCache
from app.ai.bm25_retriever import BM25Retriever
from app.ai.rrf import ReciprocalRankFusion
from app.ai.hybrid_retriever import HybridRetriever
app = FastAPI(
    title="System Design Helper AI",
    version="1.0.0"
)


embedding_cache = EmbeddingCache(
    path="./chroma_db"
)

gemini_service = GeminiService()
embedding_service = EmbeddingService()
vector_store = VectorStore()


# 1. Initialize vector retriever
vector_retriever = Retriever(
    embedding_service,
    vector_store
)


# 2. Build BM25 index from existing ChromaDB documents
bm25_retriever = BM25Retriever()
documents = vector_store.get_all_documents()
bm25_retriever.build_index(documents)

# 3. Initialize RRF
rrf = ReciprocalRankFusion(k=60)


# 4. Initialize HybridRetriever
hybrid_retriever = HybridRetriever(
    bm25_retriever=bm25_retriever,
    vector_retriever=vector_retriever,
    rrf=rrf
)


# 5. Initialize ContextBuilder
context_builder = ContextBuilder()


# 6. Initialize RagService using HybridRetriever
rag_service = RagService(
    hybrid_retriever,
    context_builder,
    gemini_service
)
chunker = RecursiveChunker(
    chunk_size=300,
    overlap=0
)
document_service = DocumentService(
    chunker=chunker,
    embedding_service=embedding_service,
    vector_store=vector_store,
    embedding_cache=embedding_cache
)

class RagRequest(BaseModel):
    question: str

class EmbeddingRequest(BaseModel):
    text: str

class AskRequest(BaseModel):
    question: str

class ChunkRequest(BaseModel):
    text: str

class DocumentRequest(BaseModel):
    document_id: str
    source: str
    text: str




@app.get("/api/v1/health")
def health():
    return {
        "status": "UP",
        "service": "System Design Helper AI"
    }


@app.post("/api/v1/ask")
def ask(request: AskRequest):

    answer = gemini_service.ask(
        request.question
    )

    return {
        "question": request.question,
        "answer": answer
    }

# @app.post("/api/v1/documents")
# def add_document(request: DocumentRequest):

#     chunks = chunker.split(request.text)

#     ids = []
#     documents = []
#     embeddings = []
#     metadatas = []

#     for i, chunk in enumerate(chunks):

#         chunk_id = f"{request.document_id}_chunk_{i}"

#         embedding = embedding_service.embed(chunk)

#         metadata = {
#             "document_id": request.document_id,
#             "source": request.source,
#             "chunk_index": i
#         }

#         ids.append(chunk_id)
#         documents.append(chunk)
#         embeddings.append(embedding)
#         metadatas.append(metadata)

#     result = vector_store.add_documents(
#         ids=ids,
#         documents=documents,
#         embeddings=embeddings,
#         metadatas=metadatas
#     )

#     return {
#         "document_id": request.document_id,
#         "total_chunks": len(chunks),
#         **result
#     }

texts=["hiiiiii","hellooooo"]

# @app.post("/api/v1/embeddings")
# def create_embedding(request: EmbeddingRequest):

#     text_vector = []

#     for text in texts:
#         vector = embedding_service.embed(text)
#         print(f"{text} -> {len(vector)} dimensions")
#         text_vector.append(vector)

#     query_vector = embedding_service.embed(request.text)

#     similarity_text = []

#     for text, vector in zip(texts, text_vector):
#         cosine = cosine_similarity(vector, query_vector)
#         similarity_text.append({"text": text, "score": cosine})
#         print(f"{text} -> {cosine:.4f}")

#     return {
#         "query": request.text,
#         "results": similarity_text,
#         "top k": sorted(similarity_text, key=lambda item: item["score"], reverse=True)

#     }


@app.post("/api/v1/embeddings")
def create_embedding(request: EmbeddingRequest):

    text_vector = []

    for text in texts:
        vector = embedding_service.embed(text)
        print(f"{text} -> {len(vector)} dimensions")
        text_vector.append(vector)

    query_vector = embedding_service.embed(request.text)

    vector_store.add_documents(
    ids=[f"doc{i+1}" for i in range(len(texts))],
    documents=texts,
    embeddings=text_vector
    )

    results = vector_store.search(
    query_vector,
    top_k=2
    )

    return {
        "results": results,

    }


@app.post("/api/v1/chunk")
def create_chunks(request: ChunkRequest):

    chunks = chunker.split(request.text)

    return {
        "chunk_count": len(chunks),
        "chunks": chunks
    }

@app.post("/api/v1/chunkEmbed")
def create_chunks_embeddings(request: ChunkRequest):

    chunks = chunker.split(request.text)

    response = []

    for i, chunk in enumerate(chunks):

        embedding = embedding_service.embed(chunk)

        metadata = {
            "document_id": "system_design_notes",
            "source": "system_design.pdf",
            "chunk_index": i
        }

        vector_store.add_documents(
            ids=[f"doc1_chunk_{i}"],
            documents=[chunk],
            embeddings=[embedding],
            metadatas=[metadata]
        )

        response.append({
            "id": f"doc1_chunk_{i}",
            "text": chunk,
            "embedding_first_10": embedding[:10],
            "total_dimensions": len(embedding),
            "metadata": metadata
        })

    return response


@app.post("/api/v1/rag")
def rag(request: RagRequest):

    return rag_service.answer(
        request.question
    )   

@app.post("/api/v1/doc/upload")
async def uploadDoc(file: UploadFile = File(...)):   
    content = await file.read()
    text = content.decode("utf-8") 
    document_id = Path(file.filename).stem
    chunks = chunker.split(text)

    response = []

    for i, chunk in enumerate(chunks):

        embedding = embedding_service.embed(chunk)

        metadata = {
            "document_id": document_id,
            "source": file.filename,
            "chunk_index": i
        }

        vector_store.add_documents(
            ids=[f"doc1_chunk_{i}"],
            documents=[chunk],
            embeddings=[embedding],
            metadatas=[metadata]
        )

        response.append({
            "id": f"doc1_chunk_{i}",
            "text": chunk,
            "embedding_first_10": embedding[:10],
            "total_dimensions": len(embedding),
            "metadata": metadata
        })

    return response
    
@app.post("/api/v2/doc/upload")
async def create_chunks_embeddings_upload(file: UploadFile = File(...)):

    content = await file.read()
    text = content.decode("utf-8") 
    document_id = Path(file.filename).stem
    response = []

    # 1. Split document
    chunks = chunker.split(text)

    if not chunks:
        return {
            "total_chunks": 0,
            "result": {"added": 0, "skipped": 0},
            "response": response
        }

    ids = [
        f"{document_id}_chunk_{i}"
        for i in range(len(chunks))
    ]

    existing_ids = vector_store.get_existing_ids(ids)

    new_ids = []
    new_metadatas = []
    new_chunks = []

    # 2. Keep only chunks not already stored
    for i, chunk in enumerate(chunks):

        if ids[i] in existing_ids:
            continue

        new_chunks.append(chunk)
        new_ids.append(ids[i])

        new_metadatas.append({
            "document_id": document_id,
            "source": file.filename,
            "chunk_index": i
        })

    if not new_chunks:
        return {
            "total_chunks": len(chunks),
            "result": {"added": 0, "skipped": len(chunks)},
            "response": response
        }

    # 3. Generate embeddings only for new chunks
    embeddings = embedding_service.embed_batch(new_chunks)

    # 4. Store new chunks together
    result = vector_store.add_documents(
        ids=new_ids,
        documents=new_chunks,
        embeddings=embeddings,
        metadatas=new_metadatas
    )

    for chunk_id, chunk, embedding, metadata in zip(
        new_ids, new_chunks, embeddings, new_metadatas
    ):
        response.append({
            "id": chunk_id,
            "text": chunk,
            "embedding_first_10": embedding[:10],
            "total_dimensions": len(embedding),
            "metadata": metadata
        })

    return {
        "total_chunks": len(chunks),
        "result": result,
        "response": response
    }    


@app.get("/api/v1/documents/{document_id}/chunks")
def inspect_document_chunks(document_id: str):

    result = vector_store.get_document(document_id)

    if not result["ids"]:
        raise HTTPException(
            status_code=404,
            detail="Document not found"
        )

    chunks = []

    for chunk_id, text, metadata in zip(
        result["ids"],
        result["documents"],
        result["metadatas"]
    ):
        chunks.append({
            "id": chunk_id,
            "chunk_index": metadata.get("chunk_index"),
            "text": text,
            "length": len(text),
            "metadata": metadata
        })

    chunks.sort(
        key=lambda item: item["chunk_index"]
    )

    return {
        "document_id": document_id,
        "total_chunks": len(chunks),
        "chunks": chunks
    }


@app.post("/api/v1/documents/upload")
async def upload_document(
    file: UploadFile = File(...)
):

    filename = Path(file.filename or "").name

    if not filename.lower().endswith(".txt"):
        raise HTTPException(
            status_code=400,
            detail="Only TXT files are supported"
        )

    content = await file.read()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty"
        )

    document_id = Path(filename).stem

    try:
        result = document_service.index_document(
            document_id=document_id,
            filename=filename,
            content=content
        )

        documents = vector_store.get_all_documents()

        # Rebuild the in-memory BM25 index
        bm25_retriever.build_index(documents)
        return result

    except UnicodeDecodeError:
        raise HTTPException(
            status_code=400,
            detail="File must contain UTF-8 text"
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )   


@app.delete("/api/v1/documents/{document_id}")
def delete_document(document_id: str):

    try:
        result = document_service.delete_document(
            document_id
        )

        # Synchronize BM25 with ChromaDB
        documents = vector_store.get_all_documents()

        bm25_retriever.build_index(documents)

        return result

    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc)
        )    