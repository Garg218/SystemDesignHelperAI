import chromadb
from pathlib import Path

# Project root
project_root = Path(__file__).resolve().parent.parent

# ChromaDB storage location
db_path = project_root / "chroma_db"

client = chromadb.PersistentClient(
    path=str(db_path)
)

print("ChromaDB path:", db_path)

# Get ALL collections
collections = client.list_collections()

print("\nExisting collections:")
for collection in collections:
    print(f"{collection.name}: {collection.count()} chunks")

# Delete ALL collections
for collection in collections:
    client.delete_collection(name=collection.name)
    print(f"Deleted: {collection.name}")

# Verify
remaining = client.list_collections()

print("\nRemaining collections:", len(remaining))
print("ChromaDB cleared successfully!")
