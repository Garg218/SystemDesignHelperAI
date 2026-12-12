from app.ai.chunkers.fixed_size_chunker import FixedSizeChunker
from app.ai.chunkers.recursive_chunker import RecursiveChunker


text = """
Redis is an in-memory database.
It supports caching and TTL.

Kafka is a distributed event-streaming platform.
It uses topics, partitions, and consumer groups.

Load balancers distribute incoming traffic.
They improve availability and scalability.
""".strip()


fixed_chunker = FixedSizeChunker(
    chunk_size=100,
    overlap=0
)

recursive_chunker = RecursiveChunker(
    chunk_size=100,
    overlap=0
)


def display_chunks(name, chunks):

    print(f"\n{name}")
    print("-" * 50)

    for i, chunk in enumerate(chunks):
        print(f"\nChunk {i}:")
        print(repr(chunk))
        print(f"Length: {len(chunk)}")


fixed_chunks = fixed_chunker.split(text)
recursive_chunks = recursive_chunker.split(text)

display_chunks("FIXED CHUNKING", fixed_chunks)
display_chunks("RECURSIVE CHUNKING", recursive_chunks)
