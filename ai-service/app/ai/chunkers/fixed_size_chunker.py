from app.ai.chunkers.base_chunker import BaseChunker


class FixedSizeChunker(BaseChunker):

    def __init__(self, chunk_size=500, overlap=50):

        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        if not 0 <= overlap < chunk_size:
            raise ValueError(
                "overlap must be between 0 and chunk_size"
            )

        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, text: str) -> list[str]:

        if not text:
            return []

        chunks = []
        start = 0

        while start < len(text):

            end = min(start + self.chunk_size, len(text))

            chunks.append(text[start:end])

            if end == len(text):
                break

            start = end - self.overlap

        return chunks
