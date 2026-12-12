from app.ai.chunkers.base_chunker import BaseChunker


class RecursiveChunker(BaseChunker):

    def __init__(self, chunk_size=500, overlap=0):

        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        if not 0 <= overlap < chunk_size:
            raise ValueError(
                "overlap must be between 0 and chunk_size"
            )

        self.chunk_size = chunk_size
        self.overlap = overlap

        self.separators = ["\n\n", "\n", " ", ""]

    def split(self, text: str) -> list[str]:

        if not text:
            return []

        pieces = self._recursive_split(
            text,
            self.separators
        )

        return self._merge(pieces)

    def _recursive_split(
        self,
        text: str,
        separators: list[str]
    ) -> list[str]:

        if len(text) <= self.chunk_size:
            return [text]

        separator = separators[0]

        if separator == "":
            return [
                text[i:i + self.chunk_size]
                for i in range(0, len(text), self.chunk_size)
            ]

        parts = text.split(separator)

        # Keep separators attached to the preceding piece.
        pieces = []

        for i, part in enumerate(parts):

            if i < len(parts) - 1:
                pieces.append(part + separator)
            elif part:
                pieces.append(part)

        result = []

        for piece in pieces:

            if not piece:
                continue

            if len(piece) <= self.chunk_size:
                result.append(piece)
            else:
                result.extend(
                    self._recursive_split(
                        piece,
                        separators[1:]
                    )
                )

        return result

    def _merge(self, pieces: list[str]) -> list[str]:

        chunks = []
        current = ""

        for piece in pieces:

            if len(current) + len(piece) <= self.chunk_size:
                current += piece
                continue

            if current:
                chunks.append(current)

            current = piece

        if current:
            chunks.append(current)

        # Apply character overlap only when needed.
        if self.overlap == 0 or len(chunks) <= 1:
            return chunks

        overlapped = [chunks[0]]

        for chunk in chunks[1:]:

            previous = overlapped[-1]
            prefix = previous[-self.overlap:]

            available = self.chunk_size - len(prefix)

            if len(chunk) <= available:
                overlapped.append(prefix + chunk)
            else:
                # Preserve the chunk rather than exceeding size.
                overlapped.append(chunk)

        return overlapped
