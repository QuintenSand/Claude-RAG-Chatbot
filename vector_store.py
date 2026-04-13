"""
Embedding and vector store module using sentence-transformers and FAISS.
Handles indexing document chunks and retrieving relevant context.
"""

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from document_parser import TextChunk

# Use a small, fast model that runs well on CPU
DEFAULT_MODEL = "all-MiniLM-L6-v2"


class VectorStore:
    """FAISS-based vector store for document chunks."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model: SentenceTransformer | None = None
        self.dimension: int | None = None
        self.index: faiss.IndexFlatIP | None = None
        self.chunks: list[TextChunk] = []

    @property
    def model(self) -> SentenceTransformer:
        """Lazy-load the embedding model on first use."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
            self.dimension = self._model.get_sentence_embedding_dimension()
        return self._model

    def add_chunks(self, chunks: list[TextChunk]) -> None:
        """Embed and index a list of text chunks."""
        if not chunks:
            return

        texts = [c.text for c in chunks]
        # Accessing self.model triggers lazy load if needed
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        embeddings = np.array(embeddings, dtype=np.float32)

        if self.index is None:
            self.index = faiss.IndexFlatIP(embeddings.shape[1])

        self.index.add(embeddings)
        self.chunks.extend(chunks)

    def search(self, query: str, top_k: int = 5) -> list[tuple[TextChunk, float]]:
        """
        Search for the most relevant chunks to a query.

        Args:
            query: The user's question.
            top_k: Number of results to return.

        Returns:
            List of (chunk, score) tuples, highest score first.
        """
        if self.index is None or len(self.chunks) == 0:
            return []

        query_embedding = self.model.encode(
            [query], normalize_embeddings=True
        )
        query_embedding = np.array(query_embedding, dtype=np.float32)

        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(query_embedding, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.chunks):
                results.append((self.chunks[idx], float(score)))

        return results

    def clear(self) -> None:
        """Remove all indexed data."""
        self.index = None
        self.chunks = []

    @property
    def is_empty(self) -> bool:
        return len(self.chunks) == 0

    @property
    def num_chunks(self) -> int:
        return len(self.chunks)
