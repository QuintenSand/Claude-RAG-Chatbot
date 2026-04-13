"""
Embedding and vector store module using fastembed (ONNX) and FAISS.
Handles indexing document chunks and retrieving relevant context.
"""

import numpy as np
import faiss
from fastembed import TextEmbedding
from document_parser import TextChunk

# Multilingual ONNX model — supports Dutch and 50+ other languages
DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class VectorStore:
    """FAISS-based vector store for document chunks."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model: TextEmbedding | None = None
        self.index: faiss.IndexFlatIP | None = None
        self.chunks: list[TextChunk] = []

    @property
    def model(self) -> TextEmbedding:
        """Lazy-load the embedding model on first use."""
        if self._model is None:
            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def _embed(self, texts: list[str]) -> np.ndarray:
        """Embed a list of texts and return normalized vectors."""
        embeddings = list(self.model.embed(texts))
        arr = np.array(embeddings, dtype=np.float32)
        # Normalize for cosine similarity via inner product
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return arr / norms

    def add_chunks(self, chunks: list[TextChunk]) -> None:
        """Embed and index a list of text chunks."""
        if not chunks:
            return

        texts = [c.text for c in chunks]
        embeddings = self._embed(texts)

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

        query_embedding = self._embed([query])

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
