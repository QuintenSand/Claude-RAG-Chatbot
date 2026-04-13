"""
Document parsing module for PDF and HTML files.
Extracts text and splits it into chunks for embedding.
"""

import fitz  # PyMuPDF
from bs4 import BeautifulSoup
from dataclasses import dataclass


@dataclass
class TextChunk:
    """A chunk of text with metadata about its source."""
    text: str
    source: str
    page: int | None = None
    chunk_index: int = 0


def extract_text_from_pdf(file_bytes: bytes, filename: str) -> list[TextChunk]:
    """Extract text from a PDF file, returning one TextChunk per page."""
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    chunks = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text().strip()
        if text:
            chunks.append(TextChunk(
                text=text,
                source=filename,
                page=page_num + 1,
            ))
    doc.close()
    return chunks


def extract_text_from_html(file_bytes: bytes, filename: str) -> list[TextChunk]:
    """Extract readable text from an HTML file."""
    soup = BeautifulSoup(file_bytes, "html.parser")

    # Remove script and style elements
    for element in soup(["script", "style", "nav", "footer", "header"]):
        element.decompose()

    text = soup.get_text(separator="\n", strip=True)
    if not text:
        return []

    return [TextChunk(text=text, source=filename, page=None)]


def split_into_chunks(
    text_chunks: list[TextChunk],
    chunk_size: int = 800,
    chunk_overlap: int = 200,
) -> list[TextChunk]:
    """
    Split extracted text into smaller overlapping chunks for embedding.

    Args:
        text_chunks: Raw text chunks from document extraction.
        chunk_size: Target size of each chunk in characters.
        chunk_overlap: Number of overlapping characters between chunks.

    Returns:
        List of smaller TextChunks suitable for embedding.
    """
    result = []
    chunk_index = 0

    for tc in text_chunks:
        text = tc.text
        if len(text) <= chunk_size:
            result.append(TextChunk(
                text=text,
                source=tc.source,
                page=tc.page,
                chunk_index=chunk_index,
            ))
            chunk_index += 1
            continue

        start = 0
        while start < len(text):
            end = start + chunk_size

            # Try to break at a sentence or paragraph boundary
            if end < len(text):
                # Look for a good break point near the end
                for sep in ["\n\n", "\n", ". ", "? ", "! "]:
                    break_pos = text.rfind(sep, start + chunk_size // 2, end)
                    if break_pos != -1:
                        end = break_pos + len(sep)
                        break

            chunk_text = text[start:end].strip()
            if chunk_text:
                result.append(TextChunk(
                    text=chunk_text,
                    source=tc.source,
                    page=tc.page,
                    chunk_index=chunk_index,
                ))
                chunk_index += 1

            start = end - chunk_overlap

    return result


def parse_uploaded_file(file_bytes: bytes, filename: str) -> list[TextChunk]:
    """
    Parse an uploaded file and return chunked text ready for embedding.

    Supports: .pdf, .html, .htm
    """
    lower = filename.lower()

    if lower.endswith(".pdf"):
        raw_chunks = extract_text_from_pdf(file_bytes, filename)
    elif lower.endswith((".html", ".htm")):
        raw_chunks = extract_text_from_html(file_bytes, filename)
    else:
        raise ValueError(f"Unsupported file type: {filename}")

    return split_into_chunks(raw_chunks)
