"""
Document & website URL loaders (Phase 1: Ingestion).

Extracts clean text from:
- PDF files (preserving page numbers for accurate citations)
- Plain text (`.txt`) and Markdown (`.md`) files
- Website URLs (HTML stripped of navigation, scripts, and boilerplate)

Returns LangChain `Document` objects enriched with source metadata so every
chunk downstream knows exactly where it came from.
"""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from typing import List, Tuple
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from pypdf import PdfReader

from app.schemas import SourceType

SUPPORTED_EXTENSIONS = {".pdf": SourceType.PDF, ".txt": SourceType.TXT, ".md": SourceType.MARKDOWN}

# Polite request headers for fetching web articles / research pages
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; doclumi/1.0; +https://github.com/doclumi)"
    ),
    "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.8",
}


class DocumentLoadError(Exception):
    """Raised when a file or URL cannot be parsed into usable text."""


def compute_content_hash(raw_bytes: bytes) -> str:
    """Compute a SHA-256 fingerprint for deduplication."""
    return hashlib.sha256(raw_bytes).hexdigest()


def clean_extracted_text(text: str) -> str:
    """Normalize whitespace and drop null/control artifacts from extracted text."""
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    # Collapse excessive horizontal spaces and trim spaces around line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def validate_url(url: str) -> str:
    """Validate that a user-provided URL uses http/https and has a valid host."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise DocumentLoadError(
            "Please enter a valid URL starting with http:// or https://"
        )
    return cleaned


def load_pdf_bytes(file_bytes: bytes, filename: str) -> Tuple[List[Document], int]:
    """Extract text page-by-page from a PDF byte buffer."""
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as exc:
        raise DocumentLoadError(f"Could not read PDF '{filename}': {exc}") from exc

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise DocumentLoadError(
                f"PDF '{filename}' is password-protected and cannot be extracted."
            ) from exc

    documents: List[Document] = []
    page_count = len(reader.pages)
    for page_index, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception:
            raw_text = ""
        cleaned = clean_extracted_text(raw_text)
        if cleaned:
            documents.append(
                Document(
                    page_content=cleaned,
                    metadata={
                        "source_name": filename,
                        "source_type": SourceType.PDF.value,
                        "origin": filename,
                        "page": page_index,
                    },
                )
            )

    if not documents:
        raise DocumentLoadError(
            f"No readable text was found in '{filename}'. "
            "Scanned image-only PDFs require OCR before indexing."
        )
    return documents, page_count


def load_text_bytes(file_bytes: bytes, filename: str, source_type: SourceType) -> Tuple[List[Document], int]:
    """Decode plain text or Markdown bytes safely across common encodings."""
    decoded = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            decoded = file_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded is None:
        raise DocumentLoadError(f"Could not decode text file '{filename}'.")

    cleaned = clean_extracted_text(decoded)
    if not cleaned:
        raise DocumentLoadError(f"File '{filename}' is empty or contains only whitespace.")

    return (
        [
            Document(
                page_content=cleaned,
                metadata={
                    "source_name": filename,
                    "source_type": source_type.value,
                    "origin": filename,
                    "page": 1,
                },
            )
        ],
        1,
    )


def load_uploaded_file(file_bytes: bytes, filename: str) -> Tuple[List[Document], SourceType, int, str]:
    """
    Load an uploaded PDF, TXT, or Markdown file from raw bytes.

    Returns:
        (documents, source_type, page_count, content_hash)
    """
    if not file_bytes:
        raise DocumentLoadError(f"Uploaded file '{filename}' is empty.")

    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS.keys()))
        raise DocumentLoadError(
            f"Unsupported file type '{suffix or 'unknown'}'. Supported types: {allowed}"
        )

    source_type = SUPPORTED_EXTENSIONS[suffix]
    content_hash = compute_content_hash(file_bytes)

    if source_type == SourceType.PDF:
        docs, page_count = load_pdf_bytes(file_bytes, filename)
    else:
        docs, page_count = load_text_bytes(file_bytes, filename, source_type)

    return docs, source_type, page_count, content_hash


def extract_html_text(html: str, url: str) -> Tuple[str, str]:
    """Parse HTML into (page_title, clean_body_text)."""
    soup = BeautifulSoup(html, "html.parser")

    # Remove non-content elements so embeddings focus on real article text
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg"]):
        tag.decompose()

    title_text = ""
    if soup.title and soup.title.string:
        title_text = clean_extracted_text(soup.title.string)
    if not title_text:
        parsed = urlparse(url)
        title_text = parsed.netloc + (parsed.path if parsed.path != "/" else "")

    # Prefer semantic main content containers when available
    main_container = soup.find("article") or soup.find("main") or soup.body or soup
    raw_text = main_container.get_text(separator="\n")
    cleaned = clean_extracted_text(raw_text)
    return title_text[:120], cleaned


def load_url(url: str, timeout: int = 20) -> Tuple[List[Document], str, int, str]:
    """
    Fetch and extract text from a website URL (HTML or direct PDF/text link).

    Returns:
        (documents, display_title, page_count, content_hash)
    """
    safe_url = validate_url(url)
    try:
        response = requests.get(safe_url, headers=DEFAULT_HEADERS, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise DocumentLoadError(f"Failed to fetch URL '{safe_url}': {exc}") from exc

    content_type = response.headers.get("Content-Type", "").lower()

    # If the URL points directly to a PDF file (common for arXiv papers!)
    if "application/pdf" in content_type or safe_url.lower().endswith(".pdf"):
        filename = Path(urlparse(safe_url).path).name or "web_document.pdf"
        docs, page_count = load_pdf_bytes(response.content, filename)
        for doc in docs:
            doc.metadata["origin"] = safe_url
        return docs, filename, page_count, compute_content_hash(response.content)

    # Otherwise extract clean text from HTML or plain text
    title, text = extract_html_text(response.text, safe_url)
    if len(text) < 40:
        raise DocumentLoadError(
            f"Could not extract meaningful text from '{safe_url}'. "
            "The site may require JavaScript rendering or block automated access."
        )

    content_hash = compute_content_hash(text.encode("utf-8"))
    doc = Document(
        page_content=text,
        metadata={
            "source_name": title,
            "source_type": SourceType.URL.value,
            "origin": safe_url,
            "page": 1,
        },
    )
    return [doc], title, 1, content_hash
