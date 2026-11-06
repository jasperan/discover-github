"""
Embedding generation for semantic search and deduplication.

Uses a lightweight sentence-transformers model to generate embeddings
for README content, enabling vector similarity search in Oracle DB.
All stored vectors must come from the same model, so there is deliberately
no fallback embedder: a missing sentence-transformers install fails loudly.
"""

import logging
import re

logger = logging.getLogger(__name__)

# Embedding dimensionality (all-MiniLM-L6-v2). Single source of truth shared
# with the DB schema's VECTOR(EMBEDDING_DIM) column.
EMBEDDING_DIM = 384

# Lazy-loaded model
_model = None


def _load_model():
    """Load the sentence-transformers model (raises ImportError if missing)."""
    global _model
    from sentence_transformers import SentenceTransformer
    _model = SentenceTransformer("all-MiniLM-L6-v2")
    logger.info("Loaded sentence-transformers model: all-MiniLM-L6-v2")


_PREPROCESS_WINDOW = 4


def generate_embedding(text: str, max_chars: int = 2000) -> list[float] | None:
    """
    Generate an EMBEDDING_DIM-dimensional embedding from text content.

    Args:
        text: README or description text to embed.
        max_chars: Truncate input to this many characters (model token limit).

    Returns:
        List of EMBEDDING_DIM floats, or None when the text has no embeddable
        content (a zero vector has undefined cosine distance).
    """
    # Bound untrusted repository text BEFORE regex cleaning: the markdown
    # patterns backtrack quadratically on unclosed delimiters. Markdown/URL
    # stripping shrinks text, so keep a generous window for the final slice.
    clean_text = _preprocess_for_embedding((text or "")[: max_chars * _PREPROCESS_WINDOW])
    if not clean_text:
        return None

    if _model is None:
        _load_model()

    embedding = _model.encode(clean_text[:max_chars], normalize_embeddings=True)
    return embedding.tolist()


def _preprocess_for_embedding(text: str) -> str:
    """Clean text for embedding: remove markdown, URLs, code blocks."""
    # Remove code blocks
    text = re.sub(r"```[\s\S]*?```", " ", text)
    # Remove inline code
    text = re.sub(r"`[^`]+`", " ", text)
    # Remove URLs
    text = re.sub(r"https?://\S+", " ", text)
    # Remove markdown images
    text = re.sub(r"!\[.*?\]\(.*?\)", " ", text)
    # Remove markdown links but keep text
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Remove markdown headers
    text = re.sub(r"#{1,6}\s*", "", text)
    # Remove badges/shields
    text = re.sub(r"\[!\[.*?\]\(.*?\)\]\(.*?\)", " ", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text
