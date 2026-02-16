"""Text chunking utilities for long-form speech generation."""

import re
from typing import List

_SUPERTONIC_SENTENCE_SPLIT_PATTERN = (
    r"(?<!Mr\.)(?<!Mrs\.)(?<!Ms\.)(?<!Dr\.)(?<!Prof\.)(?<!Sr\.)(?<!Jr\.)"
    r"(?<!Ph\.D\.)(?<!etc\.)(?<!e\.g\.)(?<!i\.e\.)(?<!vs\.)(?<!Inc\.)"
    r"(?<!Ltd\.)(?<!Co\.)(?<!Corp\.)(?<!St\.)(?<!Ave\.)(?<!Blvd\.)"
    r"(?<!\b[A-Z]\.)(?<=[.!?])\s+"
)


def chunk_text(text: str, max_len: int = 300) -> List[str]:
    """Supertonic-style chunking by paragraphs and sentence boundaries."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
    chunks: List[str] = []

    for paragraph in paragraphs:
        if not paragraph:
            continue

        sentences = re.split(_SUPERTONIC_SENTENCE_SPLIT_PATTERN, paragraph)
        current_chunk = ""

        for sentence in sentences:
            if len(current_chunk) + len(sentence) + 1 <= max_len:
                current_chunk += (" " if current_chunk else "") + sentence
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence

        if current_chunk:
            chunks.append(current_chunk.strip())

    return chunks if chunks else [text]


def split_into_sentences(text: str, max_duration_seconds: float = 20.0) -> List[str]:
    """Backward-compatible wrapper using Supertonic chunking rules."""
    max_chars = max(1, int(max_duration_seconds * 15))
    return chunk_text(text, max_len=max_chars)


def estimate_duration(text: str, chars_per_second: float = 15.0) -> float:
    """Estimate speech duration for given text

    Args:
        text: Input text
        chars_per_second: Average characters spoken per second

    Returns:
        Estimated duration in seconds
    """
    return len(text) / chars_per_second
