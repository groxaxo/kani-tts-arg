"""Text chunking utilities for long-form speech generation."""

import re
from typing import List

_SUPERTONIC_SENTENCE_SPLIT_PATTERN = (
    r"(?<!Mr\.)(?<!Mrs\.)(?<!Ms\.)(?<!Dr\.)(?<!Prof\.)(?<!Sr\.)(?<!Jr\.)"
    r"(?<!Ph\.D\.)(?<!etc\.)(?<!e\.g\.)(?<!i\.e\.)(?<!vs\.)(?<!Inc\.)"
    r"(?<!Ltd\.)(?<!Co\.)(?<!Corp\.)(?<!St\.)(?<!Ave\.)(?<!Blvd\.)"
    r"(?<!\b[A-Z]\.)(?<=[.!?])\s+"
)
_CLAUSE_SPLIT_PATTERN = r"(?<=[,;:])\s+|(?<=[–—])\s+"

_WORDS_PER_SECOND = 2.8
_SOFT_WORD_LIMIT = 30
_HARD_WORD_LIMIT = 32
_MIN_CHUNK_WORDS = 6


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _word_count(text: str) -> int:
    return len(text.split())


def _fits_limits(text: str, max_len: int, max_words: int) -> bool:
    return len(text) <= max_len and _word_count(text) <= max_words


def _split_by_words(text: str, max_len: int, max_words: int) -> List[str]:
    words = text.split()
    if not words:
        return []

    chunks: List[str] = []
    current_words: List[str] = []

    for word in words:
        candidate_words = current_words + [word]
        candidate = " ".join(candidate_words)
        if current_words and (
            len(candidate) > max_len or len(candidate_words) > max_words
        ):
            chunks.append(" ".join(current_words))
            current_words = [word]
        else:
            current_words = candidate_words

    if current_words:
        chunks.append(" ".join(current_words))

    return chunks


def _split_sentence(sentence: str, max_len: int, max_words: int) -> List[str]:
    sentence = _normalize_text(sentence)
    if not sentence:
        return []

    if _fits_limits(sentence, max_len, max_words):
        return [sentence]

    clauses = [
        _normalize_text(part)
        for part in re.split(_CLAUSE_SPLIT_PATTERN, sentence)
        if _normalize_text(part)
    ]

    if len(clauses) <= 1:
        return _split_by_words(sentence, max_len=max_len, max_words=max_words)

    segments: List[str] = []
    for clause in clauses:
        if _fits_limits(clause, max_len, max_words):
            segments.append(clause)
        else:
            segments.extend(
                _split_by_words(clause, max_len=max_len, max_words=max_words)
            )

    return segments


def chunk_text(
    text: str, max_len: int = 300, max_words: int = _SOFT_WORD_LIMIT
) -> List[str]:
    """Chunk text by paragraphs, sentences, clauses, then words."""
    normalized_text = text.strip()
    if not normalized_text:
        return [text]

    paragraphs = [
        _normalize_text(paragraph)
        for paragraph in re.split(r"\n\s*\n+", normalized_text)
        if _normalize_text(paragraph)
    ]
    chunks: List[str] = []

    for paragraph in paragraphs:
        sentences = [
            _normalize_text(sentence)
            for sentence in re.split(_SUPERTONIC_SENTENCE_SPLIT_PATTERN, paragraph)
            if _normalize_text(sentence)
        ]

        current_chunk = ""
        for sentence in sentences:
            for segment in _split_sentence(sentence, max_len=max_len, max_words=max_words):
                if not current_chunk:
                    current_chunk = segment
                    continue

                candidate = f"{current_chunk} {segment}"
                if _fits_limits(candidate, max_len, max_words):
                    current_chunk = candidate
                else:
                    chunks.append(current_chunk.strip())
                    current_chunk = segment

        if current_chunk:
            chunks.append(current_chunk.strip())

    return chunks if chunks else [normalized_text]


def split_into_sentences(text: str, max_duration_seconds: float = 20.0) -> List[str]:
    """Split long text using duration and empirical quality limits.

    Profiling with the `checkpoint-16480` LoRA showed sustained transcript drift
    starting around 34 words in a single chunk, with corruption becoming obvious
    from the low 30s onward. Target slightly smaller chunks so long-form mode
    splits before the model starts dragging.
    """

    max_chars = max(40, int(max_duration_seconds * 15))
    duration_word_budget = max(
        _MIN_CHUNK_WORDS, int(max_duration_seconds * _WORDS_PER_SECOND)
    )
    max_words = min(_SOFT_WORD_LIMIT, duration_word_budget)
    hard_max_words = min(_HARD_WORD_LIMIT, max(_MIN_CHUNK_WORDS, max_words + 2))

    chunks = chunk_text(text, max_len=max_chars, max_words=max_words)
    refined_chunks: List[str] = []
    for chunk in chunks:
        if _fits_limits(chunk, max_chars, hard_max_words):
            refined_chunks.append(chunk)
        else:
            refined_chunks.extend(
                _split_by_words(chunk, max_len=max_chars, max_words=hard_max_words)
            )

    merged_chunks: List[str] = []
    for chunk in refined_chunks:
        if merged_chunks:
            candidate = f"{merged_chunks[-1]} {chunk}"
            if _fits_limits(candidate, max_chars, hard_max_words):
                merged_chunks[-1] = candidate
                continue
        merged_chunks.append(chunk)

    return merged_chunks if merged_chunks else [text]


def estimate_duration(text: str, chars_per_second: float = 15.0) -> float:
    """Estimate speech duration for given text."""
    return len(text) / chars_per_second
