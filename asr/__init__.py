"""ASR services for Kani TTS."""

from .insanely_fast_whisper_service import (
    InsanelyFastWhisperService,
    get_insanely_fast_whisper_service,
)

__all__ = ["InsanelyFastWhisperService", "get_insanely_fast_whisper_service"]
