"""Lazy-loaded Insanely Fast Whisper integration."""

from __future__ import annotations

import asyncio
import os
import tempfile
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PipelineKey:
    model_name: str
    use_flash: bool


class InsanelyFastWhisperService:
    """Caches ASR pipelines and loads them on first use only."""

    def __init__(self):
        self.default_model_name = os.environ.get(
            "IFW_MODEL_NAME", "distil-whisper/distil-large-v2"
        )
        self.default_batch_size = int(os.environ.get("IFW_BATCH_SIZE", "24"))
        self.default_chunk_length_s = int(os.environ.get("IFW_CHUNK_LENGTH_S", "30"))
        self.default_use_flash = (
            os.environ.get("IFW_USE_FLASH", "true").strip().lower()
            in {"1", "true", "yes", "on"}
        )

        self._device = self._resolve_device()
        self._pipelines: dict[PipelineKey, Any] = {}
        self._load_lock = asyncio.Lock()

    def _resolve_device(self) -> str:
        import torch

        configured = os.environ.get("IFW_DEVICE_ID")
        if configured:
            configured = configured.strip()
            if configured == "mps":
                return "mps"
            if configured.isdigit():
                return f"cuda:{configured}" if torch.cuda.is_available() else "cpu"
            return configured

        if torch.cuda.is_available():
            return "cuda:0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _create_pipeline(self, key: PipelineKey):
        import torch
        from transformers import pipeline

        use_half = self._device.startswith("cuda") or self._device == "mps"
        dtype = torch.float16 if use_half else torch.float32
        effective_flash = key.use_flash and self._device.startswith("cuda")
        model_kwargs = {
            "attn_implementation": "flash_attention_2" if effective_flash else "sdpa"
        }

        return pipeline(
            "automatic-speech-recognition",
            model=key.model_name,
            torch_dtype=dtype,
            device=self._device,
            model_kwargs=model_kwargs,
        )

    async def _get_pipeline(self, key: PipelineKey):
        existing = self._pipelines.get(key)
        if existing is not None:
            return existing

        async with self._load_lock:
            existing = self._pipelines.get(key)
            if existing is not None:
                return existing

            pipe = await asyncio.to_thread(self._create_pipeline, key)
            self._pipelines[key] = pipe
            return pipe

    async def transcribe(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "audio.wav",
        model_name: str | None = None,
        task: str = "transcribe",
        language: str | None = None,
        batch_size: int | None = None,
        timestamp: str = "chunk",
        flash: bool | None = None,
    ) -> dict[str, Any]:
        if task not in {"transcribe", "translate"}:
            raise ValueError("task must be 'transcribe' or 'translate'")
        if timestamp not in {"chunk", "word"}:
            raise ValueError("timestamp must be 'chunk' or 'word'")
        if not audio_bytes:
            raise ValueError("audio_bytes is empty")

        key = PipelineKey(
            model_name=model_name or self.default_model_name,
            use_flash=self.default_use_flash if flash is None else flash,
        )
        effective_flash = key.use_flash and self._device.startswith("cuda")
        pipe = await self._get_pipeline(key)

        suffix = os.path.splitext(filename or "audio.wav")[1] or ".wav"
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name

            generate_kwargs: dict[str, Any] = {"task": task, "language": language}
            if language is None:
                generate_kwargs.pop("language")
            if key.model_name.endswith(".en"):
                generate_kwargs.pop("task", None)

            return_timestamps: bool | str = True if timestamp == "chunk" else "word"
            outputs = await asyncio.to_thread(
                pipe,
                tmp_path,
                chunk_length_s=self.default_chunk_length_s,
                batch_size=batch_size or self.default_batch_size,
                generate_kwargs=generate_kwargs,
                return_timestamps=return_timestamps,
            )
            return {
                "text": outputs.get("text", ""),
                "chunks": outputs.get("chunks", []),
                "model_name": key.model_name,
                "device": self._device,
                "flash": effective_flash,
            }
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def loaded_pipeline_count(self) -> int:
        return len(self._pipelines)

    def loaded_pipeline_keys(self) -> list[str]:
        return [f"{k.model_name}|flash={k.use_flash}" for k in self._pipelines.keys()]


_service_instance: InsanelyFastWhisperService | None = None


def get_insanely_fast_whisper_service() -> InsanelyFastWhisperService:
    global _service_instance
    if _service_instance is None:
        _service_instance = InsanelyFastWhisperService()
    return _service_instance
