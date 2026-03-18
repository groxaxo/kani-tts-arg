#!/usr/bin/env python3
"""
KaniTTS Argentinian Spanish TTS Server with VLLM
FastAPI server with OpenAI-compatible endpoints using VLLM for faster inference

Usage:
    python server.py                  # Run on default port 8002
    python server.py --port 8080      # Run on custom port
    python server.py --gpu 1          # Use specific GPU
"""

import os
import io
import argparse
import traceback
import torch
import numpy as np
import json
import base64
from fastapi import FastAPI, HTTPException, Request, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field
from scipy.io.wavfile import write as wav_write

from asr import get_insanely_fast_whisper_service
from audio import LLMAudioPlayer, StreamingAudioWriter, FlashSRUpsampler
from generation.vllm_generator import VLLMTTSGenerator, get_generation_config
from generation.chunking import estimate_duration
from utils import pre_sanitize_tts_text
from config_loader import config_loader

# Configuration
BASE_MODEL = os.environ.get("KANI_BASE_MODEL", "nineninesix/kani-tts-400m-es")
CHECKPOINT_PATH = get_generation_config()["MODEL_NAME"]
DEFAULT_SPEAKER = os.environ.get("KANI_SPEAKER", "ar4766")

VOICE_MAPPING = {
    "alloy": DEFAULT_SPEAKER,
    "echo": DEFAULT_SPEAKER,
    "fable": DEFAULT_SPEAKER,
    "onyx": DEFAULT_SPEAKER,
    "nova": DEFAULT_SPEAKER,
    "shimmer": DEFAULT_SPEAKER,
}


def map_voice(voice: str) -> str:
    return VOICE_MAPPING.get(voice, voice)


# Get streaming config
model_cfg = config_loader.get_model_config()
inference_cfg = config_loader.get_inference_config()

SAMPLE_RATE = model_cfg.codec.sample_rate
UPSAMPLED_SAMPLE_RATE = 44100
CHUNK_SIZE = 25
LOOKBACK_FRAMES = 15
LONG_FORM_THRESHOLD_SECONDS = 15.0
LONG_FORM_CHUNK_DURATION = 20.0
LONG_FORM_SILENCE_DURATION = 0.3

ENABLE_UPSAMPLING = False

app = FastAPI(
    title="KaniTTS Argentinian Spanish TTS API",
    description="Text-to-Speech API using KaniTTS with VLLM for faster inference",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model instances
generator = None
player = None
upsampler = None


class SpeechRequest(BaseModel):
    """OpenAI-compatible speech request"""

    model: str = Field(default="tts-1", description="Model name (OpenAI compatible)")
    input: str = Field(..., description="Text to convert to speech (Spanish)")
    voice: str = Field(
        default="ar4766", description="Speaker ID (ar4766 for Argentinian)"
    )
    language: str | None = Field(
        default=None,
        description="Ignored for TTS. Language is auto-detected from the text.",
    )
    response_format: str = Field(default="wav", description="Audio format: wav or pcm")
    stream_format: str = Field(
        default=None, description="Streaming format: 'sse' or 'audio' or None"
    )
    temperature: float = Field(
        default=inference_cfg.generation.temperature,
        ge=0.1,
        le=1.5,
        description="Generation temperature",
    )
    top_p: float = Field(
        default=inference_cfg.generation.top_p,
        ge=0.1,
        le=1.0,
        description="Top-p sampling",
    )
    repetition_penalty: float = Field(
        default=inference_cfg.generation.repetition_penalty,
        ge=1.0,
        le=2.0,
        description="Repetition penalty",
    )
    max_new_tokens: int = Field(
        default=inference_cfg.generation.max_new_tokens,
        ge=100,
        le=4000,
        description="Max new tokens",
    )
    enable_long_form: bool = Field(
        default=True, description="Enable long-form generation"
    )
    max_chunk_duration: float = Field(
        default=LONG_FORM_CHUNK_DURATION, description="Max chunk duration in seconds"
    )
    silence_duration: float = Field(
        default=LONG_FORM_SILENCE_DURATION,
        description="Silence between chunks in seconds",
    )

    class Config:
        extra = "ignore"


class GenerateRequest(BaseModel):
    """Simple generation request"""

    text: str = Field(..., description="Text to convert to speech")
    speaker_id: str = Field(default="ar4766", description="Speaker ID")
    language: str | None = Field(
        default=None,
        description="Ignored for TTS. Language is auto-detected from the text.",
    )
    temperature: float = Field(default=inference_cfg.generation.temperature)
    top_p: float = Field(default=inference_cfg.generation.top_p)
    repetition_penalty: float = Field(
        default=inference_cfg.generation.repetition_penalty
    )


@app.on_event("startup")
async def startup_event():
    global generator, player, upsampler
    print("=" * 60)
    print("🇦🇷 KaniTTS Argentinian Spanish TTS Server (VLLM)")
    print("=" * 60)
    print(f"  Base model: {BASE_MODEL}")
    print(f"  Checkpoint: {CHECKPOINT_PATH}")
    print(f"  Speaker: {DEFAULT_SPEAKER}")
    print("-" * 60)

    print("🚀 Initializing VLLM TTS models...")
    if torch.cuda.is_available():
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        gpu_name = torch.cuda.get_device_name(0)
        headroom_bytes = 3 * 1024**3
        usable_bytes = max(0, free_bytes - headroom_bytes)
        gpu_memory_utilization = round(min(0.85, usable_bytes / total_bytes), 2)
        free_gb = free_bytes / 1024**3
        total_gb = total_bytes / 1024**3
        print(
            f"  GPU memory on {gpu_name}: {free_gb:.1f}/{total_gb:.1f} GB free -> utilization={gpu_memory_utilization}"
        )
        if gpu_memory_utilization < 0.10:
            raise RuntimeError(
                f"Not enough free VRAM on {gpu_name}: {free_gb:.1f}/{total_gb:.1f} GB free. "
                "Free GPU memory or choose another GPU before starting the server."
            )
    else:
        gpu_memory_utilization = 0.5

    generator = VLLMTTSGenerator(
        tensor_parallel_size=1,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=2048,
    )
    await generator.initialize_engine()
    print(f"  Resolved base model: {generator.base_model_name}")
    print(f"  Resolved checkpoint: {generator.model_name}")

    player = LLMAudioPlayer(generator.tokenizer)

    print("🔥 Warming up TTS request path...")
    warmup_writer = StreamingAudioWriter(
        player,
        output_file=None,
        chunk_size=CHUNK_SIZE,
        lookback_frames=LOOKBACK_FRAMES,
    )
    warmup_writer.start()
    warmup_result = await generator._generate_async(
        f"{DEFAULT_SPEAKER}: Hola.", warmup_writer, max_tokens=160
    )
    warmup_audio = warmup_writer.finalize()
    if warmup_audio is None or len(warmup_audio) == 0:
        print("  Warmup streaming decode produced no chunks; using fallback decode")
        warmup_audio = generator.decode_full_sequence_audio(
            player, warmup_result["all_token_ids"]
        )
    if warmup_audio is None or len(warmup_audio) == 0:
        raise RuntimeError(
            "TTS warmup failed: no audio was generated during startup warmup."
        )

    if ENABLE_UPSAMPLING:
        print(
            f"🎵 Initializing FlashSR upsampler ({SAMPLE_RATE}Hz -> {UPSAMPLED_SAMPLE_RATE}Hz)..."
        )
        upsampler = FlashSRUpsampler(
            device="cuda", enable=True, target_sr=UPSAMPLED_SAMPLE_RATE
        )
        upsampler.load()
    else:
        upsampler = None

    print("✅ Server ready!")
    print("=" * 60)


def get_api_info():
    """Return API metadata for root and /v1 discovery endpoints."""
    return {
        "name": "KaniTTS Argentinian Spanish TTS API",
        "version": "2.0.0",
        "engine": "VLLM",
        "endpoints": {
            "health": "/health",
            "v1": "/v1",
            "models": "/v1/models",
            "voices": "/v1/audio/voices",
            "speech": "POST /v1/audio/speech",
            "transcriptions": "POST /v1/audio/transcriptions",
            "generate": "POST /generate",
        },
    }


@app.get("/")
async def root():
    """Root endpoint with API info."""
    return get_api_info()


@app.get("/v1")
async def v1_root():
    """OpenAI-style discovery endpoint rooted at /v1."""
    return get_api_info()


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    asr_service = get_insanely_fast_whisper_service()
    return {
        "status": "healthy",
        "checkpoint": generator.model_name if generator else CHECKPOINT_PATH,
        "base_model": generator.base_model_name if generator else BASE_MODEL,
        "lora_adapter": generator.lora_adapter_path if generator else None,
        "default_speaker": DEFAULT_SPEAKER,
        "gpu_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else None,
        "gpu_memory_utilization": getattr(generator, "gpu_memory_utilization", None),
        "engine": "VLLM",
        "upsampling_enabled": upsampler is not None,
        "asr_lazy_loading": True,
        "asr_loaded_pipelines": asr_service.loaded_pipeline_count(),
    }


@app.get("/v1/models")
async def list_models():
    """OpenAI-compatible models endpoint"""
    return {
        "object": "list",
        "data": [
            {
                "id": "tts-1",
                "object": "model",
                "created": 1736380800,
                "owned_by": "kani-tts-argentinian",
            }
        ],
    }


@app.get("/v1/audio/voices")
async def list_voices():
    """List available voice identifiers under the /v1 namespace."""
    return {
        "object": "list",
        "data": [
            {
                "id": DEFAULT_SPEAKER,
                "object": "voice",
                "language": "es-AR",
                "aliases": sorted(VOICE_MAPPING.keys()),
                "description": "Default Argentinian Spanish voice",
            }
        ],
    }


@app.post("/v1/audio/transcriptions")
async def transcribe_audio(
    file: UploadFile = File(...),
    model_name: str = Form(
        default=os.environ.get("IFW_MODEL_NAME", "distil-whisper/distil-large-v2")
    ),
    task: str = Form(default="transcribe"),
    language: str = Form(default=""),
    batch_size: int = Form(default=24),
    timestamp: str = Form(default="chunk"),
    flash: bool | None = Form(default=None),
):
    """OpenAI-compatible transcription endpoint using insanely-fast-whisper."""
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    asr_service = get_insanely_fast_whisper_service()
    try:
        result = await asr_service.transcribe(
            file_bytes,
            filename=file.filename or "audio.wav",
            model_name=model_name,
            task=task,
            language=language.strip() or None,
            batch_size=batch_size,
            timestamp=timestamp,
            flash=flash,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"ASR transcription failed: {e}")

    return {
        "text": result["text"],
        "chunks": result["chunks"],
        "model_name": result["model_name"],
        "device": result["device"],
        "flash": result["flash"],
    }


@app.post("/v1/audio/speech")
async def generate_speech(request: SpeechRequest, client_request: Request):
    """OpenAI-compatible speech generation endpoint with Kokoro-style flow."""
    if not generator or not player:
        raise HTTPException(status_code=503, detail="TTS not initialized")

    speaker = map_voice(request.voice if request.voice else DEFAULT_SPEAKER)
    sanitized_text, detected_language = pre_sanitize_tts_text(request.input)
    prompt_text = f"{speaker}: {sanitized_text}"
    response_headers = {"X-Detected-Language": detected_language}
    if request.language and request.language.strip():
        response_headers["X-Ignored-Language-Hint"] = request.language.strip()

    async def synthesize_audio() -> tuple[np.ndarray, int]:
        estimated_duration = estimate_duration(sanitized_text)
        use_long_form = (
            request.enable_long_form
            and estimated_duration > LONG_FORM_THRESHOLD_SECONDS
        )

        if use_long_form:
            print(
                f"[Server] Using long-form generation (estimated {estimated_duration:.1f}s)"
            )
            result = await generator.generate_long_form_async(
                text=sanitized_text,
                voice=speaker,
                player=player,
                max_chunk_duration=request.max_chunk_duration
                or LONG_FORM_CHUNK_DURATION,
                silence_duration=request.silence_duration or LONG_FORM_SILENCE_DURATION,
                max_tokens=request.max_new_tokens,
            )
            full_audio = result["audio"]
        else:
            print(
                f"[Server] Using standard generation (estimated {estimated_duration:.1f}s)"
            )
            audio_writer = StreamingAudioWriter(
                player,
                output_file=None,
                chunk_size=CHUNK_SIZE,
                lookback_frames=LOOKBACK_FRAMES,
            )
            audio_writer.start()
            result = await generator._generate_async(
                prompt_text, audio_writer, max_tokens=request.max_new_tokens
            )
            full_audio = audio_writer.finalize()
            if full_audio is None or len(full_audio) == 0:
                print(
                    "[Server] Streaming decode produced no chunks; using fallback decode"
                )
                full_audio = generator.decode_full_sequence_audio(
                    player, result["all_token_ids"]
                )

            if full_audio is None or len(full_audio) == 0:
                raise HTTPException(status_code=500, detail="No audio generated")

        if upsampler and upsampler.enabled:
            full_audio = upsampler.upsample(full_audio, sample_rate=SAMPLE_RATE)
            output_sample_rate = UPSAMPLED_SAMPLE_RATE
        else:
            output_sample_rate = SAMPLE_RATE

        return full_audio, output_sample_rate

    def to_bytes(full_audio: np.ndarray, output_sample_rate: int) -> tuple[bytes, str]:
        if request.response_format == "pcm":
            pcm_data = (full_audio * 32767).astype(np.int16)
            return pcm_data.tobytes(), "audio/pcm"

        wav_buffer = io.BytesIO()
        wav_write(wav_buffer, output_sample_rate, full_audio)
        wav_buffer.seek(0)
        return wav_buffer.read(), "audio/wav"

    try:
        full_audio, output_sample_rate = await synthesize_audio()
        audio_bytes, media_type = to_bytes(full_audio, output_sample_rate)

        if request.stream_format == "sse":
            sse_bytes = (full_audio * 32767).astype(np.int16).tobytes()

            async def sse_generator():
                chunk_size = 8192
                for i in range(0, len(sse_bytes), chunk_size):
                    if await client_request.is_disconnected():
                        break

                    event_data = {
                        "type": "speech.audio.delta",
                        "audio": base64.b64encode(sse_bytes[i : i + chunk_size]).decode(
                            "utf-8"
                        ),
                    }
                    yield f"data: {json.dumps(event_data)}\n\n"

                yield f"data: {json.dumps({'type': 'speech.audio.done'})}\n\n"

            return StreamingResponse(
                sse_generator(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                    **response_headers,
                },
            )

        if request.stream_format == "audio":

            async def audio_stream_generator():
                chunk_size = 8192
                for i in range(0, len(audio_bytes), chunk_size):
                    if await client_request.is_disconnected():
                        break
                    yield audio_bytes[i : i + chunk_size]

            return StreamingResponse(
                audio_stream_generator(),
                media_type=media_type,
                headers={
                    "X-Sample-Rate": str(output_sample_rate),
                    "X-Channels": "1",
                    "X-Bit-Depth": "16",
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                    **response_headers,
                },
            )

        if request.response_format == "pcm":
            return Response(
                content=audio_bytes,
                media_type="application/octet-stream",
                headers={
                    "Content-Type": "application/octet-stream",
                    "X-Sample-Rate": str(output_sample_rate),
                    "X-Channels": "1",
                    "X-Bit-Depth": "16",
                    **response_headers,
                },
            )
        return Response(
            content=audio_bytes, media_type=media_type, headers=response_headers
        )

    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate")
async def simple_generate(request: GenerateRequest):
    """Simple generation endpoint returning wav audio"""
    if not generator or not player:
        raise HTTPException(status_code=503, detail="TTS not initialized")

    try:
        sanitized_text, _ = pre_sanitize_tts_text(request.text)
        prompt_text = f"{request.speaker_id}: {sanitized_text}"

        audio_writer = StreamingAudioWriter(
            player,
            output_file=None,
            chunk_size=CHUNK_SIZE,
            lookback_frames=LOOKBACK_FRAMES,
        )
        audio_writer.start()

        result = await generator._generate_async(
            prompt_text, audio_writer, max_tokens=2000
        )

        audio = audio_writer.finalize()
        if audio is None or len(audio) == 0:
            audio = generator.decode_full_sequence_audio(player, result["all_token_ids"])
        if audio is None or len(audio) == 0:
            raise HTTPException(status_code=500, detail="No audio generated")

        if upsampler and upsampler.enabled:
            audio = upsampler.upsample(audio, sample_rate=SAMPLE_RATE)
            output_sample_rate = UPSAMPLED_SAMPLE_RATE
        else:
            output_sample_rate = SAMPLE_RATE

        wav_buffer = io.BytesIO()
        wav_write(wav_buffer, output_sample_rate, audio)
        wav_buffer.seek(0)
        return Response(content=wav_buffer.read(), media_type="audio/wav")

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description="KaniTTS Server")
    parser.add_argument("--port", type=int, default=8002, help="Port to run on")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--gpu", type=int, default=0, help="GPU device ID")
    args = parser.parse_args()

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    print(f"🚀 Starting server on {args.host}:{args.port} (GPU {args.gpu})")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
