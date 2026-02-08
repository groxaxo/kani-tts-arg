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
import torch
import numpy as np
import asyncio
import json
import base64
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field
from scipy.io.wavfile import write as wav_write

from audio import LLMAudioPlayer, StreamingAudioWriter, FlashSRUpsampler
from generation.vllm_generator import VLLMTTSGenerator
from generation.chunking import estimate_duration, split_into_sentences
from utils import normalize_text
from config_loader import config_loader

# Configuration
BASE_MODEL = os.environ.get("KANI_BASE_MODEL", "nineninesix/kani-tts-400m-es")
CHECKPOINT_PATH = os.environ.get("KANI_CHECKPOINT", "checkpoints/checkpoint-7500")
DEFAULT_SPEAKER = os.environ.get("KANI_SPEAKER", "ar4766")

# Get streaming config
model_cfg = config_loader.get_model_config()
inference_cfg = config_loader.get_inference_config()

SAMPLE_RATE = model_cfg.codec.sample_rate
UPSAMPLED_SAMPLE_RATE = 44100
CHUNK_SIZE = 25
LOOKBACK_FRAMES = 15
LONG_FORM_THRESHOLD_SECONDS = 15.0
LONG_FORM_CHUNK_DURATION = 12.0
LONG_FORM_SILENCE_DURATION = 0.2

ENABLE_UPSAMPLING = True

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
    generator = VLLMTTSGenerator(
        tensor_parallel_size=1, gpu_memory_utilization=0.9, max_model_len=2048
    )
    await generator.initialize_engine()

    player = LLMAudioPlayer(generator.tokenizer)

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


@app.get("/")
async def root():
    """Root endpoint with API info"""
    return {
        "name": "KaniTTS Argentinian Spanish TTS API",
        "version": "2.0.0",
        "engine": "VLLM",
        "endpoints": {
            "health": "/health",
            "models": "/v1/models",
            "speech": "POST /v1/audio/speech",
            "generate": "POST /generate",
        },
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "checkpoint": CHECKPOINT_PATH,
        "base_model": BASE_MODEL,
        "default_speaker": DEFAULT_SPEAKER,
        "gpu_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else None,
        "engine": "VLLM",
        "upsampling_enabled": upsampler is not None,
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


@app.post("/v1/audio/speech")
async def generate_speech(request: SpeechRequest):
    """OpenAI-compatible speech generation endpoint with streaming support"""
    if not generator or not player:
        raise HTTPException(status_code=503, detail="TTS not initialized")

    speaker = request.voice if request.voice else DEFAULT_SPEAKER

    normalized_text = normalize_text(request.input)
    prompt_text = f"{speaker}: {normalized_text}"

    # Streaming mode (SSE)
    if request.stream_format == "sse":

        async def sse_generator():
            import queue as thread_queue

            chunk_queue = thread_queue.Queue()

            estimated_duration = estimate_duration(request.input)
            use_long_form = (
                request.enable_long_form
                and estimated_duration > LONG_FORM_THRESHOLD_SECONDS
            )

            input_token_count = 0
            output_token_count = 0

            if use_long_form:
                print(
                    f"[Server] Using long-form SSE streaming (estimated {estimated_duration:.1f}s)"
                )

                async def generate_async_long_form():
                    nonlocal input_token_count, output_token_count
                    try:
                        chunks = split_into_sentences(
                            request.input,
                            max_duration_seconds=request.max_chunk_duration
                            or LONG_FORM_CHUNK_DURATION,
                        )
                        total_chunks = len(chunks)

                        for i, text_chunk in enumerate(chunks):

                            class ChunkList(list):
                                def append(self, chunk):
                                    super().append(chunk)
                                    chunk_queue.put(("chunk", chunk))

                            audio_writer = StreamingAudioWriter(
                                player,
                                output_file=None,
                                chunk_size=CHUNK_SIZE,
                                lookback_frames=LOOKBACK_FRAMES,
                            )
                            audio_writer.audio_chunks = ChunkList()
                            audio_writer.start()

                            chunk_prompt = f"{speaker}: {text_chunk}"
                            result = await generator._generate_async(
                                chunk_prompt,
                                audio_writer,
                                max_tokens=request.max_new_tokens,
                            )
                            audio_writer.finalize()

                            input_token_count += len(
                                generator.prepare_input(chunk_prompt)
                            )
                            output_token_count += len(result.get("all_token_ids", []))

                            if i < total_chunks - 1:
                                silence_samples = int(
                                    (
                                        request.silence_duration
                                        or LONG_FORM_SILENCE_DURATION
                                    )
                                    * SAMPLE_RATE
                                )
                                silence = np.zeros(silence_samples, dtype=np.float32)
                                chunk_queue.put(("chunk", silence))

                        chunk_queue.put(
                            (
                                "done",
                                {
                                    "input": input_token_count,
                                    "output": output_token_count,
                                },
                            )
                        )
                    except Exception as e:
                        print(f"Generation error: {e}")
                        import traceback

                        traceback.print_exc()
                        chunk_queue.put(("error", str(e)))

                gen_task = asyncio.create_task(generate_async_long_form())
            else:
                print(
                    f"[Server] Using standard SSE streaming (estimated {estimated_duration:.1f}s)"
                )

                class ChunkList(list):
                    def append(self, chunk):
                        super().append(chunk)
                        chunk_queue.put(("chunk", chunk))

                audio_writer = StreamingAudioWriter(
                    player,
                    output_file=None,
                    chunk_size=CHUNK_SIZE,
                    lookback_frames=LOOKBACK_FRAMES,
                )
                audio_writer.audio_chunks = ChunkList()

                async def generate_async():
                    nonlocal input_token_count, output_token_count
                    try:
                        audio_writer.start()
                        result = await generator._generate_async(
                            prompt_text, audio_writer, max_tokens=request.max_new_tokens
                        )
                        audio_writer.finalize()

                        input_token_count = len(generator.prepare_input(prompt_text))
                        output_token_count = len(result.get("all_token_ids", []))

                        chunk_queue.put(
                            (
                                "done",
                                {
                                    "input": input_token_count,
                                    "output": output_token_count,
                                },
                            )
                        )
                    except Exception as e:
                        print(f"Generation error: {e}")
                        import traceback

                        traceback.print_exc()
                        chunk_queue.put(("error", str(e)))

                gen_task = asyncio.create_task(generate_async())

            try:
                while True:
                    msg_type, data = await asyncio.get_event_loop().run_in_executor(
                        None, lambda: chunk_queue.get(timeout=30)
                    )

                    if msg_type == "chunk":
                        audio_chunk = data
                        if upsampler and upsampler.enabled:
                            audio_chunk = upsampler.upsample_chunks(
                                audio_chunk, sample_rate=SAMPLE_RATE
                            )

                        pcm_data = (audio_chunk * 32767).astype(np.int16)
                        audio_base64 = base64.b64encode(pcm_data.tobytes()).decode(
                            "utf-8"
                        )

                        event_data = {
                            "type": "speech.audio.delta",
                            "audio": audio_base64,
                        }
                        yield f"data: {json.dumps(event_data)}\n\n"

                    elif msg_type == "done":
                        token_counts = data
                        event_data = {
                            "type": "speech.audio.done",
                            "usage": {
                                "input_tokens": token_counts["input"],
                                "output_tokens": token_counts["output"],
                                "total_tokens": token_counts["input"]
                                + token_counts["output"],
                            },
                        }
                        yield f"data: {json.dumps(event_data)}\n\n"
                        break

                    elif msg_type == "error":
                        error_data = {"type": "error", "error": data}
                        yield f"data: {json.dumps(error_data)}\n\n"
                        break

            finally:
                await gen_task

        return StreamingResponse(
            sse_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # Raw audio streaming mode
    elif request.stream_format == "audio":

        async def audio_stream_generator():
            import queue as thread_queue

            chunk_queue = thread_queue.Queue()

            estimated_duration = estimate_duration(request.input)
            use_long_form = (
                request.enable_long_form
                and estimated_duration > LONG_FORM_THRESHOLD_SECONDS
            )

            if use_long_form:
                print(
                    f"[Server] Using long-form audio streaming (estimated {estimated_duration:.1f}s)"
                )

                async def generate_async_long_form():
                    try:
                        chunks = split_into_sentences(
                            request.input,
                            max_duration_seconds=request.max_chunk_duration
                            or LONG_FORM_CHUNK_DURATION,
                        )
                        total_chunks = len(chunks)

                        for i, text_chunk in enumerate(chunks):

                            class ChunkList(list):
                                def append(self, chunk):
                                    super().append(chunk)
                                    chunk_queue.put(("chunk", chunk))

                            audio_writer = StreamingAudioWriter(
                                player,
                                output_file=None,
                                chunk_size=CHUNK_SIZE,
                                lookback_frames=LOOKBACK_FRAMES,
                            )
                            audio_writer.audio_chunks = ChunkList()
                            audio_writer.start()

                            chunk_prompt = f"{speaker}: {text_chunk}"
                            result = await generator._generate_async(
                                chunk_prompt,
                                audio_writer,
                                max_tokens=request.max_new_tokens,
                            )
                            audio_writer.finalize()

                            if i < total_chunks - 1:
                                silence_samples = int(
                                    (
                                        request.silence_duration
                                        or LONG_FORM_SILENCE_DURATION
                                    )
                                    * SAMPLE_RATE
                                )
                                silence = np.zeros(silence_samples, dtype=np.float32)
                                chunk_queue.put(("chunk", silence))

                        chunk_queue.put(("done", None))
                    except Exception as e:
                        print(f"Generation error: {e}")
                        import traceback

                        traceback.print_exc()
                        chunk_queue.put(("error", str(e)))

                gen_task = asyncio.create_task(generate_async_long_form())
            else:
                print(
                    f"[Server] Using standard audio streaming (estimated {estimated_duration:.1f}s)"
                )

                class ChunkList(list):
                    def append(self, chunk):
                        super().append(chunk)
                        chunk_queue.put(("chunk", chunk))

                audio_writer = StreamingAudioWriter(
                    player,
                    output_file=None,
                    chunk_size=CHUNK_SIZE,
                    lookback_frames=LOOKBACK_FRAMES,
                )
                audio_writer.audio_chunks = ChunkList()

                async def generate_async():
                    try:
                        audio_writer.start()
                        result = await generator._generate_async(
                            prompt_text, audio_writer, max_tokens=request.max_new_tokens
                        )
                        audio_writer.finalize()

                        chunk_queue.put(("done", None))
                    except Exception as e:
                        print(f"Generation error: {e}")
                        import traceback

                        traceback.print_exc()
                        chunk_queue.put(("error", str(e)))

                gen_task = asyncio.create_task(generate_async())

            try:
                while True:
                    msg_type, data = await asyncio.get_event_loop().run_in_executor(
                        None, lambda: chunk_queue.get(timeout=30)
                    )

                    if msg_type == "chunk":
                        audio_chunk = data
                        if upsampler and upsampler.enabled:
                            audio_chunk = upsampler.upsample_chunks(
                                audio_chunk, sample_rate=SAMPLE_RATE
                            )

                        pcm_data = (audio_chunk * 32767).astype(np.int16)
                        yield pcm_data.tobytes()

                    elif msg_type == "done":
                        break

                    elif msg_type == "error":
                        print(f"Error during streaming: {data}")
                        break

            finally:
                await gen_task

        return StreamingResponse(
            audio_stream_generator(),
            media_type="audio/pcm",
            headers={
                "X-Sample-Rate": str(
                    UPSAMPLED_SAMPLE_RATE
                    if (upsampler and upsampler.enabled)
                    else SAMPLE_RATE
                ),
                "X-Channels": "1",
                "X-Bit-Depth": "16",
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    # Non-streaming mode (complete audio file)
    else:
        try:
            estimated_duration = estimate_duration(request.input)
            use_long_form = request.enable_long_form and estimated_duration > 15.0

            if use_long_form:
                print(
                    f"[Server] Using long-form generation (estimated {estimated_duration:.1f}s)"
                )
                result = await generator.generate_long_form_async(
                    text=request.input,
                    voice=speaker,
                    player=player,
                    max_chunk_duration=request.max_chunk_duration
                    or LONG_FORM_CHUNK_DURATION,
                    silence_duration=request.silence_duration
                    or LONG_FORM_SILENCE_DURATION,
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

                audio_writer.finalize()

                if not audio_writer.audio_chunks:
                    raise HTTPException(status_code=500, detail="No audio generated")

                full_audio = np.concatenate(audio_writer.audio_chunks)

            if upsampler and upsampler.enabled:
                full_audio = upsampler.upsample(full_audio, sample_rate=SAMPLE_RATE)
                output_sample_rate = UPSAMPLED_SAMPLE_RATE
            else:
                output_sample_rate = SAMPLE_RATE

            if request.response_format == "pcm":
                pcm_data = (full_audio * 32767).astype(np.int16)
                return Response(
                    content=pcm_data.tobytes(),
                    media_type="application/octet-stream",
                    headers={
                        "Content-Type": "application/octet-stream",
                        "X-Sample-Rate": str(output_sample_rate),
                        "X-Channels": "1",
                        "X-Bit-Depth": "16",
                    },
                )
            else:
                wav_buffer = io.BytesIO()
                wav_write(wav_buffer, output_sample_rate, full_audio)
                wav_buffer.seek(0)
                return Response(content=wav_buffer.read(), media_type="audio/wav")

        except Exception as e:
            print(e)
            raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate")
async def simple_generate(request: GenerateRequest):
    """Simple generation endpoint returning wav audio"""
    if not generator or not player:
        raise HTTPException(status_code=503, detail="TTS not initialized")

    try:
        normalized_text = normalize_text(request.text)
        prompt_text = f"{request.speaker_id}: {normalized_text}"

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
        raise HTTPException(status_code=500, detail=str(e))


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description="KaniTTS Server")
    parser.add_argument("--port", type=int, default=8002, help="Port to run on")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--gpu", type=int, default=0, help="GPU device ID")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    print(f"🚀 Starting server on {args.host}:{args.port} (GPU {args.gpu})")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
