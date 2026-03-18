# VLLM Migration Guide

This repository has been successfully adapted to use VLLM for faster inference, following the pattern from `kanitts-vllm`.

## What Was Adapted

The following components were migrated from `kanitts-vllm`:

### 1. Audio Processing (`audio/`)
- **player.py**: LLMAudioPlayer class for audio codec decoding
- **streaming.py**: StreamingAudioWriter for real-time audio generation with sliding window
- **upsampler.py**: FlashSRUpsampler for 22kHz → 44kHz/48kHz upsampling

### 2. Generation Logic (`generation/`)
- **vllm_generator.py**: VLLMTTSGenerator class using VLLM's AsyncLLMEngine for fast inference
- **chunking.py**: Text chunking utilities for long-form generation

### 3. Text Processing (`utils/`)
- **text_processing.py**: Text normalization (numbers, URLs, emails, etc.)

### 4. Server (`server.py`)
- Updated to use VLLM with streaming support
- Supports three modes:
  - Non-streaming (complete audio file)
  - SSE streaming (Server-Sent Events with base64 audio)
  - Raw audio streaming (PCM)

## Key Features

### 🚀 Performance Improvements
- **VLLM AsyncLLMEngine**: Significant speedup over standard transformers inference
- **Streaming support**: Real-time audio generation as tokens are produced
- **Sliding window decoder**: Efficient audio decoding with lookback context

### 🎵 Audio Quality
- **Audio upsampling**: Optional 22kHz → 44kHz/48kHz using librosa
- **Long-form generation**: Automatic text chunking for texts >15 seconds
- **Silence detection**: Prevents infinite generation

### 📡 API Compatibility
- **OpenAI-compatible**: `/v1/audio/speech` endpoint
- **Streaming formats**: SSE and raw PCM
- **Backward compatible**: Original `/generate` endpoint preserved

## Installation

```bash
# Install new dependencies
pip install -r requirements.txt
```

## Configuration

Environment variables:
- `KANI_BASE_MODEL`: Base model (default: `nineninesix/kani-tts-400m-es`)
- `KANI_CHECKPOINT`: Finetuned checkpoint (default: `checkpoints/checkpoint-2500`)
- `KANI_SPEAKER`: Default speaker ID (default: `ar4766`)

## Usage

### Start the Server
```bash
python server.py --port 8002 --gpu 0
```

### Example Requests

#### Non-streaming (WAV)
```bash
curl -X POST http://localhost:8002/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "input": "Hola, ¿cómo estás?",
    "voice": "ar4766",
    "response_format": "wav"
  }' --output output.wav
```

#### Streaming (SSE)
```bash
curl -X POST http://localhost:8002/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "input": "Este es un ejemplo de generación continua.",
    "voice": "ar4766",
    "stream_format": "sse"
  }'
```

#### Streaming (Raw PCM)
```bash
curl -X POST http://localhost:8002/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "input": "Audio en tiempo real.",
    "voice": "ar4766",
    "stream_format": "audio"
  }' --output output.pcm
```

## VLLM Parameters

The VLLM generator uses these defaults (configurable in `server.py`):
- `tensor_parallel_size`: 1 (single GPU)
- `gpu_memory_utilization`: 0.9
- `max_model_len`: 2048
- `dtype`: bfloat16

## Differences from Original

1. **Faster inference**: VLLM instead of standard transformers.generate()
2. **Async streaming**: Real-time audio generation
3. **Better memory management**: VLLM's optimized KV cache
4. **Audio upsampling**: Optional 44kHz/48kHz output

## Backward Compatibility

The original `inference.py` is preserved for backward compatibility. You can still use:
```python
from inference import KaniModel, NemoAudioPlayer
```

However, for new deployments, the VLLM-based `server.py` is recommended.
