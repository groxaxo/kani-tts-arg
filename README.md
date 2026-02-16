# KaniTTS Argentinian Spanish TTS

A finetuned Text-to-Speech model for Argentinian Spanish, packaged as a FastAPI server with OpenAI-compatible endpoints and VLLM acceleration.

## Features

- 🇦🇷 **Argentinian Spanish** - Finetuned on native Argentinian speaker data
- 🚀 **VLLM Accelerated** - Significantly faster inference with VLLM AsyncLLMEngine
- 🎯 **Multiple Checkpoints** - Includes steps 7500, 11000, and 16480
- 🔌 **OpenAI Compatible** - Drop-in replacement for OpenAI TTS API
- 📡 **Streaming Support** - Real-time audio generation with SSE and raw PCM modes
- 🎵 **Audio Upsampling** - Optional 22kHz → 44kHz/48kHz enhancement
- 📝 **Long-form Generation** - Automatic text chunking for texts >15 seconds
- 🎙️ **ASR Transcriptions** - Insanely Fast Whisper endpoint with lazy model loading
- ⚡ **Fast Inference** - GPU-accelerated generation with optimized KV cache
- 🐍 **Easy Setup** - Single conda environment setup

## Recent Changes (Supertonic parity + ASR)

- **Supertonic-style sanitization path**: TTS requests now use lightweight text sanitization before prompt construction.
- **Supertonic chunking parity**: long-form chunking now follows paragraph + sentence chunk logic aligned with Supertonic behavior.
- **Supertonic streaming parity**: audio is generated once, then streamed to clients in fixed-size byte chunks.
- **Long-form defaults updated**:
  - `max_chunk_duration`: `20.0` seconds
  - `silence_duration`: `0.3` seconds
- **New ASR endpoint**: `POST /v1/audio/transcriptions` powered by `insanely-fast-whisper` with **lazy loading**:
  - Whisper pipeline is **not loaded at startup**.
  - It loads on first transcription request and then stays cached in memory for reuse.

## Available Checkpoints

**Recommended Checkpoints:**
- **`checkpoint-7500`** - Balanced quality, good starting point
- **`checkpoint-11500`** - Enhanced training, refined output  
- **`checkpoint-16480`** - Final checkpoint, most trained (currently deployed)

<details>
<summary>All 33 Checkpoints (click to expand)</summary>

| Checkpoint | Training Steps | Notes |
|------------|----------------|-------|
| `checkpoint-500` | 500 | Early training |
| `checkpoint-1000` | 1000 | Early training |
| `checkpoint-1500` | 1500 | Early training |
| `checkpoint-2000` | 2000 | Early training |
| `checkpoint-2500` | 2500 | Early training |
| `checkpoint-3000` | 3000 | Early training |
| `checkpoint-3500` | 3500 | Early training |
| `checkpoint-4000` | 4000 | Mid training |
| `checkpoint-4500` | 4500 | Mid training |
| `checkpoint-5000` | 5000 | Mid training |
| `checkpoint-5500` | 5500 | Mid training |
| `checkpoint-6000` | 6000 | Mid training |
| `checkpoint-6500` | 6500 | Mid training |
| `checkpoint-7000` | 7000 | Mid training |
| `checkpoint-7500` | 7500 | **Recommended** |
| `checkpoint-8000` | 8000 | Refined |
| `checkpoint-8500` | 8500 | Refined |
| `checkpoint-9000` | 9000 | Refined |
| `checkpoint-9500` | 9500 | Refined |
| `checkpoint-10000` | 10000 | Refined |
| `checkpoint-10500` | 10500 | Refined |
| `checkpoint-11000` | 11000 | Enhanced |
| `checkpoint-11500` | 11500 | **Recommended** |
| `checkpoint-12000` | 12000 | Enhanced |
| `checkpoint-12500` | 12500 | Enhanced |
| `checkpoint-13000` | 13000 | More training |
| `checkpoint-13500` | 13500 | More training |
| `checkpoint-14000` | 14000 | More training |
| `checkpoint-14500` | 14500 | Advanced |
| `checkpoint-15000` | 15000 | Advanced |
| `checkpoint-15500` | 15500 | Advanced |
| `checkpoint-16000` | 16000 | Advanced |
| `checkpoint-16480` | 16480 | **Final - Recommended** |

</details>


## Quick Start

### 1. Setup Environment

```bash
# Run setup script (recommended)
chmod +x setup.sh
./setup.sh

# Or create manually:
conda create -n kanitts-arg python=3.10 -y
conda activate kanitts-arg
pip install -r requirements.txt
```

### 1.1 Install Insanely Fast Whisper CLI (optional direct CLI usage)

```bash
conda activate kanitts-arg
pip install insanely-fast-whisper --ignore-requires-python

# Quick CLI transcription
insanely-fast-whisper --file-name /path/to/audio.wav
```

### 2. Start Server (VLLM Mode)

```bash
# Activate environment
conda activate kanitts-arg

# Start server with VLLM acceleration (default)
python server.py

# Or use the run script (background with nohup)
chmod +x run.sh
./run.sh
```

### 3. Test API

```bash
# Health check
curl http://localhost:8002/health

# Generate speech (non-streaming)
curl -X POST http://localhost:8002/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input": "Hola, ¿cómo estás? Soy un modelo de síntesis de voz argentino."}' \
  --output test.wav

# Generate speech (SSE streaming)
curl -X POST http://localhost:8002/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input": "Generación continua de audio.", "stream_format": "sse"}'
```

### 2. Start the Server

```bash
# Activate environment
conda activate kanitts-arg

# Start server (foreground)
python server.py

# Or use the run script (background with nohup)
chmod +x run.sh
./run.sh
```

### 3. Test the API

```bash
# Health check
curl http://localhost:8002/health

# Generate speech
curl -X POST http://localhost:8002/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input": "Hola, ¿cómo estás? Soy un modelo de síntesis de voz argentino."}' \
  --output test.wav
```

## API Endpoints

### Health Check
```
GET /health
```

### List Models (OpenAI compatible)
```
GET /v1/models
```

### Generate Speech (OpenAI compatible)
```
POST /v1/audio/speech
Content-Type: application/json

{
  "input": "Text to convert to speech",
  "voice": "ar4766",                    // Speaker ID (optional)
  "response_format": "wav",             // wav or pcm
  "stream_format": "sse",               // sse, audio, or null (non-streaming)
  "temperature": 0.7,                   // 0.1-1.5
  "top_p": 0.9,                        // 0.1-1.0
  "repetition_penalty": 1.2,            // 1.0-2.0
  "max_new_tokens": 1200,               // Max audio tokens
  "enable_long_form": true,              // Auto-chunk for long texts
  "max_chunk_duration": 20.0,          // Seconds per chunk (long-form)
  "silence_duration": 0.3              // Silence between chunks (seconds)
}
```

### Transcribe Audio (OpenAI compatible)
```
POST /v1/audio/transcriptions
Content-Type: multipart/form-data

file=<audio_file>
model_name=distil-whisper/distil-large-v2   # optional
task=transcribe                              # transcribe | translate
language=es                                  # optional, blank = auto-detect
batch_size=24                                # optional
timestamp=chunk                              # chunk | word
flash=true                                   # optional
```

Example:
```bash
curl -X POST http://localhost:8002/v1/audio/transcriptions \
  -F "file=@/tmp/sample.wav" \
  -F "model_name=distil-whisper/distil-large-v2" \
  -F "task=transcribe" \
  -F "timestamp=chunk"
```

### Simple Generate
```
POST /generate
Content-Type: application/json

{
  "text": "Text to convert",
  "speaker_id": "ar4766",
  "temperature": 0.7
}
```

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `KANI_BASE_MODEL` | `nineninesix/kani-tts-400m-es` | Base model from HuggingFace |
| `KANI_CHECKPOINT` | `checkpoints/checkpoint-7500` | LoRA checkpoint path |
| `KANI_SPEAKER` | `ar4766` | Default speaker ID |
| `IFW_MODEL_NAME` | `distil-whisper/distil-large-v2` | Default ASR model for `/v1/audio/transcriptions` |
| `IFW_BATCH_SIZE` | `24` | ASR batch size |
| `IFW_CHUNK_LENGTH_S` | `30` | ASR chunk length (seconds) |
| `IFW_USE_FLASH` | `true` | Enable Flash Attention 2 for ASR pipeline |
| `IFW_DEVICE_ID` | auto | ASR device override (`0`, `1`, `mps`, `cpu`, etc.) |

### Switching Checkpoints

```bash
# Use checkpoint 7500 (default)
python server.py

# Use checkpoint 11000
export KANI_CHECKPOINT=checkpoints/checkpoint-11000
python server.py

# Use checkpoint 16480 (final)
export KANI_CHECKPOINT=checkpoints/checkpoint-16480
python server.py
```

### Command Line Arguments

```bash
python server.py --port 8080 --host 0.0.0.0 --gpu 1
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--port` | 8002 | Server port |
| `--host` | 0.0.0.0 | Host to bind |
| `--gpu` | 0 | GPU device ID |

## Project Structure

```
kani-tts-arg/
├── server.py               # FastAPI server with VLLM
├── inference.py            # Legacy model loading (backward compatible)
├── config_loader.py        # Configuration management
├── requirements.txt        # Python dependencies (includes vllm)
├── setup.sh               # Environment setup script
├── run.sh                 # Quick start script
├── asr/                   # Insanely Fast Whisper integration
│   └── insanely_fast_whisper_service.py  # Lazy-loaded ASR service
├── config/                # Configuration files
│   ├── model_config.yaml
│   └── inference_config.yaml
├── audio/                 # Audio processing modules
│   ├── player.py          # LLMAudioPlayer (codec decoding)
│   ├── streaming.py       # StreamingAudioWriter (sliding window)
│   └── upsampler.py       # FlashSRUpsampler (22kHz→44kHz)
├── generation/            # VLLM-based generation
│   ├── vllm_generator.py  # VLLMTTSGenerator (async streaming)
│   └── chunking.py       # Text chunking utilities
├── utils/                 # Utility functions
│   └── text_processing.py # Text normalization
└── checkpoints/           # Model checkpoints
    ├── checkpoint-7500/   # Default (21MB)
    ├── checkpoint-11000/  # Mid training (21MB)
    └── checkpoint-16480/  # Final (21MB)
```

## Technical Details

- **Base Model**: `nineninesix/kani-tts-400m-es` (400M parameters)
- **Finetuning**: LoRA adapters trained on Argentinian Spanish speakers
- **Checkpoint**: 7500 training steps (default)
- **Inference Engine**: VLLM AsyncLLMEngine with optimized KV cache
- **Audio Codec**: NVIDIA NeMo Nano Codec (22kHz, 0.6kbps)
- **Sample Rate**: 22050 Hz (configurable to 44100/48000 Hz with upsampling)
- **Speaker ID**: `ar4766` (Argentinian female)
- **Streaming**: Sliding window decoder with lookback context

### VLLM Configuration

| Parameter | Default | Description |
|-----------|----------|-------------|
| `tensor_parallel_size` | 1 | Number of GPUs for tensor parallelism |
| `gpu_memory_utilization` | 0.9 | Fraction of GPU memory to use |
| `max_model_len` | 2048 | Maximum sequence length |
| `dtype` | bfloat16 | Data type for inference |

### Streaming Modes

1. **Non-streaming** (`stream_format: null`): Complete audio file returned
2. **SSE Streaming** (`stream_format: "sse"`): Server-Sent Events with base64 audio chunks
3. **Raw Audio Streaming** (`stream_format: "audio"`): Raw PCM audio stream for real-time playback

## Python Usage

```python
import requests

# Generate speech
response = requests.post(
    "http://localhost:8002/v1/audio/speech",
    json={
        "input": "¿Querés que te cuente un cuento?",
        "voice": "ar4766",
        "temperature": 0.7,
    }
)

with open("output.wav", "wb") as f:
    f.write(response.content)
```

## Troubleshooting

### CUDA not available
Make sure you have CUDA-compatible PyTorch installed:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### Model loading slow
First run downloads the base model from HuggingFace. Subsequent runs use cached model.

### Out of memory
Reduce `max_new_tokens` or use a GPU with more VRAM (minimum 4GB recommended).

## Docker Deployment

### Build with Docker

```bash
# Build the Docker image
docker build -t kanitts-arg:latest .

# Run with Docker Compose (recommended)
docker-compose up -d

# Or run manually
docker run -d --gpus all \
  -p 8002:8002 \
  -e CUDA_VISIBLE_DEVICES=0 \
  -v $(pwd)/checkpoints:/app/checkpoints:ro \
  kanitts-arg:latest
```

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `CUDA_VISIBLE_DEVICES` | `0` | GPU device to use |
| `KANI_BASE_MODEL` | `nineninesix/kani-tts-400m-es` | Base model from HuggingFace |
| `KANI_CHECKPOINT` | `checkpoints/checkpoint-7500` | LoRA checkpoint path |
| `KANI_SPEAKER` | `ar4766` | Default speaker ID |

## Performance Benchmarks

### Real-Time Factor (RTF) Tests

Tested on **NVIDIA GeForce RTX 3090 (25.3 GB VRAM)** with VLLM AsyncLLMEngine.

RTF (Real-Time Factor) = Generation Time / Audio Duration
- **RTF < 0.3**: Excellent for real-time streaming
- **RTF < 0.5**: Real-time capable
- **RTF < 1.0**: Near real-time

#### Test Results (GPU 1)

| Text Length | Audio Duration | Generation Time | RTF | Status |
|-------------|-----------------|-----------------|------|--------|
| Short (18 chars) | 3.25s | 0.77s | 0.236 | ✅ Very Fast |
| Medium (96 chars) | 6.67s | 1.59s | 0.239 | ✅ Very Fast |
| Long (188 chars) | 8.77s | 2.07s | 0.235 | ✅ Very Fast |

**Summary**:
- **Average RTF**: 0.237 (very fast)
- **Model Load Time**: ~30s (including VLLM engine initialization)
- **Codec Load Time**: ~8s
- **Total Startup Time**: ~38s
- **Speedup vs Standard Transformers**: ~3.5x faster (standard RTF: 0.8-1.2, VLLM RTF: 0.237)

The model achieves **~4.2x real-time speed** (RTF = 0.237), enabling smooth streaming audio generation with VLLM acceleration.

#### Test Texts

- **Short**: "Hola, ¿cómo estás?"
- **Medium**: "Hola, soy un modelo de síntesis de voz en español argentino. Este es un texto de duración media."
- **Long**: "Este es un texto más largo que sirve para evaluar el rendimiento del modelo de texto a voz cuando se procesan textos de mayor duración. El sistema utiliza VLLM para acelerar la inferencia."

### Performance Optimization Tips

1. **Use VLLM**: 3-5x faster than standard transformers inference
2. **Streaming Mode**: Enables real-time playback as audio generates
3. **KV Cache Optimization**: Reduces memory usage and improves throughput
4. **GPU Memory**: Target 90% utilization (configurable via `gpu_memory_utilization`)
5. **Batch Processing**: VLLM supports concurrent requests with efficient batching

## License

MIT License - See LICENSE file for details.
