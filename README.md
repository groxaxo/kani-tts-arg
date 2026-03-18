# KaniTTS Argentinian Spanish TTS

A finetuned Text-to-Speech model for Argentinian Spanish, packaged as a FastAPI server with OpenAI-compatible endpoints and VLLM acceleration.

## Features

- 🇦🇷 **Argentinian Spanish** - Finetuned on native Argentinian speaker data
- 🚀 **VLLM Accelerated** - Fast inference with AsyncLLMEngine and LoRA loading
- 🏆 **Benchmark-backed default checkpoint** - `checkpoint-2500` is the current Spanish WER winner
- 🧼 **Kokoro-style pre-sanitization** - TTS requests are cleaned before prompt construction
- 🔌 **OpenAI Compatible** - `/v1/audio/speech` and `/v1/audio/transcriptions`
- 🔎 **/v1 discovery support** - `GET /v1` and `GET /v1/audio/voices`
- 📡 **Streaming Support** - Real-time audio generation with SSE and raw PCM modes
- 🎵 **Audio Upsampling** - Optional 22kHz → 44kHz/48kHz enhancement
- 📝 **Smart long-form chunking** - Targets a safe chunk window around 30 words
- 🎙️ **ASR Transcriptions** - Insanely Fast Whisper endpoint with lazy loading
- ⚡ **3060-friendly startup** - GPU memory utilization auto-sizes from free VRAM
- 🐍 **Easy Setup** - Single conda environment setup

## Recent Changes (Kokoro-style sanitization + checkpoint benchmark)

- **Checkpoint benchmark winner**: `checkpoint-2500` is now the default and recommended checkpoint.
- **Spanish WER ranking** (10 optimal-length Spanish phrases, `/v1/audio/speech`, Whisper `large-v3`, accent-insensitive WER):
  - `checkpoint-2500`: mean `0.138`, max `0.367`
  - `checkpoint-1500`: mean `0.162`, max `0.448`
  - `checkpoint-16480`: mean `0.186`, max `0.400`
  - `checkpoint-11500`: mean `0.291`, max `0.893`
  - The remaining `29` checkpoints either failed startup or missed the WER thresholds.
- **Kokoro-style TTS pre-sanitization**: TTS now routes requests through `pre_sanitize_tts_text()` before prompt construction.
- **Requested language heuristic**: TTS auto-detects Spanish only when the text contains `áéíóúüñ¿¡`; otherwise it uses the English normalization path. The request `language` field is accepted but ignored for TTS.
- **Response headers**: `/v1/audio/speech` now returns `X-Detected-Language`, and echoes any ignored hint in `X-Ignored-Language-Hint`.
- **/v1 API discovery**: added `GET /v1` and `GET /v1/audio/voices`.
- **Smart long-form chunking**: long-form chunking keeps chunks near a safe ~30-word target to stay below the observed dragging zone.
- **New ASR endpoint**: `POST /v1/audio/transcriptions` powered by `insanely-fast-whisper` with **lazy loading**:
  - Whisper pipeline is **not loaded at startup**.
  - It loads on first transcription request and then stays cached in memory for reuse.

## Available Checkpoints

**Recommended Checkpoints:**
- **`checkpoint-2500`** - Best full-sweep Spanish WER (**default / recommended**)
- **`checkpoint-1500`** - Runner-up by WER
- **`checkpoint-16480`** - Strong late checkpoint, but not the best by WER
- **`checkpoint-11500`** - Viable, but clearly behind the top three

<details>
<summary>All 33 Checkpoints (click to expand)</summary>

| Checkpoint | Training Steps | Notes |
|------------|----------------|-------|
| `checkpoint-500` | 500 | Early training |
| `checkpoint-1000` | 1000 | Early training |
| `checkpoint-1500` | 1500 | **Runner-up** |
| `checkpoint-2000` | 2000 | Early training |
| `checkpoint-2500` | 2500 | **Best WER - Recommended** |
| `checkpoint-3000` | 3000 | Early training |
| `checkpoint-3500` | 3500 | Early training |
| `checkpoint-4000` | 4000 | Mid training |
| `checkpoint-4500` | 4500 | Mid training |
| `checkpoint-5000` | 5000 | Mid training |
| `checkpoint-5500` | 5500 | Mid training |
| `checkpoint-6000` | 6000 | Mid training |
| `checkpoint-6500` | 6500 | Mid training |
| `checkpoint-7000` | 7000 | Mid training |
| `checkpoint-7500` | 7500 | Startup failure in current benchmark |
| `checkpoint-8000` | 8000 | Refined |
| `checkpoint-8500` | 8500 | Refined |
| `checkpoint-9000` | 9000 | Refined |
| `checkpoint-9500` | 9500 | Refined |
| `checkpoint-10000` | 10000 | Refined |
| `checkpoint-10500` | 10500 | Refined |
| `checkpoint-11000` | 11000 | Enhanced |
| `checkpoint-11500` | 11500 | Kept, but weaker |
| `checkpoint-12000` | 12000 | Enhanced |
| `checkpoint-12500` | 12500 | Enhanced |
| `checkpoint-13000` | 13000 | More training |
| `checkpoint-13500` | 13500 | More training |
| `checkpoint-14000` | 14000 | More training |
| `checkpoint-14500` | 14500 | Advanced |
| `checkpoint-15000` | 15000 | Advanced |
| `checkpoint-15500` | 15500 | Advanced |
| `checkpoint-16000` | 16000 | Advanced |
| `checkpoint-16480` | 16480 | Strong late checkpoint |

</details>

## Checkpoint Benchmark (Whisper large-v3, Spanish)

The default checkpoint is based on a full sweep of all `33` checkpoint directories using the live `POST /v1/audio/speech` path, `10` Spanish phrases near the empirically safe chunk length, and remote Whisper `large-v3` scoring (`language=es`). WER is accent-insensitive. Checkpoints were discarded early if the first `3` phrases averaged above `0.45`, and discarded at the end if the full `10`-phrase mean exceeded `0.35`.

| Rank | Checkpoint | Mean WER | Max WER | Status |
|------|------------|---------:|--------:|--------|
| 1 | `checkpoint-2500` | `0.138` | `0.367` | **Winner / default** |
| 2 | `checkpoint-1500` | `0.162` | `0.448` | Runner-up |
| 3 | `checkpoint-16480` | `0.186` | `0.400` | Best late-stage checkpoint |
| 4 | `checkpoint-11500` | `0.291` | `0.893` | Kept, but clearly weaker |

The remaining `29` checkpoints either failed startup or never stayed under the WER thresholds.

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

# Start server with VLLM acceleration and the default benchmark winner
python server.py

# Example deploy on an RTX 3060 at port 8020
export KANI_CHECKPOINT=checkpoints/checkpoint-2500
python server.py --port 8020 --gpu 2

# Or use the run script (background with nohup)
chmod +x run.sh
./run.sh
```

`server.py` now auto-sizes `gpu_memory_utilization` from free VRAM, which makes 12 GB cards such as the RTX 3060 much more forgiving.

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

## API Endpoints

### Health Check
```
GET /health
```

### API Discovery
```
GET /v1
```

### List Models (OpenAI compatible)
```
GET /v1/models
```

### List Voices
```
GET /v1/audio/voices
```

### Generate Speech (OpenAI compatible)
```
POST /v1/audio/speech
Content-Type: application/json

{
  "input": "Text to convert to speech",
  "voice": "ar4766",                    // Speaker ID (optional)
  "language": "es",                     // Accepted but ignored for TTS
  "response_format": "wav",             // wav or pcm
  "stream_format": "sse",               // sse, audio, or null (non-streaming)
  "temperature": 0.7,                    // 0.1-1.5
  "top_p": 0.9,                          // 0.1-1.0
  "repetition_penalty": 1.2,             // 1.0-2.0
  "max_new_tokens": 1200,                // Max audio tokens
  "enable_long_form": true,              // Auto-chunk for long texts
  "max_chunk_duration": 20.0,            // Seconds per chunk (long-form)
  "silence_duration": 0.3                // Silence between chunks (seconds)
}
```

Notes:
- TTS always auto-detects the sanitization path from the input text and ignores the provided `language` field.
- Spanish is detected only when the text contains `áéíóúüñ¿¡`; otherwise the English normalization path is used.
- Plain ASCII Spanish therefore follows the English-style normalization path by design, because the detection heuristic is intentionally simple.
- Responses include `X-Detected-Language`, and include `X-Ignored-Language-Hint` when a hint was supplied.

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
  "language": "es",          // Accepted but ignored for TTS
  "temperature": 0.7
}
```

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `KANI_BASE_MODEL` | `nineninesix/kani-tts-400m-es` | Base model from HuggingFace |
| `KANI_CHECKPOINT` | `checkpoints/checkpoint-2500` | LoRA checkpoint path |
| `KANI_SPEAKER` | `ar4766` | Default speaker ID |
| `IFW_MODEL_NAME` | `distil-whisper/distil-large-v2` | Default ASR model for `/v1/audio/transcriptions` |
| `IFW_BATCH_SIZE` | `24` | ASR batch size |
| `IFW_CHUNK_LENGTH_S` | `30` | ASR chunk length (seconds) |
| `IFW_USE_FLASH` | `true` | Enable Flash Attention 2 for ASR pipeline |
| `IFW_DEVICE_ID` | auto | ASR device override (`0`, `1`, `mps`, `cpu`, etc.) |

### Switching Checkpoints

```bash
# Use checkpoint 2500 (default / benchmark winner)
python server.py

# Use checkpoint 1500 (runner-up)
export KANI_CHECKPOINT=checkpoints/checkpoint-1500
python server.py

# Use checkpoint 16480 (best late checkpoint)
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
    ├── checkpoint-2500/   # Default / benchmark winner (21MB)
    ├── checkpoint-1500/   # Runner-up (21MB)
    └── checkpoint-16480/  # Best late checkpoint (21MB)
```

## Technical Details

- **Base Model**: `nineninesix/kani-tts-400m-es` (400M parameters)
- **Finetuning**: LoRA adapters trained on Argentinian Spanish speakers
- **Checkpoint**: 2500 training steps (default / benchmark winner)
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
| `KANI_CHECKPOINT` | `checkpoints/checkpoint-2500` | LoRA checkpoint path |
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
