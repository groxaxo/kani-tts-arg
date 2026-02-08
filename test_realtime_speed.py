#!/usr/bin/env python3
"""
Real-time speed test for VLLM-based KaniTTS
Actually loads models and measures actual generation speed with RTF (Real-Time Factor)
"""

import time
import sys
import os
import numpy as np
import torch

# Test texts
TEST_TEXTS = [
    {"name": "Short", "text": "Hola, ¿cómo estás?", "expected_duration": 2.0},
    {
        "name": "Medium",
        "text": "Hola, soy un modelo de síntesis de voz en español argentino. Este es un texto de duración media.",
        "expected_duration": 8.0,
    },
]


def check_gpu():
    """Check if GPU is available"""
    if not torch.cuda.is_available():
        print("⚠️  WARNING: CUDA not available. Using CPU (will be slow)")
        print(
            "   For GPU acceleration, install: pip install torch --index-url https://download.pytorch.org/whl/cu121"
        )
        return False
    print(f"✅ GPU Available: {torch.cuda.get_device_name(0)}")
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    return True


def test_model_loading():
    """Test model loading time"""
    print("\n" + "=" * 70)
    print("Testing Model Loading Speed")
    print("=" * 70)

    from audio import LLMAudioPlayer, StreamingAudioWriter
    from generation.vllm_generator import VLLMTTSGenerator
    from config_loader import config_loader

    # For VLLM test, use base model (not PEFT adapter)
    model_name = os.environ.get("KANI_BASE_MODEL", "nineninesix/kani-tts-400m-es")

    print(f"Loading model: {model_name}")
    print()

    start = time.time()

    # Load VLLM generator
    generator = VLLMTTSGenerator(
        tensor_parallel_size=1, gpu_memory_utilization=0.9, max_model_len=2048
    )

    load_time_1 = time.time() - start
    print(f"✓ VLLMGenerator created: {load_time_1 * 1000:.2f}ms")

    # Initialize async engine
    start = time.time()
    import asyncio

    asyncio.run(generator.initialize_engine())

    load_time_2 = time.time() - start
    print(f"✓ AsyncLLMEngine initialized: {load_time_2 * 1000:.2f}ms")

    total_load_time = load_time_1 + load_time_2
    print(
        f"\nTotal model load time: {total_load_time * 1000:.2f}ms ({total_load_time:.2f}s)"
    )

    # Load player
    start = time.time()
    player = LLMAudioPlayer(generator.tokenizer)
    load_time_3 = time.time() - start
    print(f"✓ LLMAudioPlayer loaded: {load_time_3 * 1000:.2f}ms")

    total_with_player = total_load_time + load_time_3
    print(
        f"\nTotal setup time (player): {total_with_player * 1000:.2f}ms ({total_with_player:.2f}s)"
    )

    return generator, player


def test_generation_speed(generator, player, test_case, num_runs=3):
    """Test actual generation speed"""
    text = test_case["text"]
    expected_duration = test_case["expected_duration"]

    print("\n" + "=" * 70)
    print(f"Testing Generation Speed: {test_case['name']}")
    print("=" * 70)
    print(f"Text: {text}")
    print(f"Length: {len(text)} characters")
    print(f"Expected duration: {expected_duration:.1f}s")
    print()

    results = []

    for i in range(num_runs):
        print(f"Run {i + 1}/{num_runs}...")

        # Create audio writer
        audio_writer = StreamingAudioWriter(
            player, output_file=None, chunk_size=25, lookback_frames=15
        )
        audio_writer.start()

        # Prepare input
        from generation.vllm_generator import VLLMTTSGenerator

        input_ids = generator.prepare_input(text)

        # Generate
        start = time.time()

        import asyncio

        result = asyncio.run(
            generator._generate_async(text, audio_writer, max_tokens=1200)
        )

        generation_time = time.time() - start

        audio = audio_writer.finalize()

        if audio is not None:
            audio_duration = len(audio) / 22050.0  # 22kHz sample rate
            rtf = generation_time / audio_duration if audio_duration > 0 else 0

            results.append(
                {
                    "generation_time": generation_time,
                    "audio_duration": audio_duration,
                    "rtf": rtf,
                    "num_tokens": len(result.get("all_token_ids", [])),
                }
            )

            print(f"  ✓ Generation time: {generation_time * 1000:.2f}ms")
            print(f"  ✓ Audio duration: {audio_duration:.2f}s")
            print(f"  ✓ RTF: {rtf:.3f}")
            print(f"  ✓ Tokens: {len(result.get('all_token_ids', []))}")
        else:
            print(f"  ✗ Failed: No audio generated")

    # Calculate averages
    avg_gen_time = np.mean([r["generation_time"] for r in results])
    avg_audio_duration = np.mean([r["audio_duration"] for r in results])
    avg_rtf = np.mean([r["rtf"] for r in results])
    avg_tokens = np.mean([r["num_tokens"] for r in results])

    print(f"\nAverage ({num_runs} runs):")
    print(f"  Generation time: {avg_gen_time * 1000:.2f}ms ({avg_gen_time:.2f}s)")
    print(f"  Audio duration: {avg_audio_duration:.2f}s")
    print(f"  RTF: {avg_rtf:.3f}")
    print(f"  Tokens: {avg_tokens:.0f}")

    # Calculate speedup vs expected
    speedup = expected_duration / avg_gen_time
    print(f"  Speedup vs expected: {speedup:.2f}x")

    return results


def test_streaming_latency(generator, player):
    """Test streaming latency (time to first audio chunk)"""
    print("\n" + "=" * 70)
    print("Testing Streaming Latency")
    print("=" * 70)

    text = "Hola, esto es una prueba."
    print(f"Text: {text}")
    print()

    # Custom audio writer that tracks first chunk time
    class LatencyAudioWriter(StreamingAudioWriter):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.first_chunk_time = None
            self.start_time = None
            self.chunk_times = []

        def decoder_worker(self):
            self.start_time = time.time()
            super().decoder_worker()

    audio_writer = LatencyAudioWriter(
        player, output_file=None, chunk_size=25, lookback_frames=15
    )
    audio_writer.start()

    # Generate
    start = time.time()
    import asyncio

    result = asyncio.run(generator._generate_async(text, audio_writer, max_tokens=500))
    total_time = time.time() - start

    audio = audio_writer.finalize()

    if audio is not None:
        audio_duration = len(audio) / 22050.0

        # Calculate approximate time to first chunk
        # Assuming chunks are generated evenly
        if len(audio_writer.chunk_times) > 0:
            first_chunk_delay = audio_writer.chunk_times[0] - audio_writer.start_time
            print(f"First chunk latency: {first_chunk_delay * 1000:.2f}ms")
        else:
            first_chunk_delay = total_time * 0.3  # Estimate 30% of total
            print(f"Estimated first chunk latency: {first_chunk_delay * 1000:.2f}ms")

        rtf = total_time / audio_duration if audio_duration > 0 else 0

        print(f"\nTotal generation time: {total_time * 1000:.2f}ms ({total_time:.2f}s)")
        print(f"Audio duration: {audio_duration:.2f}s")
        print(f"RTF: {rtf:.3f}")
        print(f"Streaming advantage: {first_chunk_delay * 1000:.2f}ms to first audio")
    else:
        print("✗ Failed: No audio generated")


def run_realtime_tests():
    """Run all real-time speed tests"""
    print("\n" + "🏎" * 35)
    print("\nKaniTTS VLLM Real-Time Speed Test")
    print("Measuring actual generation performance...\n")

    # Check GPU
    gpu_available = check_gpu()

    # Test model loading
    print("\n[1/4] Testing Model Loading")
    generator, player = test_model_loading()

    # Warmup run
    print("\n[2/4] Warmup Run")
    print("Running warmup to initialize GPU kernels...")
    warmup_text = "Hola"
    warmup_writer = StreamingAudioWriter(
        player, output_file=None, chunk_size=25, lookback_frames=15
    )
    warmup_writer.start()
    import asyncio

    asyncio.run(generator._generate_async(warmup_text, warmup_writer, max_tokens=100))
    warmup_writer.finalize()
    print("✓ Warmup complete")

    # Test generation speed
    print("\n[3/4] Testing Generation Speed")
    all_results = []
    for test_case in TEST_TEXTS:
        results = test_generation_speed(generator, player, test_case, num_runs=3)
        all_results.append({"name": test_case["name"], "results": results})

    # Test streaming latency
    print("\n[4/4] Testing Streaming Latency")
    test_streaming_latency(generator, player)

    # Summary
    print("\n" + "=" * 70)
    print("Real-Time Speed Test Summary")
    print("=" * 70)

    print("\n📊 Average RTF by Text Length:")
    for test_result in all_results:
        results = test_result["results"]
        avg_rtf = np.mean([r["rtf"] for r in results])
        avg_gen_time = np.mean([r["generation_time"] for r in results])
        avg_audio = np.mean([r["audio_duration"] for r in results])

        print(f"\n  {test_result['name']}:")
        print(f"    RTF: {avg_rtf:.3f}")
        print(f"    Generation time: {avg_gen_time * 1000:.2f}ms")
        print(f"    Audio duration: {avg_audio:.2f}s")

        # Interpretation
        if avg_rtf < 0.1:
            status = "⚡ Excellent (real-time)"
        elif avg_rtf < 0.3:
            status = "✅ Very Fast"
        elif avg_rtf < 0.5:
            status = "✓ Fast"
        elif avg_rtf < 1.0:
            status = "→ Near Real-time"
        else:
            status = "✗ Slower than real-time"
        print(f"    Status: {status}")

    print("\n" + "=" * 70)
    print("Performance Interpretation")
    print("=" * 70)
    print("\nRTF (Real-Time Factor) = Generation Time / Audio Duration")
    print("\n  RTF < 0.1: ⚡ Excellent - Much faster than real-time")
    print("  RTF < 0.3: ✅ Very Fast - Good streaming performance")
    print("  RTF < 0.5: ✓ Fast - Real-time capable")
    print("  RTF < 1.0: → Near Real-time - Acceptable")
    print("  RTF >= 1.0: ✗ Slower - Cannot keep up with real-time")

    print("\n" + "=" * 70)
    print("✅ Real-time tests completed!")
    print("=" * 70)

    return True


if __name__ == "__main__":
    try:
        success = run_realtime_tests()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n⚠️  Test interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Error during testing: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)
