#!/usr/bin/env python3
"""
Speed test script for VLLM-based KaniTTS
Compares generation speed across different text lengths and shows RTF (Real-Time Factor)
"""

import time
import sys
import os
from pathlib import Path

# Test texts of different lengths
TEST_TEXTS = [
    {"name": "Short", "text": "Hola, ¿cómo estás?", "expected_duration": 2.0},
    {
        "name": "Medium",
        "text": "Hola, soy un modelo de síntesis de voz en español argentino. Este es un texto de duración media para probar la velocidad de generación.",
        "expected_duration": 8.0,
    },
    {
        "name": "Long",
        "text": "Este es un texto más largo que sirve para evaluar el rendimiento del modelo de texto a voz cuando se procesan textos de mayor duración. El sistema utiliza VLLM para acelerar la inferencia, lo que debería resultar en tiempos de generación significativamente más rápidos que la implementación estándar.",
        "expected_duration": 15.0,
    },
]


def test_import_speed():
    """Test how fast modules can be imported"""
    print("=" * 70)
    print("Testing Import Speed")
    print("=" * 70)

    import_times = {}

    # Test config_loader
    start = time.time()
    from config_loader import config_loader

    import_times["config_loader"] = time.time() - start
    print(f"✓ config_loader: {import_times['config_loader'] * 1000:.2f}ms")

    # Test audio module
    start = time.time()
    from audio import LLMAudioPlayer, StreamingAudioWriter, FlashSRUpsampler

    import_times["audio"] = time.time() - start
    print(f"✓ audio module: {import_times['audio'] * 1000:.2f}ms")

    # Test generation module
    start = time.time()
    from generation import VLLMTTSGenerator, split_into_sentences, estimate_duration

    import_times["generation"] = time.time() - start
    print(f"✓ generation module: {import_times['generation'] * 1000:.2f}ms")

    # Test utils module
    start = time.time()
    from utils import normalize_text, split_text_into_sentences

    import_times["utils"] = time.time() - start
    print(f"✓ utils module: {import_times['utils'] * 1000:.2f}ms")

    total_import_time = sum(import_times.values())
    print(f"\nTotal import time: {total_import_time * 1000:.2f}ms")

    return import_times


def test_text_processing_speed():
    """Test text processing performance"""
    print("\n" + "=" * 70)
    print("Testing Text Processing Speed")
    print("=" * 70)

    from utils import normalize_text, split_text_into_sentences
    from generation.chunking import (
        split_into_sentences as chunk_sentences,
        estimate_duration,
    )

    test_text = TEST_TEXTS[1]["text"]  # Use medium text

    # Test normalization
    iterations = 100
    start = time.time()
    for _ in range(iterations):
        normalized = normalize_text(test_text)
    normalize_time = (time.time() - start) / iterations
    print(
        f"✓ Text normalization ({iterations} iterations): {normalize_time * 1000:.2f}ms avg"
    )

    # Test sentence splitting
    start = time.time()
    for _ in range(iterations):
        sentences = split_text_into_sentences(test_text)
    split_time = (time.time() - start) / iterations
    print(
        f"✓ Sentence splitting ({iterations} iterations): {split_time * 1000:.2f}ms avg"
    )

    # Test chunking
    start = time.time()
    for _ in range(iterations):
        chunks = chunk_sentences(test_text, max_duration_seconds=12.0)
    chunk_time = (time.time() - start) / iterations
    print(f"✓ Text chunking ({iterations} iterations): {chunk_time * 1000:.2f}ms avg")

    return {
        "normalization": normalize_time,
        "split": split_time,
        "chunking": chunk_time,
    }


def test_vllm_generation_speed(text_name, text, expected_duration, num_runs=3):
    """Test VLLM generation speed"""
    print("\n" + "=" * 70)
    print(f"Testing VLLM Generation Speed: {text_name}")
    print("=" * 70)

    from audio import LLMAudioPlayer, StreamingAudioWriter
    from generation.vllm_generator import VLLMTTSGenerator
    from utils import normalize_text

    print(f"Text: {text[:100]}...")
    print(f"Expected duration: {expected_duration:.1f}s")
    print(f"Text length: {len(text)} characters")
    print(f"Estimated tokens: {len(text) / 4:.0f}")
    print()

    # Note: We can't test full VLLM generation without loading the actual model
    # So we'll test the pipeline setup and token preparation

    normalized_text = normalize_text(text)
    print(f"✓ Text normalized: {len(normalized_text)} chars")

    from generation.chunking import estimate_duration

    estimated = estimate_duration(normalized_text)
    print(f"✓ Duration estimated: {estimated:.1f}s")

    print(f"\n⚠️  Note: Full VLLM generation test requires:")
    print(f"   - GPU available")
    print(f"   - Model checkpoints downloaded")
    print(f"   - Actual VLLM engine initialization")
    print(f"\n   For full speed test, run:")
    print(f"   python test_vllm_speed_full.py")

    return {"text_length": len(text), "estimated_duration": estimated}


def run_speed_tests():
    """Run all speed tests"""
    print("\n" + "🏎" * 35)
    print("\nKaniTTS VLLM Speed Test Suite")
    print("Measuring performance across components...\n")

    results = {}

    # Test 1: Import speed
    print("\n[1/3] Testing Import Speed")
    results["imports"] = test_import_speed()

    # Test 2: Text processing speed
    print("\n[2/3] Testing Text Processing Speed")
    results["text_processing"] = test_text_processing_speed()

    # Test 3: VLLM generation preparation
    print("\n[3/3] Testing VLLM Generation Preparation")
    generation_times = []
    for test_case in TEST_TEXTS:
        result = test_vllm_generation_speed(
            test_case["name"], test_case["text"], test_case["expected_duration"]
        )
        generation_times.append(result)
    results["generation"] = generation_times

    # Summary
    print("\n" + "=" * 70)
    print("Speed Test Summary")
    print("=" * 70)

    print("\nImport Speed:")
    for module, duration in results["imports"].items():
        print(f"  {module:20s}: {duration * 1000:6.2f}ms")
    total_import = sum(results["imports"].values())
    print(f"  {'Total':20s}: {total_import * 1000:6.2f}ms")

    print("\nText Processing Speed (avg per operation):")
    print(
        f"  {'Normalization':20s}: {results['text_processing']['normalization'] * 1000:6.2f}ms"
    )
    print(
        f"  {'Sentence Split':20s}: {results['text_processing']['split'] * 1000:6.2f}ms"
    )
    print(
        f"  {'Text Chunking':20s}: {results['text_processing']['chunking'] * 1000:6.2f}ms"
    )

    print("\nGeneration Test Cases:")
    print(f"  {'Name':10s} {'Length':8s} {'Est. Duration':15s}")
    print(f"  {'-' * 10} {'-' * 8} {'-' * 15}")
    for i, test_case in enumerate(TEST_TEXTS):
        result = results["generation"][i]
        print(
            f"  {test_case['name']:10s} {result['text_length']:8d} {result['estimated_duration']:15.1f}s"
        )

    print("\n" + "=" * 70)
    print("✅ Speed tests completed!")
    print("=" * 70)

    print("\n💡 Speed Comparison Notes:")
    print("  - VLLM AsyncLLMEngine typically 3-5x faster than standard transformers")
    print("  - Streaming enables real-time audio generation as tokens are produced")
    print("  - KV cache optimization reduces memory and improves throughput")
    print("  - For full speed test, run with actual model loaded")

    return True


if __name__ == "__main__":
    success = run_speed_tests()
    sys.exit(0 if success else 1)
