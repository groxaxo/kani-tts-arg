#!/usr/bin/env python3
"""
Test script for VLLM-based KaniTTS implementation
Tests basic functionality without running the full server
"""

import sys
import os
import time


def test_imports():
    """Test that all required modules can be imported"""
    print("=" * 60)
    print("Testing Module Imports")
    print("=" * 60)

    try:
        print("✓ Testing config_loader...")
        from config_loader import config_loader

        print(
            f"  Model config loaded: {config_loader.get_model_config().tokenizer.vocab_size}"
        )
        print(
            f"  Inference config loaded: {config_loader.get_inference_config().generation.temperature}"
        )
    except Exception as e:
        print(f"✗ config_loader import failed: {e}")
        return False

    try:
        print("\n✓ Testing audio module...")
        from audio import LLMAudioPlayer, StreamingAudioWriter, FlashSRUpsampler

        print("  All audio classes imported successfully")
    except Exception as e:
        print(f"✗ audio module import failed: {e}")
        return False

    try:
        print("\n✓ Testing generation module...")
        from generation import VLLMTTSGenerator, split_into_sentences, estimate_duration

        print("  All generation classes imported successfully")
    except Exception as e:
        print(f"✗ generation module import failed: {e}")
        return False

    try:
        print("\n✓ Testing utils module...")
        from utils import (
            detect_text_language,
            normalize_text,
            pre_sanitize_tts_text,
            split_text_into_sentences,
        )

        print("  All utility functions imported successfully")
    except Exception as e:
        print(f"✗ utils module import failed: {e}")
        return False

    print("\n" + "=" * 60)
    print("✅ All module imports successful!")
    print("=" * 60)
    return True


def test_text_processing():
    """Test text processing utilities"""
    print("\n" + "=" * 60)
    print("Testing Text Processing")
    print("=" * 60)

    from utils import (
        detect_text_language,
        normalize_text,
        pre_sanitize_tts_text,
        split_text_into_sentences,
    )

    test_texts = [
        "Hola, ¿cómo estás?",
        "Visit https://example.com for more info.",
        "El número es 123.45.",
        "This is a test. With multiple sentences!",
    ]

    for text in test_texts:
        normalized = normalize_text(text)
        print(f"\n  Original: {text}")
        print(f"  Normalized: {normalized}")

    spanish_text = "¿Dónde está la estación? Mañana llegará a las 10:35."
    english_text = "Visit https://example.com/docs before the meeting at 10:35 AM."
    prepared_es, lang_es = pre_sanitize_tts_text(spanish_text)
    prepared_en, lang_en = pre_sanitize_tts_text(english_text)
    print(f"\n  Detected language (ES): {detect_text_language(spanish_text)}")
    print(f"  Prepared ES: {prepared_es}")
    print(f"  Detected language (EN): {detect_text_language(english_text)}")
    print(f"  Prepared EN: {prepared_en}")
    assert lang_es == "es"
    assert lang_en == "en"

    sentences = split_text_into_sentences("Hola mundo. ¿Cómo estás? Estoy bien.")
    print(f"\n  Sentences: {sentences}")

    print("\n✅ Text processing tests passed!")
    return True


def test_text_chunking():
    """Test text chunking for long-form generation"""
    print("\n" + "=" * 60)
    print("Testing Text Chunking")
    print("=" * 60)

    from generation.chunking import split_into_sentences, estimate_duration

    short_text = "Hola mundo."
    long_text = "Este es un texto más largo que debería ser dividido en múltiples fragmentos para asegurar una generación de alta calidad. Cada fragmento debería tener una duración aproximada de 12 segundos."

    print(f"\n  Short text: {short_text}")
    short_chunks = split_into_sentences(short_text, max_duration_seconds=12.0)
    print(f"  Chunks: {len(short_chunks)}")
    for i, chunk in enumerate(short_chunks):
        print(f"    {i + 1}. {chunk}")

    print(f"\n  Long text: {long_text}")
    long_chunks = split_into_sentences(long_text, max_duration_seconds=12.0)
    print(f"  Chunks: {len(long_chunks)}")
    for i, chunk in enumerate(long_chunks):
        print(f"    {i + 1}. {chunk}")

    duration = estimate_duration(long_text)
    print(f"\n  Estimated duration: {duration:.2f}s")

    print("\n✅ Text chunking tests passed!")
    return True


def test_config():
    """Test configuration loading"""
    print("\n" + "=" * 60)
    print("Testing Configuration")
    print("=" * 60)

    from config_loader import config_loader

    model_cfg = config_loader.get_model_config()
    inference_cfg = config_loader.get_inference_config()

    print(f"\n  Model Config:")
    print(f"    Vocabulary size: {model_cfg.tokenizer.vocab_size}")
    print(f"    Codec model: {model_cfg.codec.model_name}")
    print(f"    Sample rate: {model_cfg.codec.sample_rate}")
    print(f"    Codebook size: {model_cfg.codec.codebook_size}")
    print(f"    Num codebooks: {model_cfg.codec.num_codebooks}")

    print(f"\n  Special Tokens:")
    print(f"    START_OF_TEXT: {model_cfg.special_tokens.start_of_text}")
    print(f"    END_OF_TEXT: {model_cfg.special_tokens.end_of_text}")
    print(f"    START_OF_SPEECH: {model_cfg.special_tokens.start_of_speech}")
    print(f"    END_OF_SPEECH: {model_cfg.special_tokens.end_of_speech}")

    print(f"\n  Inference Config:")
    print(f"    Temperature: {inference_cfg.generation.temperature}")
    print(f"    Top-p: {inference_cfg.generation.top_p}")
    print(f"    Max new tokens: {inference_cfg.generation.max_new_tokens}")

    print("\n✅ Configuration tests passed!")
    return True


def run_all_tests():
    """Run all tests"""
    print("\n" + "🧪" * 30)
    print("\nKaniTTS VLLM Implementation Test Suite")
    print("Running comprehensive tests...\n")

    tests = [
        ("Module Imports", test_imports),
        ("Configuration", test_config),
        ("Text Processing", test_text_processing),
        ("Text Chunking", test_text_chunking),
    ]

    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n✗ {test_name} failed with exception: {e}")
            import traceback

            traceback.print_exc()
            results.append((test_name, False))

    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for test_name, result in results:
        status = "✅ PASS" if result else "✗ FAIL"
        print(f"  {status}: {test_name}")

    print(f"\n  Total: {passed}/{total} tests passed")

    if passed == total:
        print("\n🎉 All tests passed! VLLM implementation is ready.")
        return True
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please check the errors above.")
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
