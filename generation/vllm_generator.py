"""VLLM-based text-to-speech generation logic with async streaming"""

import json
import os
import asyncio
import time
import torch
import numpy as np
from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
from transformers import AutoTokenizer
from config_loader import config_loader


def get_generation_config():
    """Get generation configuration from config files"""
    model_cfg = config_loader.get_model_config()
    inference_cfg = config_loader.get_inference_config()

    return {
        "MODEL_NAME": os.environ.get("KANI_CHECKPOINT", "checkpoints/checkpoint-16480"),
        "START_OF_HUMAN": model_cfg.special_tokens.start_of_human,
        "END_OF_TEXT": model_cfg.special_tokens.end_of_text,
        "END_OF_HUMAN": model_cfg.special_tokens.end_of_human,
        "END_OF_AI": model_cfg.special_tokens.end_of_ai,
        "START_OF_AI": model_cfg.special_tokens.start_of_ai,
        "END_OF_SPEECH": model_cfg.special_tokens.end_of_speech,
        "START_OF_SPEECH": model_cfg.special_tokens.start_of_speech,
        "START_OF_TEXT": model_cfg.special_tokens.start_of_text,
        "TEMPERATURE": inference_cfg.generation.temperature,
        "TOP_P": inference_cfg.generation.top_p,
        "REPETITION_PENALTY": inference_cfg.generation.repetition_penalty,
        "MAX_TOKENS": inference_cfg.generation.max_new_tokens,
        "SAMPLE_RATE": model_cfg.codec.sample_rate,
        "NUM_CODEBOOKS": model_cfg.codec.num_codebooks,
    }


class VLLMTTSGenerator:
    def __init__(
        self,
        model_name=None,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.9,
        max_model_len=2048,
    ):
        """Initialize VLLM-based TTS generator with async streaming support."""
        self.gen_cfg = get_generation_config()
        self.model_name = model_name or self.gen_cfg["MODEL_NAME"]
        self.gpu_memory_utilization = gpu_memory_utilization

        self.lora_adapter_path = None
        self.base_model_name = self.model_name
        self.requested_base_model = os.environ.get("KANI_BASE_MODEL")
        adapter_config_path = os.path.join(self.model_name, "adapter_config.json")
        if os.path.isfile(adapter_config_path):
            with open(adapter_config_path) as f:
                adapter_cfg = json.load(f)
            self.base_model_name = self.requested_base_model or adapter_cfg.get(
                "base_model_name_or_path", self.model_name
            )
            self.lora_adapter_path = os.path.abspath(self.model_name)
            print(f"  Detected LoRA adapter: {self.lora_adapter_path}")
            print(f"  Base model: {self.base_model_name}")
        else:
            print(f"Loading VLLM AsyncLLMEngine model: {self.model_name}")

        use_lora = self.lora_adapter_path is not None
        self.engine_args = AsyncEngineArgs(
            model=self.base_model_name,
            tensor_parallel_size=tensor_parallel_size,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=True,
            max_num_seqs=1,
            dtype="bfloat16",
            enable_prefix_caching=False,
            enable_lora=use_lora,
            max_loras=1 if use_lora else 0,
            max_lora_rank=32,
        )

        self.engine = None
        self._lora_request = None
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_name, trust_remote_code=True
        )

        self.sampling_params = SamplingParams(
            temperature=self.gen_cfg["TEMPERATURE"],
            top_p=self.gen_cfg["TOP_P"],
            max_tokens=self.gen_cfg["MAX_TOKENS"],
            repetition_penalty=self.gen_cfg["REPETITION_PENALTY"],
            stop_token_ids=[
                self.gen_cfg["END_OF_AI"],
                self.gen_cfg["END_OF_SPEECH"],
                self.gen_cfg["END_OF_TEXT"],
            ],
        )

    async def initialize_engine(self):
        """Initialize the async engine - call this during startup to avoid lazy loading."""
        if self.engine is None:
            print("Initializing VLLM AsyncLLMEngine...")
            self.engine = AsyncLLMEngine.from_engine_args(self.engine_args)
            if self.lora_adapter_path:
                from vllm.lora.request import LoRARequest

                self._lora_request = LoRARequest("kani-lora", 1, self.lora_adapter_path)
                print(f"  LoRA adapter registered: {self.lora_adapter_path}")
            print("VLLM AsyncLLMEngine initialized and ready!")

    def prepare_input(self, prompt):
        """Build custom input_ids with special tokens."""
        gen_cfg = self.gen_cfg

        input_ids = self.tokenizer(
            prompt, add_special_tokens=False, return_tensors="pt"
        ).input_ids

        start_token = torch.tensor([[gen_cfg["START_OF_TEXT"]]], dtype=torch.int64)
        end_token = torch.tensor([[gen_cfg["END_OF_TEXT"]]], dtype=torch.int64)
        start_speech_token = torch.tensor(
            [[gen_cfg["START_OF_SPEECH"]]], dtype=torch.int64
        )
        modified_input_ids = torch.cat(
            [start_token, input_ids, end_token, start_speech_token], dim=1
        )

        return modified_input_ids[0].tolist()

    async def _generate_async(self, prompt, audio_writer, max_tokens=None):
        """Async generator that streams tokens as they are generated."""
        if self.engine is None:
            self.engine = AsyncLLMEngine.from_engine_args(self.engine_args)
            if self.lora_adapter_path:
                from vllm.lora.request import LoRARequest

                self._lora_request = LoRARequest("kani-lora", 1, self.lora_adapter_path)

        input_ids = self.prepare_input(prompt)
        gen_cfg = self.gen_cfg
        point_1 = time.time()

        if max_tokens and max_tokens != gen_cfg["MAX_TOKENS"]:
            sampling_params = SamplingParams(
                temperature=gen_cfg["TEMPERATURE"],
                top_p=gen_cfg["TOP_P"],
                max_tokens=max_tokens,
                repetition_penalty=gen_cfg["REPETITION_PENALTY"],
                stop_token_ids=[
                    gen_cfg["END_OF_AI"],
                    gen_cfg["END_OF_SPEECH"],
                    gen_cfg["END_OF_TEXT"],
                ],
            )
        else:
            sampling_params = self.sampling_params

        request_id = f"tts-{id(prompt)}-{time.time()}"
        all_token_ids = []
        audio_token_count = 0
        inside_speech = False

        results_generator = self.engine.generate(
            {"prompt_token_ids": input_ids},
            sampling_params,
            request_id=request_id,
            lora_request=self._lora_request,
        )

        audio_writer.add_token(gen_cfg["START_OF_SPEECH"])
        inside_speech = True

        async for request_output in results_generator:
            new_token_ids = request_output.outputs[0].token_ids
            num_new_tokens = len(new_token_ids) - len(all_token_ids)
            if num_new_tokens > 0:
                new_tokens = new_token_ids[-num_new_tokens:]
                all_token_ids.extend(new_tokens)

                for token_id in new_tokens:
                    audio_writer.add_token(token_id)

                    if token_id == audio_writer.player.start_of_speech:
                        inside_speech = True
                    elif token_id == audio_writer.player.end_of_speech:
                        inside_speech = False
                    elif inside_speech:
                        audio_token_count += 1

            if audio_writer.stop_signal:
                print("[VLLM] processing stopped due to silence detection.")
                await self.engine.abort(request_id)
                break

        point_2 = time.time()
        generation_time = point_2 - point_1

        frames_per_second = 12.5
        tokens_per_frame = gen_cfg["NUM_CODEBOOKS"]
        num_frames = audio_token_count // tokens_per_frame
        audio_duration = num_frames / frames_per_second if num_frames > 0 else 0
        rtf = generation_time / audio_duration if audio_duration > 0 else 0

        prompt_tokens = len(input_ids)
        generated_tokens = len(all_token_ids)
        total_tokens = prompt_tokens + generated_tokens

        print(
            f"\n[VLLM] Generation complete. Prompt tokens: {prompt_tokens}, Generated tokens: {generated_tokens}, Total: {total_tokens}"
        )
        print(
            f"       Audio tokens: {audio_token_count}, Frames: {num_frames}, Audio duration: {audio_duration:.2f}s"
        )
        print(f"       Generation time: {generation_time:.2f}s, RTF: {rtf:.3f}")

        return {
            "all_token_ids": all_token_ids,
            "generation_time": generation_time,
            "audio_duration": audio_duration,
            "rtf": rtf,
            "point_1": point_1,
            "point_2": point_2,
        }

    def _flatten_token_ids(self, token_ids):
        """Normalize token containers from VLLM into a flat Python int list."""
        flat_ids = []
        stack = list(token_ids)[::-1]

        while stack:
            token = stack.pop()
            if token is None:
                continue

            if isinstance(token, (list, tuple)):
                stack.extend(list(token)[::-1])
                continue

            if torch.is_tensor(token):
                stack.extend(token.detach().cpu().reshape(-1).tolist()[::-1])
                continue

            if isinstance(token, np.ndarray):
                stack.extend(token.reshape(-1).tolist()[::-1])
                continue

            flat_ids.append(int(token))

        return flat_ids

    def _align_audio_tokens(self, player, audio_tokens):
        """Find the longest valid codebook-aligned prefix in recovered audio tokens."""
        if not audio_tokens:
            return []

        num_codebooks = player.num_codebooks
        lower_bounds = np.array(
            [
                player.audio_tokens_start + player.codebook_size * i
                for i in range(num_codebooks)
            ],
            dtype=np.int64,
        )
        upper_bounds = lower_bounds + player.codebook_size

        best_tokens = []
        best_offset = 0

        for offset in range(num_codebooks):
            candidate = audio_tokens[offset:]
            remainder = len(candidate) % num_codebooks
            if remainder:
                candidate = candidate[:-remainder]
            if len(candidate) < num_codebooks:
                continue

            matrix = np.asarray(candidate, dtype=np.int64).reshape(-1, num_codebooks)
            valid_rows = np.all(
                (matrix >= lower_bounds) & (matrix < upper_bounds), axis=1
            )

            valid_prefix_rows = 0
            for is_valid in valid_rows:
                if not is_valid:
                    break
                valid_prefix_rows += 1

            if valid_prefix_rows == 0:
                continue

            aligned_tokens = matrix[:valid_prefix_rows].reshape(-1).tolist()
            if len(aligned_tokens) > len(best_tokens):
                best_tokens = aligned_tokens
                best_offset = offset

        if best_tokens and best_offset:
            print(f"[Fallback] Dropping {best_offset} leading tokens to re-align")

        return best_tokens

    def decode_full_sequence_audio(self, player, all_token_ids):
        """Decode a full generated token sequence as a fallback."""
        if not all_token_ids:
            return None

        token_sequence = self._flatten_token_ids(all_token_ids)
        audio_tokens = [
            token for token in token_sequence if token >= player.audio_tokens_start
        ]
        print(
            f"[Fallback] Total tokens: {len(token_sequence)}, Audio tokens (before trunc): {len(audio_tokens)}"
        )
        if not audio_tokens:
            return None

        audio_tokens = self._align_audio_tokens(player, audio_tokens)
        print(f"[Fallback] Audio tokens (after trunc): {len(audio_tokens)}")
        if not audio_tokens:
            return None

        token_sequence = [player.start_of_speech, *audio_tokens, player.end_of_speech]
        print(f"[Fallback] Final sequence length: {len(token_sequence)}")
        waveform, _ = player.get_waveform(
            torch.tensor(token_sequence, dtype=torch.long)
        )
        return waveform

    def generate(self, prompt, audio_writer, max_tokens=None):
        """Generate speech tokens from text prompt with streaming."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self._generate_async(prompt, audio_writer, max_tokens))
        else:
            import threading

            result = None
            exception = None

            def run_in_new_loop():
                nonlocal result, exception
                try:
                    new_loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(new_loop)
                    result = new_loop.run_until_complete(
                        self._generate_async(prompt, audio_writer, max_tokens)
                    )
                    new_loop.close()
                except Exception as e:
                    exception = e

            thread = threading.Thread(target=run_in_new_loop)
            thread.start()
            thread.join()

            if exception:
                raise exception

            return result

    async def generate_long_form_async(
        self,
        text,
        voice,
        player,
        max_chunk_duration=20.0,
        silence_duration=0.3,
        max_tokens=None,
    ):
        """Generate speech for long text by splitting into chunks with voice consistency."""
        from generation.chunking import split_into_sentences, estimate_duration
        from audio.streaming import StreamingAudioWriter

        gen_cfg = self.gen_cfg

        estimated_duration = estimate_duration(text)
        print(
            f"\n[Long-form] Estimated duration: {estimated_duration:.1f}s for text length: {len(text)} chars"
        )

        chunks = split_into_sentences(text, max_duration_seconds=max_chunk_duration)
        print(f"[Long-form] Split into {len(chunks)} chunks")

        if len(chunks) == 1:
            print("[Long-form] Single chunk - using standard generation")

        audio_segments = []
        chunks_info = []
        total_generation_time = 0

        for i, chunk in enumerate(chunks):
            print(
                f"\n[Long-form] Generating chunk {i + 1}/{len(chunks)}: '{chunk[:50]}...'"
            )

            prompt = f"{voice}: {chunk}"
            audio_writer = StreamingAudioWriter(
                player,
                output_file=None,
                chunk_size=25,
                lookback_frames=15,
            )
            audio_writer.start()

            result = await self._generate_async(
                prompt, audio_writer, max_tokens=max_tokens
            )

            audio = audio_writer.finalize()
            if audio is None or len(audio) == 0:
                print(
                    f"[Long-form] Falling back to full-sequence decode for chunk {i + 1}"
                )
                audio = self.decode_full_sequence_audio(player, result["all_token_ids"])

            if audio is not None and len(audio) > 0:
                audio_segments.append(audio)
                chunks_info.append(
                    {
                        "chunk_index": i,
                        "text": chunk,
                        "duration": result["audio_duration"],
                        "generation_time": result["generation_time"],
                        "rtf": result["rtf"],
                    }
                )
                total_generation_time += result["generation_time"]
            else:
                print(f"[Long-form] Warning: No audio generated for chunk {i + 1}")

        if len(audio_segments) == 0:
            raise ValueError("No audio was generated")

        if len(audio_segments) == 1:
            final_audio = audio_segments[0]
        else:
            final_audio = self._concatenate_with_silence(
                audio_segments, silence_duration=silence_duration
            )

        total_duration = len(final_audio) / gen_cfg["SAMPLE_RATE"]

        print("\n[Long-form] Complete!")
        print(f"  Total chunks: {len(chunks)}")
        print(f"  Total duration: {total_duration:.2f}s")
        print(f"  Total generation time: {total_generation_time:.2f}s")
        print(f"  Overall RTF: {total_generation_time / total_duration:.3f}")

        return {
            "audio": final_audio,
            "chunks_info": chunks_info,
            "total_duration": total_duration,
            "total_generation_time": total_generation_time,
            "num_chunks": len(chunks),
        }

    def _concatenate_with_silence(self, audio_segments, silence_duration=0.3):
        """Concatenate audio segments with short silence between them."""
        if len(audio_segments) == 1:
            return audio_segments[0]

        gen_cfg = self.gen_cfg
        silence_samples = int(silence_duration * gen_cfg["SAMPLE_RATE"])
        silence = np.zeros(silence_samples, dtype=audio_segments[0].dtype)

        result_segments = []
        for segment in audio_segments:
            result_segments.append(segment)
            result_segments.append(silence.copy())

        return np.concatenate(result_segments)
