"""Streaming audio writer with sliding window decoder"""

import threading
import queue
import numpy as np
from scipy.io.wavfile import write
from config_loader import config_loader


def get_streaming_config():
    """Get streaming configuration from model config"""
    model_cfg = config_loader.get_model_config()
    return {
        "SAMPLE_RATE": model_cfg.codec.sample_rate,
        "CHUNK_SIZE": 25,
        "LOOKBACK_FRAMES": 15,
    }


class StreamingAudioWriter:
    def __init__(
        self,
        player,
        output_file,
        sample_rate=None,
        chunk_size=None,
        lookback_frames=None,
    ):
        """
        Sliding window decoder with lookback context.

        Args:
            player: LLMAudioPlayer instance
            output_file: Output WAV file path
            sample_rate: Audio sample rate (22050 Hz for nanocodec)
            chunk_size: Number of NEW frames to output per iteration
            lookback_frames: Number of frames to include from previous context for continuity
        """
        config = get_streaming_config()
        self.player = player
        self.output_file = output_file
        self.sample_rate = sample_rate or config["SAMPLE_RATE"]
        self.chunk_size = chunk_size or config["CHUNK_SIZE"]
        self.lookback_frames = lookback_frames or config["LOOKBACK_FRAMES"]
        self.token_queue = queue.Queue()
        self.audio_chunks = []
        self.running = True
        self.inside_speech = False
        self.audio_token_buffer = []
        self.all_tokens = []
        self.frames_decoded = 0

        self.silence_counter = 0.0
        self.stop_signal = False

    def decoder_worker(self):
        """Background thread that decodes audio chunks as they arrive"""
        speech_ended = False

        while self.running or not self.token_queue.empty():
            try:
                token_id = self.token_queue.get(timeout=0.1)

                if token_id == self.player.start_of_speech:
                    self.inside_speech = True
                    speech_ended = False
                    self.audio_token_buffer = []
                    continue

                if token_id == self.player.end_of_speech:
                    total_frames = len(self.all_tokens) // self.player.num_codebooks
                    remaining_frames = total_frames - self.frames_decoded

                    if remaining_frames >= 1:
                        start_frame = max(0, self.frames_decoded - self.lookback_frames)
                        start_token = start_frame * self.player.num_codebooks

                        tokens_to_decode = self.all_tokens[start_token:]
                        num_frames = len(tokens_to_decode) // self.player.num_codebooks

                        if num_frames > 0:
                            codes = np.array(
                                tokens_to_decode[
                                    : num_frames * self.player.num_codebooks
                                ]
                            ).reshape(-1, self.player.num_codebooks)
                            audio_chunk = self.player.decode_audio_chunk(codes)

                            if audio_chunk is not None:
                                samples_per_frame = len(audio_chunk) // num_frames

                                lookback_skip = min(
                                    self.frames_decoded, self.lookback_frames
                                )
                                skip_samples = lookback_skip * samples_per_frame
                                new_audio = audio_chunk[skip_samples:]

                                self.audio_chunks.append(new_audio)

                    self.inside_speech = False
                    speech_ended = True
                    self.audio_token_buffer = []
                    continue

                if self.inside_speech and not speech_ended:
                    self.audio_token_buffer.append(token_id)
                    self.all_tokens.append(token_id)

                    total_frames = len(self.all_tokens) // self.player.num_codebooks
                    new_frames = total_frames - self.frames_decoded

                    if new_frames >= self.chunk_size:
                        start_frame = max(0, self.frames_decoded - self.lookback_frames)
                        start_token = start_frame * self.player.num_codebooks

                        tokens_to_decode = self.all_tokens[start_token:]
                        num_frames = len(tokens_to_decode) // self.player.num_codebooks

                        codes = np.array(
                            tokens_to_decode[: num_frames * self.player.num_codebooks]
                        ).reshape(-1, self.player.num_codebooks)
                        audio_chunk = self.player.decode_audio_chunk(codes)

                        if audio_chunk is not None:
                            samples_per_frame = len(audio_chunk) // num_frames

                            lookback_skip = min(
                                self.frames_decoded, self.lookback_frames
                            )
                            skip_samples = lookback_skip * samples_per_frame

                            new_samples = self.chunk_size * samples_per_frame
                            new_audio = audio_chunk[
                                skip_samples : skip_samples + new_samples
                            ]

                            self.audio_chunks.append(new_audio)
                            self.frames_decoded += self.chunk_size

                            if len(new_audio) > 0:
                                rms = np.sqrt(np.mean(new_audio**2))

                                if rms < 0.01:
                                    self.silence_counter += (
                                        len(new_audio) / self.sample_rate
                                    )
                                else:
                                    self.silence_counter = 0

                                if self.silence_counter > 1.5:
                                    print(
                                        f"xx Silence limit reached ({self.silence_counter:.2f}s). Signaling stop."
                                    )
                                    self.stop_signal = True

                        self.audio_token_buffer = []

            except queue.Empty:
                continue

    def add_token(self, token_id):
        """Add a token to the processing queue"""
        self.token_queue.put(token_id)

    def finalize(self):
        """Stop the decoder thread and write final audio file"""
        self.running = False
        self.decoder_thread.join()

        if self.audio_chunks:
            full_audio = np.concatenate(self.audio_chunks)

            actual_duration = len(full_audio) / self.sample_rate

            if self.output_file:
                write(self.output_file, self.sample_rate, full_audio)

            return full_audio
        return None

    def start(self):
        """Start the decoder thread"""
        self.decoder_thread = threading.Thread(target=self.decoder_worker)
        self.decoder_thread.start()
