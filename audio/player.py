"""Audio player for LLM-generated speech tokens"""

import torch
from nemo.collections.tts.models import AudioCodecModel
from config_loader import config_loader


class LLMAudioPlayer:
    def __init__(self, tokenizer) -> None:
        model_cfg = config_loader.get_model_config()

        self.nemo_codec_model = AudioCodecModel.from_pretrained(
            model_cfg.codec.model_name
        ).eval()

        if torch.cuda.is_available():
            self.device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"

        self.nemo_codec_model.to(self.device)

        self.tokenizer = tokenizer

        self.tokenizer_length = model_cfg.tokenizer.vocab_size
        self.start_of_text = model_cfg.special_tokens.start_of_text
        self.end_of_text = model_cfg.special_tokens.end_of_text
        self.start_of_speech = model_cfg.special_tokens.start_of_speech
        self.end_of_speech = model_cfg.special_tokens.end_of_speech
        self.start_of_human = model_cfg.special_tokens.start_of_human
        self.end_of_human = model_cfg.special_tokens.end_of_human
        self.start_of_ai = model_cfg.special_tokens.start_of_ai
        self.end_of_ai = model_cfg.special_tokens.end_of_ai
        self.pad_token = model_cfg.special_tokens.pad_token
        self.audio_tokens_start = model_cfg.codec.audio_tokens_start
        self.codebook_size = model_cfg.codec.codebook_size
        self.num_codebooks = model_cfg.codec.num_codebooks

    def output_validation(self, out_ids):
        start_of_speech_flag = self.start_of_speech in out_ids
        end_of_speech_flag = self.end_of_speech in out_ids
        if not (start_of_speech_flag and end_of_speech_flag):
            raise ValueError("Special speech tokens not exist!")

    def get_nano_codes(self, out_ids):
        sos_indices = (out_ids == self.start_of_speech).nonzero(as_tuple=True)[0]
        eos_indices = (out_ids == self.end_of_speech).nonzero(as_tuple=True)[0]
        if len(sos_indices) == 0 or len(eos_indices) == 0:
            raise ValueError("Special speech tokens not exist!")
        start_a_idx = sos_indices[0].item()
        end_a_idx = eos_indices[-1].item()
        if start_a_idx >= end_a_idx:
            raise ValueError("Invalid audio codes sequence!")

        audio_codes = out_ids[start_a_idx + 1 : end_a_idx]
        num_codebooks = self.num_codebooks
        if len(audio_codes) % num_codebooks:
            raise ValueError(
                f"The length of the sequence must be a multiple of {num_codebooks}!"
            )
        audio_codes = audio_codes.reshape(-1, num_codebooks)
        audio_codes = audio_codes - torch.tensor(
            [self.codebook_size * i for i in range(num_codebooks)]
        )
        audio_codes = audio_codes - self.audio_tokens_start
        if (audio_codes < 0).sum().item() > 0:
            raise ValueError("Invalid audio tokens!")

        audio_codes = audio_codes.T.unsqueeze(0)
        len_ = torch.tensor([audio_codes.shape[-1]])
        return audio_codes, len_

    def get_text(self, out_ids):
        try:
            start_t_idx = (out_ids == self.start_of_text).tolist().index(True)
            end_t_idx = (out_ids == self.end_of_text).tolist().index(True)
            txt_tokens = out_ids[start_t_idx : end_t_idx + 1]
            text = self.tokenizer.decode(txt_tokens, skip_special_tokens=True)
            return text
        except ValueError:
            return None

    def get_waveform(self, out_ids):
        out_ids = out_ids.flatten()
        self.output_validation(out_ids)
        audio_codes, len_ = self.get_nano_codes(out_ids)
        audio_codes, len_ = audio_codes.to(self.device), len_.to(self.device)
        with torch.inference_mode():
            reconstructed_audio, _ = self.nemo_codec_model.decode(
                tokens=audio_codes, tokens_len=len_
            )
            output_audio = reconstructed_audio.cpu().detach().numpy().squeeze()

        text = self.get_text(out_ids)
        return output_audio, text

    def decode_audio_chunk(self, audio_codes):
        """Decode a chunk of audio codes (shape: [num_frames, num_codebooks])"""
        num_codebooks = self.num_codebooks
        if len(audio_codes) == 0:
            return None

        audio_codes = torch.tensor(audio_codes, device=self.device)
        audio_codes = audio_codes - torch.tensor(
            [self.codebook_size * i for i in range(num_codebooks)], device=self.device
        )
        audio_codes = audio_codes - self.audio_tokens_start

        if (audio_codes < 0).sum().item() > 0:
            return None

        audio_codes = audio_codes.T.unsqueeze(0)
        len_ = torch.tensor([audio_codes.shape[-1]], device=self.device)

        with torch.inference_mode():
            reconstructed_audio, _ = self.nemo_codec_model.decode(
                tokens=audio_codes, tokens_len=len_
            )
            output_audio = reconstructed_audio.cpu().detach().numpy().squeeze()

        return output_audio
