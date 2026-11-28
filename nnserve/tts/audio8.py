import threading
from pathlib import Path

import numpy as np
import torch
from nnm.models.audio8_codec import Audio8Codec
from nnm.models.audio8_tts import Audio8TTS
from tokenizers import Tokenizer

from nnserve.handlers import SpeechAudio

PROMPT_PREFIX = (
    "<|im_start|>system\n"
    "convert the provided text to speech"
    "<|im_end|>\n"
    "<|im_start|>user\n"
    "{text}"
    "<|im_end|>\n"
    "<|im_start|>assistant\n<|voice|>"
)


class Audio8TtsHandler:
    """Text to speech with the audio8 dual-AR model: Falcon-H1 slow branch emits one
    semantic token per frame, a fast branch fills the rest of the codebooks, and a
    separate codec turns the codes into 44.1 kHz audio."""

    def __init__(self, entry):
        self.tts = Audio8TTS.from_pretrained(entry.path).eval()
        self.codec = Audio8Codec.from_pretrained(entry.path).eval()
        self.tokenizer = Tokenizer.from_file(str(Path(entry.path) / "tokenizer.json"))
        self.sample_rate = int(self.tts.config.codec_sample_rate)
        self.max_new_tokens = int(self.tts.config.max_seq_len)
        self.lock = threading.Lock()

    def _encode(self, text):
        return torch.tensor([self.tokenizer.encode(text).ids], dtype=torch.long)

    def synthesize(self, request, entry):
        text = " ".join(str(request.input).split())
        if not text:
            raise ValueError("input text must not be empty")
        prefix = self._encode(PROMPT_PREFIX.format(text=text))
        empty = torch.zeros((1, 0), dtype=torch.long)
        with self.lock, torch.no_grad():
            codes, lengths = self.tts.generate(
                prefix,
                torch.ones((1, prefix.shape[1]), dtype=torch.long),
                empty,
                empty,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
            )
            if int(lengths[0]) == 0:
                raise ValueError("the model produced no audio")
            waveform = self.codec.decode(codes)

        samples = np.asarray(waveform[0, 0].float().cpu(), np.float32)
        return SpeechAudio(samples=samples, sample_rate=self.sample_rate)
