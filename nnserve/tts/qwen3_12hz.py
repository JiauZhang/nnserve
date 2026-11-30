import threading
from pathlib import Path

import numpy as np
import torch
from nnm.models.qwen3_tts_codec import Qwen3TTSCodec
from nnm.models.qwen3_tts_talker import Qwen3TTSTalker

from nnserve.handlers import SpeechAudio


class Qwen3Tts12HzHandler:
    """Qwen3-TTS-12Hz: DualAR talker emitting 16-stream codec tokens.

    The talker and the codec decoder load from one weight repo via the
    per-module manifest configs (qwen3_tts_talker / qwen3_tts_codec)."""

    def __init__(self, entry):
        torch.set_default_dtype(torch.bfloat16)
        try:
            self.talker = Qwen3TTSTalker.from_pretrained(entry.path).eval()
        finally:
            torch.set_default_dtype(torch.float32)
        self.codec = Qwen3TTSCodec.from_pretrained(entry.path).eval().float()
        self.tokenizer = self._load_tokenizer(Path(entry.path))
        self.languages = frozenset(self.talker.config.codec_language_id)
        self.sample_rate = int(getattr(self.codec.config, "output_sample_rate", 24000))
        self.lock = threading.Lock()

    def _load_tokenizer(self, path):
        fast = path / "tts_tokenizer.json"
        if fast.exists():
            return Tokenizer.from_file(str(fast))
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(str(path))

    def synthesize(self, request, entry):
        language = (request.language or "auto").lower()
        if language != "auto" and language not in self.languages:
            raise ValueError(f"language {language!r} is not supported")

        text = f"<|im_start|>assistant\n{request.input}<|im_end|>\n<|im_start|>assistant\n"
        encoded = self.tokenizer.encode(text)
        ids = encoded.ids if hasattr(encoded, "ids") else encoded
        device = next(self.talker.parameters()).device
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)

        with self.lock, torch.no_grad():
            codes = self.talker.generate_codes(
                input_ids,
                language=language,
                do_sample=True,
                top_k=50,
                top_p=1.0,
                temperature=0.9,
                subtalker_do_sample=False,
            )
            if codes.shape[0] == 0:
                raise ValueError("the model produced no audio")
            waveform = self.codec.decode(codes.T.contiguous().unsqueeze(0).to(next(self.codec.parameters()).device))

        samples = np.asarray(waveform[0, 0].float().cpu(), np.float32)
        return SpeechAudio(samples=samples, sample_rate=self.sample_rate)
