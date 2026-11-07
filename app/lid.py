from typing import Protocol

import numpy as np

SUPPORTED_LANGUAGES = ("en", "de")


class LanguageDetector(Protocol):
    def detect(self, audio: np.ndarray) -> tuple[str, float]: ...


class SileroLangDetector:
    def __init__(self, sample_rate: int = 16000, allowed: tuple[str, ...] = SUPPORTED_LANGUAGES, top_n: int = 10):
        import torch

        self.sample_rate = sample_rate
        self.allowed = tuple(allowed)
        model, lang_dict, lang_group_dict, utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_lang_detector_95",
            onnx=False,
        )
        self._torch = torch
        self._model = model
        self._lang_dict = lang_dict
        self._lang_group_dict = lang_group_dict
        self._get_language_and_group = utils[0]
        self._top_n = top_n

    def detect(self, audio: np.ndarray) -> tuple[str, float]:
        wav = self._torch.from_numpy(np.asarray(audio, dtype=np.float32))
        languages, _ = self._get_language_and_group(
            wav, self._model, self._lang_dict, self._lang_group_dict, top_n=self._top_n
        )
        for lang, prob in languages:
            if lang in self.allowed:
                return lang, float(prob)
        lang, prob = languages[0]
        return lang, float(prob)
