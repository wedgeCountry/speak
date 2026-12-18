"""Manual end-to-end CUDA smoke test. Downloads models on first run."""


def main() -> None:
    import numpy as np
    from app.lid import SileroLangDetector
    from app.stt import FasterWhisperSTT

    audio = np.zeros(16000, dtype=np.float32)
    lid = SileroLangDetector()
    if "CUDAExecutionProvider" not in lid._session.get_providers():
        raise RuntimeError("Language detector did not initialize the CUDA provider")
    print("Language detector:", lid.detect(audio))
    del lid
    whisper = FasterWhisperSTT(model_size="tiny", device="cuda", compute_type="int8_float16")
    # Disable silence filtering so even this synthetic input reaches the encoder.
    whisper.transcribe(audio, language="en", vad=False)
    print("Whisper CUDA transcription completed")


if __name__ == "__main__":
    main()
