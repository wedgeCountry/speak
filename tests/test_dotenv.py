import os

import pytest

from app.config import Settings, load_dotenv


def test_load_dotenv_sets_missing_vars(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('STT_MODEL=large\n# a comment\nQUOTED="de"\n\nSILENCE_MS=123\n')
    for key in ("STT_MODEL", "QUOTED", "SILENCE_MS"):
        monkeypatch.delenv(key, raising=False)
    load_dotenv(env)
    assert os.environ["STT_MODEL"] == "large"
    assert os.environ["QUOTED"] == "de"
    assert os.environ["SILENCE_MS"] == "123"


def test_load_dotenv_does_not_override_existing_env(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("STT_MODEL=large\n")
    monkeypatch.setenv("STT_MODEL", "tiny")
    load_dotenv(env)
    assert os.environ["STT_MODEL"] == "tiny"


def test_load_dotenv_missing_file_is_noop(tmp_path):
    load_dotenv(tmp_path / "does-not-exist.env")


def test_settings_reads_values_from_dotenv(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("STT_MODEL=large\nSILENCE_MS=321\n")
    for key in ("STT_MODEL", "SILENCE_MS"):
        monkeypatch.delenv(key, raising=False)
    load_dotenv(env)
    settings = Settings.from_env()
    assert settings.stt_model == "large"
    assert settings.silence_ms == 321


def test_hf_token_from_dotenv_is_seen_by_huggingface_hub(tmp_path, monkeypatch):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    env = tmp_path / ".env"
    env.write_text("HF_TOKEN=hf_test_dummy\n")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    load_dotenv(env)
    assert huggingface_hub.get_token() == "hf_test_dummy"
