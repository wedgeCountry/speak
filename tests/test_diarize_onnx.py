"""OnnxSpeakerEmbedder tests with real (tiny) ONNX models, plus a slow-embedder
latency check.

The fixed-length model projects a 16 kHz waveform onto cosine/sine at 120/210 Hz,
so speaker A and B of the synthetic conversation in test_diarize_e2e are
orthogonal embeddings - the same discrimination the real model provides.
"""

import time

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper  # noqa: E402

from app.diarize import OnnxSpeakerEmbedder  # noqa: E402
from conftest import FRAME, SR, PatternVAD, make_client  # noqa: E402
from test_diarize_e2e import (  # noqa: E402
    FrequencyEmbedder, _collect_stream_events, conversation_audio, conversation_vad_pattern,
)

N = 16000


def _fixed_waveform_model(path) -> None:
    W = np.zeros((N, 8), dtype=np.float32)
    t = np.arange(N) / N
    for i, f in enumerate((120.0, 210.0)):
        W[:, 2 * i] = np.cos(2 * np.pi * f * t)
        W[:, 2 * i + 1] = np.sin(2 * np.pi * f * t)
    # magnitude per frequency: sqrt(cos^2 + sin^2), phase-insensitive like a real
    # magnitude-spectrum embedding
    M = np.zeros((8, 4), dtype=np.float32)
    for i in range(4):
        M[2 * i, i] = 1.0
        M[2 * i + 1, i] = 1.0
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["X", "W"], ["P"]),
         helper.make_node("Mul", ["P", "P"], ["S"]),
         helper.make_node("MatMul", ["S", "M"], ["E"]),
         helper.make_node("Sqrt", ["E"], ["Y"])],
        "fixed",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, N])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor("W", TensorProto.FLOAT, W.shape, W.flatten()),
         helper.make_tensor("M", TensorProto.FLOAT, M.shape, M.flatten())],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def _fbank_model(path) -> None:
    graph = helper.make_graph(
        [helper.make_node("ReduceMean", ["X"], ["Y"], axes=[1, 2])], "fbank",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 80, 100])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))


def test_onnx_fixed_length_model_e2e(tmp_path):
    model = tmp_path / "speaker_fixed.onnx"
    _fixed_waveform_model(model)
    client = make_client(
        vad_factory=lambda: PatternVAD(conversation_vad_pattern()),
        speaker_factory=lambda: OnnxSpeakerEmbedder(str(model)),
    )
    with client.websocket_connect("/v1/stt/stream?diarize=true") as ws:
        events = _collect_stream_events(ws, conversation_audio())
    finals = [e for e in events if e["type"] == "final"]
    assert len(finals) == 4
    assert [e["speaker"] for e in finals] == ["Speaker 1", "Speaker 2", "Speaker 1", "Speaker 2"]
    assert events[-1]["type"] == "done"


def test_onnx_fbank_model_rejected_at_load_and_stream_stays_plain(tmp_path):
    model = tmp_path / "speaker_fbank.onnx"
    _fbank_model(model)
    with pytest.raises(ValueError, match="raw-waveform"):
        OnnxSpeakerEmbedder(str(model))
    # through the app, the load failure must degrade to "no diarization", not an error
    client = make_client(
        vad_factory=lambda: PatternVAD(conversation_vad_pattern()),
        speaker_factory=lambda: OnnxSpeakerEmbedder(str(model)),
    )
    with client.websocket_connect("/v1/stt/stream?diarize=true") as ws:
        events = _collect_stream_events(ws, conversation_audio())
    finals = [e for e in events if e["type"] == "final"]
    assert len(finals) == 4
    assert all("speaker" not in e for e in events)
    assert events[-1]["type"] == "done"


class _SlowEmbedder:
    """0.4 s per segment, like a real CPU ONNX model: per-pause latency must
    delay finals but never drop them."""

    def __init__(self):
        self._inner = FrequencyEmbedder()

    def embed(self, audio):
        time.sleep(0.4)
        return self._inner.embed(audio)


def test_e2e_stream_slow_embedder_still_delivers_everything():
    client = make_client(
        vad_factory=lambda: PatternVAD(conversation_vad_pattern()),
        speaker_factory=lambda: _SlowEmbedder(),
    )
    with client.websocket_connect("/v1/stt/stream?diarize=true") as ws:
        events = _collect_stream_events(ws, conversation_audio())
    finals = [e for e in events if e["type"] == "final"]
    assert len(finals) == 4
    assert [e["speaker"] for e in finals] == ["Speaker 1", "Speaker 2", "Speaker 1", "Speaker 2"]
    assert events[-1]["type"] == "done"


def _channel_waveform_model(path) -> None:
    """Same projection as the fixed model, but with a channel dim: [1, 1, N]."""
    W = np.zeros((N, 8), dtype=np.float32)
    t = np.arange(N) / N
    for i, f in enumerate((120.0, 210.0)):
        W[:, 2 * i] = np.cos(2 * np.pi * f * t)
        W[:, 2 * i + 1] = np.sin(2 * np.pi * f * t)
    M = np.zeros((8, 4), dtype=np.float32)
    for i in range(4):
        M[2 * i, i] = 1.0
        M[2 * i + 1, i] = 1.0
    graph = helper.make_graph(
        [helper.make_node("Reshape", ["X", "shape"], ["X2"]),
         helper.make_node("MatMul", ["X2", "W"], ["P"]),
         helper.make_node("Mul", ["P", "P"], ["S"]),
         helper.make_node("MatMul", ["S", "M"], ["E"]),
         helper.make_node("Sqrt", ["E"], ["Y"])],
        "channel",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 1, N])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor("shape", TensorProto.INT64, [2], [1, N]),
         helper.make_tensor("W", TensorProto.FLOAT, W.shape, W.flatten()),
         helper.make_tensor("M", TensorProto.FLOAT, M.shape, M.flatten())],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def test_onnx_channel_dim_model_e2e(tmp_path):
    """Waveform models with a channel dim [1, 1, N] must be accepted."""
    model = tmp_path / "speaker_channel.onnx"
    _channel_waveform_model(model)
    client = make_client(
        vad_factory=lambda: PatternVAD(conversation_vad_pattern()),
        speaker_factory=lambda: OnnxSpeakerEmbedder(str(model)),
    )
    with client.websocket_connect("/v1/stt/stream?diarize=true") as ws:
        events = _collect_stream_events(ws, conversation_audio())
    finals = [e for e in events if e["type"] == "final"]
    assert len(finals) == 4
    assert [e["speaker"] for e in finals] == ["Speaker 1", "Speaker 2", "Speaker 1", "Speaker 2"]


def test_onnx_broken_model_fails_at_load_not_at_runtime(tmp_path):
    """A model whose graph cannot run must raise at load time, so the app
    degrades to 'no diarization' instead of failing on the first segment."""
    W = np.zeros((N + 1, 8), dtype=np.float32)  # mismatched: model cannot run
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["X", "W"], ["Y"])], "broken",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, N])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8])],
        [helper.make_tensor("W", TensorProto.FLOAT, W.shape, W.flatten())],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(tmp_path / "broken.onnx"))
    with pytest.raises(Exception):
        OnnxSpeakerEmbedder(str(tmp_path / "broken.onnx"))


def test_resolve_model_path_hf_spec(monkeypatch, tmp_path):
    from app.diarize import resolve_model_path

    calls = []

    def fake_download(repo_id, filename):
        calls.append((repo_id, filename))
        return str(tmp_path / "model.onnx")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    out = resolve_model_path("hf://some-org/some-model/model.onnx")
    assert out == str(tmp_path / "model.onnx")
    assert calls == [("some-org/some-model", "model.onnx")]
    # local paths pass through untouched
    assert resolve_model_path("/tmp/x.onnx") == "/tmp/x.onnx"
    with pytest.raises(ValueError, match="hf://"):
        resolve_model_path("hf://broken")


def test_config_default_speaker_model_and_disable(monkeypatch):
    from app.config import DEFAULT_SPEAKER_EMBEDDING_MODEL, Settings

    monkeypatch.delenv("SPEAKER_EMBEDDING_MODEL", raising=False)
    assert Settings().speaker_embedding_model == DEFAULT_SPEAKER_EMBEDDING_MODEL
    assert Settings.from_env().speaker_embedding_model == DEFAULT_SPEAKER_EMBEDDING_MODEL
    monkeypatch.setenv("SPEAKER_EMBEDDING_MODEL", "")
    assert Settings.from_env().speaker_embedding_model is None  # explicitly disabled
    monkeypatch.setenv("SPEAKER_EMBEDDING_MODEL", "/local/model.onnx")
    assert Settings.from_env().speaker_embedding_model == "/local/model.onnx"
