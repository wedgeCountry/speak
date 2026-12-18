import numpy as np

from app.vad import Endpointing
from conftest import FRAME, SR, FakeVAD


def make_ep(pattern, **kwargs):
    params = dict(sample_rate=SR, min_speech_ms=250, silence_ms=800, speech_pad_ms=300)
    params.update(kwargs)
    return Endpointing(FakeVAD(pattern), **params)


def frames(pattern):
    return np.zeros(len(pattern) * FRAME, dtype=np.float32)


def test_short_pause_does_not_finalize():
    pattern = [True] * 10 + [False] * 12 + [True] * 10
    ep = make_ep(pattern)
    out = ep.push(frames(pattern))
    assert out == []
    assert ep.current_segment_samples > 0


def test_long_silence_finalizes_without_cutting_sentence():
    pattern = [True] * 10 + [False] * 12 + [True] * 10 + [False] * 30
    ep = make_ep(pattern)
    out = ep.push(frames(pattern))
    assert len(out) == 1
    seg = out[0]
    speech = sum(pattern[:22]) * FRAME
    assert seg.size >= speech


def test_very_short_blip_is_ignored():
    pattern = [True] * 2 + [False] * 40
    ep = make_ep(pattern)
    out = ep.push(frames(pattern))
    assert out == []


def test_flush_returns_ongoing_segment():
    pattern = [True] * 20
    ep = make_ep(pattern)
    assert ep.push(frames(pattern)) == []
    out = ep.flush()
    assert len(out) == 1
    assert out[0].size >= 20 * FRAME


def test_speech_padding_is_prepended():
    pattern = [False] * 5 + [True] * 10 + [False] * 30
    ep = make_ep(pattern, speech_pad_ms=160)
    out = ep.push(frames(pattern))
    assert len(out) == 1
    assert out[0].size >= 10 * FRAME + 5 * FRAME


def test_two_segments_in_one_push():
    pattern = [True] * 10 + [False] * 30 + [True] * 10 + [False] * 30
    ep = make_ep(pattern)
    out = ep.push(frames(pattern))
    assert len(out) == 2


def test_max_segment_splits_continuous_speech():
    # 3 s of uninterrupted speech (no pause at all), cap at 1 s -> 3 segments
    pattern = [True] * 94  # ~3 s
    ep = make_ep(pattern, max_segment_ms=1000)
    out = ep.push(frames(pattern)) + ep.flush()
    assert len(out) == 3
    assert all(0.9 * SR <= s.size <= 1.2 * SR for s in out)


def test_max_segment_zero_keeps_single_segment():
    pattern = [True] * 94
    ep = make_ep(pattern, max_segment_ms=0)
    out = ep.push(frames(pattern)) + ep.flush()
    assert len(out) == 1
