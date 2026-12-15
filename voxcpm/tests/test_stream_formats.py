from __future__ import annotations

import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

import voxcpm.app as runtime


STREAM_CASES = [
    ("mp3", "mp3", "audio/mpeg", 24_000),
    ("opus", "ogg", "audio/ogg", 48_000),
    ("aac", "aac", "audio/aac", 24_000),
    ("flac", "flac", "audio/flac", 24_000),
    ("ogg", "ogg", "audio/ogg", 24_000),
    ("pcm", "s16le", "audio/pcm;rate=24000", 24_000),
]


def decode(data: bytes, demuxer: str, sample_rate: int, *, complete: bool = False) -> tuple[int, int]:
    result = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", demuxer, *(["-ar", str(sample_rate), "-ac", "1"] if demuxer == "s16le" else []),
            "-i", "pipe:0", "-f", "s16le", "-ac", "1", "pipe:1",
        ],
        input=data, capture_output=True, timeout=5, check=complete,
    )
    samples = np.frombuffer(result.stdout, dtype="<i2")
    return samples.size, int(np.count_nonzero(samples))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg is required for streaming")
@pytest.mark.parametrize(("format_name", "demuxer", "media_type", "output_rate"), STREAM_CASES)
def test_stream_emits_decodable_audio_before_synthesis_ends(format_name, demuxer, media_type, output_rate):
    input_rate = 48_000 if format_name == "pcm" else 24_000
    tone = (0.2 * np.sin(2 * np.pi * 440 * np.arange(input_rate) / input_rate)).astype(np.float32)
    finish = threading.Event()

    def source():
        for chunk in np.array_split(tone, 10):
            yield chunk
        finish.wait(timeout=20)
        yield tone

    stream = runtime.encode_audio_stream(source(), format_name, input_rate)

    def read_until_playable():
        prefix = bytearray()
        # Let headers and enough audio packets build up before trying a decoder.
        for chunk in stream:
            prefix.extend(chunk)
            if len(prefix) >= 4096 and decode(prefix, demuxer, output_rate)[1] > output_rate // 20:
                return bytes(prefix)
        return bytes(prefix)

    try:
        with ThreadPoolExecutor(max_workers=1) as worker:
            future = worker.submit(read_until_playable)
            try:
                prefix = future.result(timeout=10)
                assert decode(prefix, demuxer, output_rate)[1] > output_rate // 20
            finally:
                finish.set()
        encoded = prefix + b"".join(stream)
        samples, non_silent = decode(encoded, demuxer, output_rate, complete=True)
    finally:
        stream.close()
    assert samples == pytest.approx(2 * output_rate, abs=int(output_rate * 0.15))
    assert non_silent > output_rate
    if format_name in {"opus", "ogg"}:
        assert (b"OpusHead" if format_name == "opus" else b"\x01vorbis") in prefix


@pytest.mark.parametrize(("format_name", "demuxer", "media_type", "output_rate"), STREAM_CASES)
def test_stream_api_advertises_formats_and_output_metadata(format_name, demuxer, media_type, output_rate):
    session = Mock(default_sample_rate=24_000)
    with (
        patch.object(runtime, "synthesize_payload_chunks", return_value=(format_name, 24_000, iter(()), 42)),
        patch.object(runtime, "create_ssml_execution_session", return_value=session),
        patch.object(runtime, "encode_audio_stream", side_effect=lambda *args, **kwargs: iter([b"encoded"])),
        TestClient(runtime.app) as client,
    ):
        formats = client.get("/tts/stream-formats").json()
        for input_type, source in (("text", "Hello."), ("ssml", "<speak>Hello.</speak>")):
            response = client.post("/tts/stream", json={"text": source, "input_type": input_type, "stream_format": format_name})
            assert response.status_code == 200
            assert response.content == b"encoded"
            assert response.headers["content-type"] == media_type
            assert response.headers["x-voxcpm-format"] == format_name
            assert response.headers["x-voxcpm-sample-rate"] == str(output_rate)
    assert formats["default"] == "mp3"
    assert set(formats["formats"]) == {case[0] for case in STREAM_CASES}
    assert formats["formats"][format_name]["media_type"] == media_type
    assert formats["formats"][format_name]["ui"] is (format_name == "mp3")
    assert runtime.normalize_stream_format(f".{format_name}") == format_name
    session.commit_profiles.assert_called_once()
    session.close.assert_called_once()


def test_stream_rejects_wav_before_loading_model():
    with patch.object(runtime, "get_model") as model, TestClient(runtime.app) as client:
        response = client.post("/tts/stream", json={"text": "Hello.", "stream_format": "wav"})
    assert response.status_code == 400
    assert "Supported formats" in response.json()["detail"]
    model.assert_not_called()
