# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual HTTP handler/client without loading model weights."""

import importlib
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.fixture
def harness(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "examples/horizonkv/tests"))
    return importlib.import_module("http_latency"), importlib.import_module("http_throughput")


@pytest.mark.parametrize("generation_fails", [False, True])
def test_actual_service_video_available_after_complete_generation(
    harness, monkeypatch, tmp_path, generation_fails
):
    latency, service = harness
    from flagscale.inference.core import inference_engine

    generation_started, allow_completion = threading.Event(), threading.Event()
    pixels = np.full((24, 480, 832, 3), 0.5, dtype=np.float32)

    class Engine:
        def __init__(self, cfg):
            self.model_or_pipeline = SimpleNamespace(close=lambda: None)

        def generate(self, **kwargs):
            assert kwargs["profile"] is False
            assert kwargs["generator"].seed == 42
            assert "first_frame_callback" not in kwargs
            generation_started.set()
            assert allow_completion.wait(10)
            if generation_fails:
                raise RuntimeError("generation failed")
            return SimpleNamespace(
                frames=[pixels],
                metadata={
                    "actual_kv_capacity_frames": 9,
                    "historical_recomputation": True,
                },
            )

    monkeypatch.setattr(inference_engine, "InferenceEngine", Engine)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(service.signal, "signal", lambda *_: None)
    servers, ready, failures = [], threading.Event(), []
    original = service.ThreadingHTTPServer

    def create(*args):
        server = original(*args)
        servers.append(server)
        ready.set()
        return server

    monkeypatch.setattr(service, "ThreadingHTTPServer", create)
    args = SimpleNamespace(
        gpu="0",
        case="ar_diffusion_baseline",
        output=tmp_path / "server",
        duration=1,
        host="127.0.0.1",
        port=0,
        correctness_log=False,
    )
    worker = threading.Thread(target=service.serve, args=(args,), daemon=True)
    worker.start()
    assert ready.wait(20)
    url = f"http://127.0.0.1:{servers[0].server_port}"
    result = []

    def run_client():
        try:
            result.append(latency.request(url, tmp_path / "client", 15))
        except Exception as exc:
            failures.append(exc)

    client = threading.Thread(target=run_client)
    try:
        client.start()
        assert generation_started.wait(15)
        # No response or available-video event is emitted while generation is pending.
        assert not (tmp_path / "client/request.json").exists()
        assert client.is_alive()
        allow_completion.set()
        client.join(20)
        assert not client.is_alive()
        record = json.loads((tmp_path / "client/request.json").read_text())
        if generation_fails:
            assert failures and not record["success"]
            assert "500" in record["error"]
            assert "first_frame_ms" not in record
        else:
            assert not failures
            assert record["success"]
            assert (
                0 < record["first_frame_ms"] == record["video_available_ms"] == record["latency_ms"]
            )
            assert (
                record["t_start_unix"] < record["first_frame_arrival_unix"] == record["t_end_unix"]
            )
            metadata = latency.validate_video_metadata(tmp_path / "client", 24)
            assert metadata["valid"]
            assert not list((tmp_path / "client").glob("*.png"))
    finally:
        allow_completion.set()
        servers[0].shutdown()
        worker.join(10)
        client.join(10)


def test_acceptance_uses_arithmetic_means_and_first_frame(harness):
    latency, _ = harness
    base = {"mean_ms": 100, "mean_first_frame_ms": 10}
    result = latency.compare(base, {"mean_ms": 80, "mean_first_frame_ms": 11})
    assert result["latency_reduction_percent"] == pytest.approx(20)
    assert not result["thresholds_met"]
    assert latency.compare(base, {"mean_ms": 90, "mean_first_frame_ms": 10})["thresholds_met"]
    args = SimpleNamespace(requests=3, baseline_warmup=1, horizonkv_warmup=3, duration=10)
    rounds = [{"latency_reduction_percent": r, "thresholds_met": True} for r in (10, 12, 16)]
    report = latency.aggregate(rounds, args)
    assert report["mean_latency_reduction_percent"] == pytest.approx(38 / 3)
    assert report["range_percentage_points"] == 6
    assert report["sampling_requirements_met"]
    assert not report["range_threshold_met"]
    assert report["additional_rounds_required"] == 2
    assert not report["formal_acceptance"]


def test_truncated_mp4_is_rejected(harness, monkeypatch, tmp_path):
    import io
    from email.message import Message

    latency, _ = harness
    response = io.BytesIO(b"short")
    response.status = 200
    response.headers = Message()
    response.headers["Content-Type"] = "video/mp4"
    response.headers["Content-Length"] = "30"
    response.headers["X-Configuration-Verified"] = "1"
    monkeypatch.setattr(
        latency.urllib.request,
        "build_opener",
        lambda *_: SimpleNamespace(open=lambda *_a, **_kw: response),
    )
    with pytest.raises(EOFError, match="Truncated MP4"):
        latency.request("http://localhost", tmp_path, 10)
    record = json.loads((tmp_path / "request.json").read_text())
    assert not record["success"]
    assert "first_frame_ms" not in record


def test_metadata_validation_never_decodes_frames(harness, monkeypatch, tmp_path):
    import av

    latency, _ = harness

    class Container:
        streams = SimpleNamespace(
            video=[
                SimpleNamespace(
                    frames=240,
                    width=832,
                    height=480,
                    average_rate=24,
                )
            ]
        )

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def decode(self, *_a, **_kw):
            pytest.fail("Latency metadata validation must not decode video frames")

    monkeypatch.setattr(av, "open", lambda _: Container())
    assert latency.validate_video_metadata(tmp_path, 240)["valid"]
    with pytest.raises(ValueError, match="metadata"):
        latency.validate_video_metadata(tmp_path, 120)


@pytest.mark.parametrize("already_cropped,expected", [(3, [0, 1, 2]), (0, [3, 4, 5])])
def test_cli_duration_does_not_crop_streaming_output_twice(monkeypatch, already_cropped, expected):
    from omegaconf import OmegaConf

    from flagscale.inference.core import inference_diffusion

    saved = []

    class Engine:
        def __init__(self, _):
            pass

        def generate(self, **_):
            return SimpleNamespace(
                frames=[np.arange(10)], metadata={"initial_pixel_crop": already_cropped}
            )

        def save(self, output, **_):
            saved.extend(output.frames[0].tolist())

    monkeypatch.setattr(inference_diffusion, "InferenceEngine", Engine)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cfg = OmegaConf.create(
        {
            "engine": {"pipeline": {"class": "HorizonKVPipeline"}, "output_fps": 24},
            "generate": {"duration_seconds": 0.125, "save": True},
        }
    )
    inference_diffusion.inference(cfg)
    assert saved == expected
