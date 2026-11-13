# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify paired sampling, MP4 validation and failure reporting without a GPU."""

import csv
import importlib
import io
import json
from email.message import Message
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def sampling(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "examples/horizonkv/tests"))
    return importlib.import_module("quality_sampling")


@pytest.fixture(scope="module")
def mp4_bytes():
    av = pytest.importorskip("av")
    import numpy as np

    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width, stream.height, stream.pix_fmt = 832, 480, "yuv420p"
        stream.options = {"preset": "ultrafast", "threads": "1"}
        pixels = np.zeros((480, 832, 3), dtype=np.uint8)
        for _ in range(240):
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return buffer.getvalue()


def video_response(payload, declared_bytes=None, frames=240):
    response = io.BytesIO(payload)
    response.status = 200
    response.headers = Message()
    response.headers["Content-Type"] = "video/mp4"
    response.headers["Content-Length"] = str(
        len(payload) if declared_bytes is None else declared_bytes
    )
    response.headers["X-Frames"] = str(frames)
    response.headers["X-Configuration-Verified"] = "1"
    return response


def test_paired_downloads_and_review_gallery(sampling, monkeypatch, tmp_path, mp4_bytes):
    calls = []

    def open_request(req, timeout):
        if isinstance(req, str):
            case = req.split("//")[1].split("/")[0]
            return io.BytesIO(json.dumps(dict(case=case, ready=True)).encode())
        calls.append((req.full_url, json.loads(req.data)))
        return video_response(mp4_bytes)

    monkeypatch.setattr(sampling, "opener", lambda: SimpleNamespace(open=open_request))
    args = SimpleNamespace(output=tmp_path / "quality", timeout=10)
    manifest = sampling.prepare(args)
    assert not manifest["complete"]
    for case in sampling.CASES:
        sampling.sample_case(args, manifest, case, f"http://{case}")
    result = json.loads((args.output / "manifest.json").read_text())
    assert result["complete"]
    assert len(calls) == 30
    # Both services must receive the exact same ordered prompt/seed pairs.
    assert [body for _, body in calls[:15]] == [body for _, body in calls[15:]]
    assert len({body["prompt"] for _, body in calls}) == 5
    assert {body["seed"] for _, body in calls} == {42, 123, 2026}
    assert len(list(args.output.rglob("*.mp4"))) == 30
    assert not list(args.output.rglob("*.part"))
    assert not list(args.output.rglob("*.png"))
    gallery = (args.output / "index.html").read_text()
    assert gallery.count("<section>") == 15
    assert gallery.count("<video ") == 30
    for sample in result["samples"]:
        assert sample["video"] in gallery
        assert (args.output / sample["video"]).read_bytes() == mp4_bytes
    with (args.output / "visual_review.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 15


@pytest.mark.parametrize("failure", ["truncated", "wrong_frames", "bad_mp4"])
def test_invalid_video_stops_batch_and_records_failure(
    sampling, monkeypatch, tmp_path, mp4_bytes, failure
):
    def open_request(req, timeout):
        if isinstance(req, str):
            return io.BytesIO(json.dumps(dict(case=sampling.CASES[0], ready=True)).encode())
        if failure == "truncated":
            return video_response(mp4_bytes[:100], declared_bytes=len(mp4_bytes))
        if failure == "wrong_frames":
            return video_response(mp4_bytes, frames=120)
        return video_response(b"not an mp4")

    monkeypatch.setattr(sampling, "opener", lambda: SimpleNamespace(open=open_request))
    args = SimpleNamespace(output=tmp_path / "quality", timeout=10)
    manifest = sampling.prepare(args)
    av = pytest.importorskip("av")
    expected_error = {
        "truncated": EOFError,
        "wrong_frames": ValueError,
        "bad_mp4": av.error.InvalidDataError,
    }[failure]
    with pytest.raises(expected_error):
        sampling.sample_case(args, manifest, sampling.CASES[0], "http://baseline")
    result = json.loads((args.output / "manifest.json").read_text())
    assert not result["complete"]
    assert result["samples"][0]["status"] == "failed"
    assert result["samples"][0]["error"]
    assert all(s["status"] == "pending" for s in result["samples"][1:])
    assert not list(args.output.rglob("*.mp4"))
    assert not list(args.output.rglob("*.part"))


def test_output_directory_is_never_overwritten(sampling, tmp_path):
    args = SimpleNamespace(output=tmp_path)
    marker = tmp_path / "existing.mp4"
    marker.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        sampling.prepare(args)
    assert marker.read_bytes() == b"keep"
