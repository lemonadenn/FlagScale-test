#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""HZK_XL0001: client latency until the complete video is available to the user."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from http_throughput import PROMPT, ROOT, service_config, write_json

CASES = ("ar_diffusion_baseline", "horizonkv")


def request(url, output, timeout):
    """The user can open the video once its complete MP4 has been saved locally."""
    output.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url.rstrip("/") + "/generate",
        data=json.dumps({"prompt": PROMPT, "seed": 42}).encode(),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    record = {
        "prompt": PROMPT,
        "seed": 42,
        "success": False,
        "url": url,
        "first_frame_definition": "complete_mp4_saved_and_available_to_open",
    }
    start_unix, start = time.time(), time.perf_counter()
    record["t_start_unix"] = start_unix
    try:
        with opener.open(req, timeout=timeout) as response:
            if response.status != 200 or response.headers.get_content_type() != "video/mp4":
                raise ValueError("Expected HTTP 200 video/mp4 response")
            expected = int(response.headers.get("Content-Length", 0))
            if expected <= 0 or response.headers.get("X-Configuration-Verified") != "1":
                raise ValueError("Empty video or unverified runtime configuration")
            received = 0
            with (output / "request_0000.mp4").open("wb") as stream:
                while received < expected:
                    chunk = response.read(min(expected - received, 1 << 20))
                    if not chunk:
                        raise EOFError("Truncated MP4 response")
                    stream.write(chunk)
                    received += len(chunk)
            # In this complete-file delivery flow, video availability and E2E
            # completion use exactly the same event and clock samples.
            end_unix, elapsed_ms = time.time(), (time.perf_counter() - start) * 1000
            record.update(
                first_frame_arrival_unix=end_unix,
                first_frame_ms=elapsed_ms,
                video_available_unix=end_unix,
                video_available_ms=elapsed_ms,
                t_end_unix=end_unix,
                latency_ms=elapsed_ms,
                status=response.status,
                output_frames=int(response.headers["X-Frames"]),
                gpu=response.headers["X-GPU"],
                generation_ms=float(response.headers["X-Generation-Ms"]),
                configuration_verified=True,
                response_bytes=received,
                success=True,
            )
    except Exception as exc:
        record.update(success=False, error=str(exc))
        raise
    finally:
        write_json(output / "request.json", record)
    return record


def validate_video_metadata(output, frames):
    """Inspect MP4 stream headers only; never decode, sample or export frames."""
    import av

    path = output / "request_0000.mp4"
    with av.open(str(path)) as container:
        if len(container.streams.video) != 1:
            raise ValueError("Expected one MP4 video stream")
        stream = container.streams.video[0]
        result = dict(
            path=str(path),
            frames=stream.frames,
            width=stream.width,
            height=stream.height,
            fps=float(stream.average_rate) if stream.average_rate is not None else None,
            validation_method="mp4_stream_headers_without_decoding",
        )
    result["valid"] = (
        result["frames"] == frames
        and result["width"] == 832
        and result["height"] == 480
        and result["fps"] == 24
    )
    write_json(output / "video_metadata.json", result)
    if not result["valid"]:
        raise ValueError("MP4 stream metadata does not match requested video specification")
    return result


def client(args):
    args.output.mkdir(parents=True, exist_ok=False)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(args.url + "/health", timeout=10) as response:
        health = json.load(response)
    if not health.get("ready") or health.get("case") != args.case:
        raise ValueError("Health check does not match the requested pipeline")
    write_json(args.output / "health.json", health)
    warmups = args.warmup if args.warmup is not None else (1 if args.case == CASES[0] else 3)
    records = []
    for phase, count in (("warmup", warmups), ("measured", args.requests)):
        for index in range(count):
            out = args.output / phase / f"request{index + 1}"
            record = request(args.url, out, args.timeout)
            validate_video_metadata(out, args.duration * 24)
            if record["output_frames"] != args.duration * 24:
                raise ValueError("Response frame count does not match requested duration")
            if phase == "measured":
                records.append(record)
            print(
                f"{args.case} {phase} {index + 1}/{count}: "
                f"e2e={record['latency_ms'] / 1000:.3f}s "
                f"video_available={record['video_available_ms'] / 1000:.3f}s",
                flush=True,
            )
    summary = dict(
        case=args.case,
        concurrency=1,
        batch_size=1,
        warmup_requests=warmups,
        measured_requests=len(records),
        mean_ms=sum(r["latency_ms"] for r in records) / len(records),
        mean_first_frame_ms=sum(r["first_frame_ms"] for r in records) / len(records),
        mean_video_available_ms=sum(r["video_available_ms"] for r in records) / len(records),
        first_frame_definition="complete_mp4_saved_and_available_to_open",
        all_requests_validated=True,
        validation_method="mp4_stream_headers_without_decoding",
    )
    write_json(args.output / "summary.json", summary)
    return summary


def compare(baseline, horizon):
    reduction = (1 - horizon["mean_ms"] / baseline["mean_ms"]) * 100
    first_frame_ok = horizon["mean_first_frame_ms"] <= baseline["mean_first_frame_ms"]
    return dict(
        baseline=baseline,
        horizonkv=horizon,
        latency_reduction_percent=reduction,
        first_frame_threshold_met=first_frame_ok,
        thresholds_met=horizon["mean_ms"] <= baseline["mean_ms"] * 0.9 and first_frame_ok,
    )


def aggregate(rounds, args):
    rates = [r["latency_reduction_percent"] for r in rounds]
    spread = max(rates) - min(rates)
    return dict(
        rounds_completed=len(rounds),
        mean_latency_reduction_percent=sum(rates) / len(rates),
        range_percentage_points=spread,
        all_rounds_thresholds_met=all(r["thresholds_met"] for r in rounds),
        range_threshold_met=spread <= 5,
        sampling_requirements_met=len(rounds) >= 3
        and args.requests >= 3
        and args.baseline_warmup >= 1
        and args.horizonkv_warmup >= 3
        and args.duration == 10,
        additional_rounds_required=2 if spread > 5 else 0,
        formal_acceptance=False,
    )


def environment(output, args):
    import torch
    from correctness import sha256

    hardware = subprocess.run(["nvidia-smi", "-q"], capture_output=True, text=True, timeout=60)
    (output / "nvidia-smi.txt").write_text(hardware.stdout + hardware.stderr)
    if hardware.returncode:
        raise RuntimeError("GPU preflight failed; see nvidia-smi.txt")
    for name, command in (
        ("git-head.txt", ["git", "rev-parse", "HEAD"]),
        ("git-status.txt", ["git", "status", "--short"]),
    ):
        (output / name).write_text(subprocess.check_output(command, cwd=ROOT, text=True))
    cfg = service_config(SimpleNamespace(case=CASES[0], output=output, duration=args.duration))
    assets = Path(cfg.engine.model) / "wan_models/Wan2.1-T2V-1.3B"
    weights = [
        Path(cfg.engine.pipeline.from_pretrained.checkpoint),
        assets / "Wan2.1_VAE.pth",
        assets / "models_t5_umt5-xxl-enc-bf16.pth",
    ]
    write_json(output / "weights_sha256.json", {str(p.resolve()): sha256(p) for p in weights})
    write_json(
        output / "environment.json",
        dict(
            python=sys.version,
            torch=torch.__version__,
            cuda=torch.version.cuda,
            image_id=os.environ.get("CONTAINER_IMAGE_ID", "not supplied"),
            clock_policy=os.environ.get("GPU_CLOCK_POLICY", "not supplied"),
            ntp_status=os.environ.get("NTP_STATUS", "not supplied"),
        ),
    )


def run(args):
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    spec = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    spec.update(
        test_case="HZK_XL0001",
        concurrency=1,
        batch_size=1,
        prompt=PROMPT,
        seed=42,
        fps=24,
        width=832,
        height=480,
        baseline_history_latent_frames=6,
        order=list(CASES) * args.rounds,
        retries=0,
        first_frame_definition="complete_mp4_saved_and_available_to_open",
        timing_schema_version=2,
        end_definition="complete MP4 received and file closed; same event as video availability",
        validation_method="mp4_stream_headers_without_decoding",
        formal_acceptance=False,
    )
    write_json(args.output / "spec.json", spec)
    from omegaconf import OmegaConf

    for case in CASES:
        cfg = service_config(
            SimpleNamespace(case=case, output=args.output / case, duration=args.duration)
        )
        (args.output / f"{case}.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
    if args.dry_run:
        return
    environment(args.output, args)
    with socket.socket() as probe:
        probe.bind((args.host, args.port))
    url = f"http://{args.host}:{args.port}"
    rounds = []
    for round_id in range(1, args.rounds + 1):
        pair = {}
        for case in CASES:
            out = args.output / f"round{round_id}" / case
            out.mkdir(parents=True)
            env = os.environ.copy()
            env.update(
                OMP_NUM_THREADS="4",
                MKL_NUM_THREADS="4",
                OPENBLAS_NUM_THREADS="1",
                TOKENIZERS_PARALLELISM="false",
                PYTHONDONTWRITEBYTECODE="1",
            )
            command = [
                sys.executable,
                str(Path(__file__).with_name("http_throughput.py")),
                "serve",
                "--case",
                case,
                "--gpu",
                args.gpu,
                "--host",
                args.host,
                "--port",
                str(args.port),
                "--duration",
                str(args.duration),
                "--output",
                str(out),
            ]
            with (out / "service.log").open("w") as log:
                process = subprocess.Popen(
                    command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
                )
                try:
                    deadline = time.monotonic() + args.load_timeout
                    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                    while True:
                        if process.poll() is not None:
                            raise RuntimeError(f"Service exited during load: {out}/service.log")
                        if time.monotonic() > deadline:
                            raise TimeoutError(f"Model load timeout: {out}")
                        try:
                            with opener.open(url + "/health", timeout=1) as response:
                                health = json.load(response)
                                if health.get("ready") and health.get("case") == case:
                                    break
                        except (OSError, urllib.error.URLError):
                            pass
                        time.sleep(1)
                    pair[case] = client(
                        SimpleNamespace(
                            output=out / "client",
                            url=url,
                            case=case,
                            duration=args.duration,
                            warmup=args.baseline_warmup
                            if case == CASES[0]
                            else args.horizonkv_warmup,
                            requests=args.requests,
                            timeout=args.timeout,
                        )
                    )
                finally:
                    if process.poll() is None:
                        process.terminate()
                    try:
                        code = process.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        code = process.wait()
                    write_json(out / "exit_status.json", {"exit_code": code})
                if code:
                    raise RuntimeError(f"Service shutdown failed: {out}")
        result = compare(pair[CASES[0]], pair[CASES[1]])
        rounds.append(result)
        write_json(args.output / f"round{round_id}" / "comparison.json", result)
        write_json(args.output / "aggregate.json", aggregate(rounds, args))
        print(f"ROUND {round_id}: {json.dumps(result)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "client"):
        sub = commands.add_parser(name)
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--duration", type=int, default=10)
        sub.add_argument("--requests", type=int, default=3)
        sub.add_argument("--timeout", type=float, default=1800)
        if name == "client":
            sub.add_argument("--url", default="http://127.0.0.1:18600")
            sub.add_argument("--case", choices=CASES, required=True)
            sub.add_argument("--warmup", type=int)
        else:
            sub.add_argument("--gpu", default="0")
            sub.add_argument("--host", default="127.0.0.1")
            sub.add_argument("--port", type=int, default=18600)
            sub.add_argument("--rounds", type=int, default=3)
            sub.add_argument("--baseline-warmup", type=int, default=1)
            sub.add_argument("--horizonkv-warmup", type=int, default=3)
            sub.add_argument("--load-timeout", type=float, default=600)
            sub.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.duration <= 0 or args.requests <= 0 or args.timeout <= 0:
        parser.error("duration, requests and timeout must be positive")
    if args.command == "run":
        if args.rounds <= 0 or min(args.baseline_warmup, args.horizonkv_warmup) < 0:
            parser.error("rounds must be positive and warmup counts nonnegative")
        run(args)
    else:
        if args.warmup is not None and args.warmup < 0:
            parser.error("warmup must be nonnegative")
        client(args)


if __name__ == "__main__":
    main()
