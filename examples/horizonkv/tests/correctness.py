#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""HZK_GN0001 configuration, service diagnostics and fixed-request evidence."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from http_throughput import PROMPT, ROOT, service_config, write_json

CASES = ("ar_diffusion_baseline", "horizonkv")


def event(name, **fields):
    print(json.dumps(dict(event=name, unix=time.time(), **fields)), flush=True)


@contextlib.contextmanager
def trace_kv(pipeline, case, output):
    """Observe layer 0 after clean commits; never infer evictions from config.

    Slot changes are NET differences between successive block snapshots, not
    total transfer counts. Synchronization makes this unsuitable for timing.
    """
    if case != "horizonkv":
        yield
        return
    import torch

    from flagscale.inference.core.diffusion.horizonkv.algorithm import triton_kernels
    from flagscale.inference.core.diffusion.horizonkv.algorithm.cache_slots import (
        _kv_cache_wait_pending_slot_metadata_commit,
    )

    previous = set()
    counts = dict(
        sparse_backend_calls=0, sparse_backend_successes=0, snapshots=0, net_evicted_head_frames=0
    )
    journal = (output / "kv_events.jsonl").open("a", buffering=1)

    def observe(_module, _args, kwargs, _result):
        nonlocal previous
        if not kwargs.get("kv_cache_update"):
            return
        cache = kwargs["kv_cache"][0]
        _kv_cache_wait_pending_slot_metadata_commit(cache)
        torch.cuda.synchronize()
        ids = cache["gpu_slot_frame_ids_tensor_cpu"].tolist()
        current = {(head, frame) for head, row in enumerate(ids) for frame in row if frame >= 0}
        counts["snapshots"] += 1
        counts["net_evicted_head_frames"] += len(previous - current)
        record = dict(
            event="KV_WINDOW",
            unix=time.time(),
            layer=0,
            committed_latent_frames=kwargs["current_start"] // cache["frame_seqlen"] + 3,
            gpu_capacity_per_head=cache["gpu_cache_frames"],
            retained_head_frames=len(previous & current),
            evicted_head_frames=len(previous - current),
            loaded_head_frames=len(current - previous),
            resident_head0=ids[0],
            historical_recompute_forwards=0,
        )
        journal.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        previous = current

    def instrument(function):
        def wrapped(**kwargs):
            counts["sparse_backend_calls"] += 1
            result = function(**kwargs)
            counts["sparse_backend_successes"] += int(result is not None)
            return result

        return wrapped

    try:
        with contextlib.ExitStack() as stack:
            for name in ("_rows_blocksparse_attention", "_rows_blocksparse_attention_varlen"):
                stack.enter_context(
                    patch.object(triton_kernels, name, instrument(getattr(triton_kernels, name)))
                )
            handle = pipeline.native_pipeline.generator.register_forward_hook(
                observe, with_kwargs=True
            )
            stack.callback(handle.remove)
            yield
    finally:
        journal.close()
        write_json(output / "kv_trace_summary.json", counts)
        event("KV_TRACE_SUMMARY", **counts)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(output, gpu):
    from omegaconf import OmegaConf

    output.mkdir(parents=True, exist_ok=True)
    configs = {}
    for case in CASES:
        args = SimpleNamespace(case=case, output=output / case, duration=10, correctness_log=True)
        cfg = service_config(args)
        configs[case] = OmegaConf.to_container(cfg, resolve=True)
        (output / f"{case}.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))

    def differences(a, b, prefix=""):
        rows = []
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(a.keys() | b.keys()):
                rows.extend(differences(a.get(key), b.get(key), f"{prefix}.{key}".strip(".")))
        elif a != b:
            rows.append(dict(field=prefix, baseline=a, horizonkv=b))
        return rows

    diff = differences(configs[CASES[0]], configs[CASES[1]])
    write_json(
        output / "config_diff.json",
        dict(
            differences=diff,
            literal_switch_only_match=False,
            implementation_differences=[
                "Dense Krea GenerationSession vs HorizonKV causal pipeline",
                "Shared FP16 streaming VAE decoder and initial 3-pixel-frame crop; baseline additionally reencodes boundary pixels",
                "6 context + 3 current latents, historical recomputation vs CPU KV history + 15 GPU slots",
            ],
        ),
    )
    write_json(output / "request.json", dict(prompt=PROMPT, seed=42))
    write_json(
        output / "spec.json",
        dict(
            test_case="HZK_GN0001",
            prompt=PROMPT,
            seed=42,
            duration_seconds=10,
            fps=24,
            frames=240,
            width=832,
            height=480,
            gpu=gpu,
            formal_acceptance=False,
            human_review="pending: 3 independent reviewers",
        ),
    )
    (output / "visual_review.csv").write_text(
        "pipeline,reviewer,name,playable,no_black_frames,no_corruption,no_jumps,semantic_match,comments\n"
        + "".join(f"{case},{reviewer},,,,,,,\n" for case in CASES for reviewer in range(1, 4))
    )


def request(args):
    """Receive a complete MP4, decode all frames and save 2 samples per second."""
    import imageio.v2 as imageio

    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "output.mp4"
    if path.exists():
        raise FileExistsError(path)
    body = dict(prompt=PROMPT, seed=42)
    write_json(args.output / "request.json", body)
    started = time.time()
    req = urllib.request.Request(
        args.url.rstrip("/") + "/generate",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=args.timeout) as response:
        headers = dict(response.headers)
        status = response.status
        with path.open("xb") as stream:
            while chunk := response.read(1 << 20):
                stream.write(chunk)
    completed = time.time()
    samples = args.output / "samples"
    samples.mkdir()
    count, extracted = 0, []
    with imageio.get_reader(path) as reader:
        metadata = reader.get_meta_data()
        for index, frame in enumerate(reader):
            if index % 12 == 0 and index < 240:
                sample = samples / f"frame_{index:04d}.png"
                imageio.imwrite(sample, frame)
                extracted.append(str(sample.relative_to(args.output)))
            if frame.shape != (480, 832, 3):
                raise RuntimeError(f"Invalid decoded shape at frame {index}: {frame.shape}")
            count += 1
    valid = (
        status == 200
        and count == 240
        and metadata["fps"] == 24
        and metadata["size"] == (832, 480)
        and len(extracted) == 20
        and headers.get("X-Configuration-Verified") == "1"
    )
    report = dict(
        status=status,
        submitted_unix=started,
        completed_unix=completed,
        frames=count,
        fps=metadata["fps"],
        size=metadata["size"],
        samples=extracted,
        sha256=sha256(path),
        headers=headers,
        valid=valid,
        human_review="pending",
    )
    write_json(args.output / "validation.json", report)
    event("VIDEO_VALIDATED", valid=valid, frames=count, samples=len(extracted))
    if not valid:
        raise RuntimeError("Video does not satisfy HZK_GN0001 output specification")


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    prepare(output, args.gpu)
    (output / "git-head.txt").write_text(
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True)
    )
    (output / "git-status.txt").write_text(
        subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True)
    )
    hardware = subprocess.run(["nvidia-smi", "-q"], capture_output=True, text=True, timeout=60)
    (output / "nvidia-smi.txt").write_text(hardware.stdout + hardware.stderr)
    if hardware.returncode:
        raise RuntimeError("GPU preflight failed; see nvidia-smi.txt")
    import torch

    write_json(
        output / "environment.json",
        dict(
            python=sys.version,
            torch=torch.__version__,
            cuda=torch.version.cuda,
            image_id=os.environ.get("CONTAINER_IMAGE_ID", "not supplied"),
        ),
    )
    checkpoint = service_config(
        SimpleNamespace(case=CASES[0], output=output, duration=10)
    ).engine.pipeline.from_pretrained.checkpoint
    assets = Path(os.environ.get("HORIZONKV_ASSETS", ROOT / "models/horizonkv"))
    shared = assets / "wan_models/Wan2.1-T2V-1.3B"
    weights = [
        Path(checkpoint),
        shared / "Wan2.1_VAE.pth",
        shared / "models_t5_umt5-xxl-enc-bf16.pth",
    ]
    event("HASHING_WEIGHTS")
    write_json(output / "weights_sha256.json", {str(p.resolve()): sha256(p) for p in weights})
    url = f"http://127.0.0.1:{args.port}"
    # Reject a pre-existing listener so /health cannot accidentally match another run.
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.port))
    reports = {}
    for case in CASES:
        out = output / case
        env = os.environ.copy()
        env.update(
            CASE_ROOT=str(out),
            PYTHON_BIN=sys.executable,
            HORIZONKV_GPU=args.gpu,
            PORT=str(args.port),
            HOST="127.0.0.1",
        )
        event("STARTING", case=case, output=str(out))
        with (output / f"{case}.launcher.log").open("w") as log:
            process = subprocess.Popen(
                ["bash", str(Path(__file__).with_name("run_pipeline_service.sh")), case],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            successful = False
            try:
                deadline = time.monotonic() + args.load_timeout
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                while True:
                    if process.poll() is not None:
                        raise RuntimeError(f"{case} exited while loading; see {out}/service.log")
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"{case} load timeout")
                    try:
                        with opener.open(url + "/health", timeout=1) as response:
                            health = json.load(response)
                            if health["ready"] and health["case"] == case:
                                write_json(out / "health.json", health)
                                break
                    except (OSError, urllib.error.URLError):
                        pass
                    time.sleep(1)
                request(SimpleNamespace(output=out, url=url, timeout=args.timeout))
                successful = True
            finally:
                if process.poll() is None:
                    process.terminate()
                try:
                    exit_code = process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    process.kill()
                    exit_code = process.wait()
                write_json(
                    out / "exit_status.json",
                    dict(exit_code=exit_code, request_succeeded=successful),
                )
            if exit_code:
                raise RuntimeError(f"{case} exited with {exit_code}")
        reports[case] = json.loads((out / "validation.json").read_text())
    trace = json.loads((output / "horizonkv/kv_trace_summary.json").read_text())
    kv_observed = (
        trace["snapshots"] == 21
        and trace["net_evicted_head_frames"] > 0
        and trace["sparse_backend_successes"] > 0
    )
    write_json(
        output / "summary.json",
        dict(
            automated_checks_passed=all(r["valid"] for r in reports.values()) and kv_observed,
            kv_observed=kv_observed,
            formal_acceptance=False,
            pending=[
                "3 independent visual/semantic reviews",
                "agreement on pipeline implementation differences",
                "HorizonKV historical KV recomputation is intentionally 0; confirm wording with test agency",
            ],
        ),
    )
    event("COMPLETE", output=str(output), kv_observed=kv_observed)
    if not kv_observed:
        raise RuntimeError("KV eviction / sparse attention evidence incomplete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "request", "run"):
        sub = commands.add_parser(name)
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--gpu", default="0")
        sub.add_argument("--timeout", type=float, default=1800)
        if name == "request":
            sub.add_argument("--url", default="http://127.0.0.1:18600")
        if name == "run":
            sub.add_argument("--port", type=int, default=18600)
            sub.add_argument("--load-timeout", type=float, default=600)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.output, args.gpu)
    elif args.command == "request":
        request(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
