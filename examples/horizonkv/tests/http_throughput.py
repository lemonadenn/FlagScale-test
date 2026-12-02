#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""HTTP video service and closed-loop client for HZK_XL0002.

Each service process owns one GPU and one persistent FlagScale InferenceEngine.
The client holds one outstanding request per replica; batch size is always one.
Latency includes inference, MP4 encoding, HTTP transfer and client file writes.
This harness uses FlagScale's inference engine, not its vLLM serve backend.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROMPT = (
    "A cinematic shot of a red fox walking slowly through a sunlit green meadow, "
    "natural motion, realistic fur, stable camera."
)
# Keep the single prompt above for correctness and latency clients. Throughput
# requests cycle through this fixed set by request index for paired comparisons.
PROMPTS = (
    PROMPT,
    "A woman in a blue jacket walks along a quiet park path and turns toward the camera, "
    "natural movement, consistent clothing, soft daylight, stable full-body shot.",
    "A cinematic camera tracks forward along a rainy city street at night, glowing shop "
    "windows and neon reflections on wet pavement, smooth continuous movement.",
    "A hand slowly pours clear water from a glass pitcher into a transparent glass on a "
    "wooden table, realistic splashes and reflections, soft window light, close-up shot.",
    "A golden dog and a black dog run together across a grassy field and cross paths, "
    "natural coordinated motion, consistent fur colors, sunny afternoon, wide shot.",
    "Ocean waves roll onto a sandy beach and recede around smooth stones, gentle sea "
    "foam, warm sunset light, stationary wide camera shot.",
    "A cyclist wearing a red helmet rides along a country road past green fields, "
    "natural pedaling, consistent bicycle shape, smooth side-tracking camera.",
    "A small yellow bird lands on a flowering branch and gently turns its head, detailed "
    "feathers, leaves moving in a light breeze, soft morning light, stable close-up.",
    "A chef slices a cucumber on a wooden cutting board in a bright kitchen, controlled "
    "hand movements, realistic vegetables and utensils, steady close-up camera.",
    "A sailboat glides across a calm lake with distant mountains reflected in the water, "
    "gentle ripples, white sail moving in the breeze, wide cinematic shot.",
    "A tabby cat stretches on a windowsill and sits up to look outside, natural body "
    "movement, consistent fur markings, warm indoor light, stationary medium shot.",
    "A train moves across a stone bridge through a green mountain valley, distant mist, "
    "realistic scenery, smooth camera pan following the train.",
    "A dancer in a flowing white dress slowly turns in an empty sunlit studio, graceful "
    "continuous motion, consistent face and clothing, stable full-body camera shot.",
    "A butterfly flutters above purple lavender flowers and settles on a blossom, "
    "detailed wings, gentle breeze, shallow depth of field, steady macro camera shot.",
    "A silver car drives along a winding coastal road beside blue water, realistic "
    "reflections, consistent vehicle shape, smooth elevated tracking camera.",
    "A potter shapes a clay bowl on a spinning pottery wheel, wet hands moving smoothly, "
    "realistic clay texture, soft workshop light, stable close-up camera shot.",
)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def percentile(values, q):
    ordered = sorted(values)
    if not ordered:
        return None
    p = (len(ordered) - 1) * q / 100
    return (
        ordered[math.floor(p)] * (math.ceil(p) - p) + ordered[math.ceil(p)] * (p - math.floor(p))
        if p % 1
        else ordered[int(p)]
    )


def service_config(args):
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(ROOT / f"examples/horizonkv/conf/inference/{args.case}.yaml")
    cfg.engine.model = str(
        Path(os.environ.get("HORIZONKV_ASSETS", ROOT / "models/horizonkv")).resolve()
    )
    cfg.engine.results_path = str(args.output / "unused")
    cfg.generate.latent_frames = 3 * math.ceil((args.duration * 24 + 6) / 12)
    cfg.generate.duration_seconds = args.duration
    cfg.generate.profile = getattr(args, "correctness_log", False)
    return cfg


def serve(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    import imageio.v2 as imageio
    import numpy as np
    import torch
    from omegaconf import OmegaConf

    sys.path.insert(0, str(ROOT))
    from flagscale.inference.core.inference_engine import InferenceEngine

    cfg = service_config(args)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"gpu{args.gpu}.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
    evidence = getattr(args, "correctness_log", False)
    if evidence:
        from correctness import event, trace_kv

        event("SERVICE_START", case=args.case, gpu=args.gpu, pid=os.getpid())
    engine = InferenceEngine(cfg.engine)
    lock = threading.Lock()
    fps, frames = 24, args.duration * 24
    latent_frames = cfg.generate.latent_frames
    # Both Krea adapters apply the same initial three-pixel-frame crop.
    crop = 0

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, code, content, kind="application/json", headers=None):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(content)))
            for k, v in (headers or {}).items():
                self.send_header(k, str(v))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if self.path != "/health":
                return self.send(404, b"{}")
            self.send(
                200,
                json.dumps(
                    {"ready": True, "gpu": args.gpu, "case": args.case, "batch_size": 1}
                ).encode(),
            )

        def do_POST(self):
            if self.path != "/generate":
                return self.send(404, b"{}")
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size < 65536:
                    return self.send(400, b'{"error":"invalid request length"}')
                body = json.loads(self.rfile.read(size))

                # A replica serializes requests: the pipelines maintain mutable KV/VAE state.
                with lock:
                    start = time.perf_counter()
                    if evidence:
                        event(
                            "REQUEST_START",
                            prompt=body["prompt"],
                            seed=int(body["seed"]),
                            latent_frames=latent_frames,
                        )
                    trace = (
                        trace_kv(engine.model_or_pipeline, args.case, args.output)
                        if evidence
                        else contextlib.nullcontext()
                    )
                    with trace:
                        output = engine.generate(
                            prompt=body["prompt"],
                            latent_frames=latent_frames,
                            height=480,
                            width=832,
                            output_type="np",
                            return_latents=False,
                            profile=evidence,
                            generator=OmegaConf.create(
                                {"seed": int(body["seed"]), "device": "cuda"}
                            ),
                        )
                    torch.cuda.synchronize()
                    video = output.frames[0][crop : crop + frames]
                    if video.shape != (frames, 480, 832, 3):
                        raise RuntimeError(f"Incorrect output shape: {video.shape}")
                    generation_ms = (time.perf_counter() - start) * 1000
                    metadata = output.metadata
                    verified = (
                        metadata.get("gpu_cache_frames")
                        == int(cfg.engine.pipeline.from_pretrained.horizonkv.cache)
                        if args.case == "horizonkv"
                        else metadata.get("actual_kv_capacity_frames")
                        == int(cfg.engine.pipeline.from_pretrained.context_latent_frames) + 3
                        and metadata.get("historical_recomputation") is True
                    )
                    if not verified:
                        raise RuntimeError("Runtime KV configuration did not match the config")
                    manifest = args.output / f"gpu{args.gpu}.runtime.json"
                    if not manifest.exists():
                        write_json(manifest, metadata)
                    if evidence:
                        event("KV_SUMMARY", **metadata)
                    with tempfile.TemporaryDirectory(prefix="hzk-http-") as temp:
                        path = Path(temp) / "video.mp4"
                        # Limit encoder threads to avoid 8 replicas oversubscribing CPUs.
                        with imageio.get_writer(
                            path,
                            fps=fps,
                            codec="libx264",
                            quality=5,
                            macro_block_size=16,
                            ffmpeg_params=["-threads", "2"],
                        ) as writer:
                            for frame in video:
                                writer.append_data((np.clip(frame, 0, 1) * 255).astype(np.uint8))
                        payload = path.read_bytes()
                    del output, video
                    headers = {
                        "X-Frames": frames,
                        "X-GPU": args.gpu,
                        "X-Generation-Ms": generation_ms,
                        "X-Configuration-Verified": 1,
                    }
                    self.send(200, payload, "video/mp4", headers)
                    if evidence:
                        event(
                            "REQUEST_COMPLETE",
                            status=200,
                            frames=frames,
                            fps=fps,
                            width=832,
                            height=480,
                            generation_ms=generation_ms,
                            response_bytes=len(payload),
                        )
            except (BrokenPipeError, ConnectionResetError):
                print("Client disconnected", flush=True)
            except Exception as exc:
                traceback.print_exc()
                if evidence:
                    event("ERROR", error=str(exc))
                error = json.dumps({"error": str(exc)}).encode()
                self.send(500, error)

    server = ThreadingHTTPServer((args.host, args.port), Handler)

    # shutdown() must run outside the serve_forever thread.
    def stop(*_):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if evidence:
        event("SERVICE_READY", case=args.case, host=args.host, port=args.port)
    print(f"READY gpu={args.gpu} port={args.port}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        engine.model_or_pipeline.close()
        if evidence:
            event("SERVICE_STOP", exit_code=0)


def phase(urls, count, seconds, timeout, output, phase_name):
    output.mkdir(parents=True, exist_ok=True)
    barrier = threading.Barrier(len(urls) + 1)
    records, guard = [], threading.Lock()
    stop = threading.Event()
    counter = iter(range(count)) if count else None
    origin = [0.0]
    journal = (output / "requests.jsonl").open("w", buffering=1)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def lane(lane_id, url):
        barrier.wait()
        local_id = 0
        while True:
            with guard:
                if stop.is_set():
                    return
                if count:
                    index = next(counter, None)
                    if index is None:
                        return
                else:
                    if local_id and time.perf_counter() >= origin[0] + seconds:
                        return
                    index = lane_id + local_id * len(urls)
            record = {
                "request": index,
                "lane": lane_id,
                "url": url,
                "prompt_id": index % len(PROMPTS) + 1,
                "prompt": PROMPTS[index % len(PROMPTS)],
                "seed": 42 + index,
                "submitted_unix": time.time(),
                "success": False,
            }
            start = time.perf_counter()
            request = urllib.request.Request(
                url + "/generate",
                data=json.dumps({"prompt": record["prompt"], "seed": record["seed"]}).encode(),
                headers={"Content-Type": "application/json"},
            )
            try:
                with opener.open(request, timeout=timeout) as response:
                    path = output / f"request_{index:04d}.mp4"
                    with path.open("wb") as stream:
                        while chunk := response.read(1 << 20):
                            stream.write(chunk)
                    record.update(
                        status=response.status,
                        output_frames=int(response.headers["X-Frames"]),
                        gpu=response.headers["X-GPU"],
                        output=str(path),
                        generation_ms=float(response.headers["X-Generation-Ms"]),
                        configuration_verified=response.headers.get("X-Configuration-Verified")
                        == "1",
                        success=response.status == 200 and path.stat().st_size > 0,
                    )
            except Exception as exc:
                record.update(status=getattr(exc, "code", 0), error=str(exc))
            record.update(
                completed_unix=time.time(), latency_ms=(time.perf_counter() - start) * 1000
            )
            with guard:
                records.append(record)
                journal.write(json.dumps(record) + "\n")
                print(
                    f"{phase_name} done={len(records)}/{count or 'warmup'} gpu={record.get('gpu', lane_id)} "
                    f"latency={record['latency_ms'] / 1000:.2f}s success={record['success']}",
                    flush=True,
                )
            if not record["success"]:
                stop.set()
                raise RuntimeError(
                    f"Request failed; stop rather than accumulate failures: {record}"
                )
            local_id += 1

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(urls)) as pool:
            futures = [pool.submit(lane, i, u) for i, u in enumerate(urls)]
            origin[0] = time.perf_counter()
            barrier.wait()
            for future in futures:
                future.result()
        wall = time.perf_counter() - origin[0]
    finally:
        journal.close()
    good = [r for r in records if r["success"]]
    summary = dict(
        wall_seconds=wall,
        attempted=len(records),
        completed=len(good),
        failed=len(records) - len(good),
        failure_rate=1 - len(good) / len(records),
        requests_per_minute=len(good) * 60 / wall,
        frames_per_second=sum(r["output_frames"] for r in good) / wall,
        p50_ms=percentile([r["latency_ms"] for r in good], 50),
        p90_ms=percentile([r["latency_ms"] for r in good], 90),
        mean_ms=sum(r["latency_ms"] for r in good) / len(good),
        configuration_verified=all(r["configuration_verified"] for r in good),
    )
    write_json(output / "summary.json", summary)
    return summary


def validate_videos(output, frames):
    """Decode every returned measured MP4 outside the timed interval."""
    import imageio.v2 as imageio

    results = []
    for path in sorted(output.glob("request_*.mp4")):
        with imageio.get_reader(path) as reader:
            metadata = reader.get_meta_data()
            count = sum(1 for _ in reader)
        valid = count == frames and metadata["size"] == (832, 480) and metadata["fps"] == 24
        results.append(
            {
                "path": str(path),
                "frames": count,
                "size": metadata["size"],
                "fps": metadata["fps"],
                "valid": valid,
            }
        )
    write_json(output / "decoded_videos.json", results)
    if not results or not all(r["valid"] for r in results):
        raise RuntimeError("Returned MP4 failed decode/shape validation")


def run(args):
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    gpus = args.gpus.split(",")
    if len(set(gpus)) != len(gpus) or args.requests < len(gpus):
        raise ValueError("Use unique GPUs and at least one request per GPU")
    env = os.environ.copy()
    env.update(
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONDONTWRITEBYTECODE="1",
    )
    spec = vars(args).copy()
    spec["output"] = str(args.output)
    spec.update(
        prompts=PROMPTS,
        prompt_count=len(PROMPTS),
        prompt_selection="prompts[request_index % len(prompts)]",
        seed_base=42,
        fps=24,
        width=832,
        height=480,
        replicas=len(gpus),
        concurrency=len(gpus),
        batch_size=1,
        retries=0,
        timeout_seconds=args.timeout,
    )
    write_json(args.output / "spec.json", spec)
    hardware = subprocess.check_output(["nvidia-smi", "-q"], text=True)
    (args.output / "nvidia-smi.txt").write_text(hardware)
    (args.output / "git-head.txt").write_text(
        subprocess.check_output(["git", "rev-parse", "HEAD"], text=True)
    )
    print(f"OUTPUT {args.output}", flush=True)
    all_results = []
    for round_id in range(1, args.rounds + 1):
        comparison = {}
        for case in args.cases.split(","):
            out = args.output / f"round{round_id}" / case
            out.mkdir(parents=True)
            processes, logs = [], []
            urls = [f"http://{args.host}:{args.port + i}" for i in range(len(gpus))]
            try:
                for i, gpu in enumerate(gpus):
                    log = (out / f"gpu{gpu}.log").open("w")
                    logs.append(log)
                    command = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "serve",
                        "--case",
                        case,
                        "--gpu",
                        gpu,
                        "--port",
                        str(args.port + i),
                        "--host",
                        args.host,
                        "--duration",
                        str(args.duration),
                        "--output",
                        str(out),
                    ]
                    processes.append(
                        subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
                    )
                print(f"LOADING round={round_id} case={case} replicas={len(gpus)}", flush=True)
                deadline = time.monotonic() + args.load_timeout
                pending = set(urls)
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                while pending:
                    if any(p.poll() is not None for p in processes):
                        raise RuntimeError(f"Service exited during model load: {out}")
                    if time.monotonic() > deadline:
                        raise TimeoutError("Model load deadline exceeded")
                    for url in list(pending):
                        try:
                            with opener.open(url + "/health", timeout=1) as r:
                                if json.load(r)["ready"]:
                                    pending.remove(url)
                        except (OSError, urllib.error.URLError):
                            pass
                    time.sleep(2)
                print(f"READY round={round_id} case={case}", flush=True)
                phase(urls, 0, args.warmup_seconds, args.timeout, out / "warmup", "warmup")
                summary = phase(urls, args.requests, 0, args.timeout, out / "measured", "measured")
                comparison[case] = summary
                print(f"SUMMARY {case} {json.dumps(summary)}", flush=True)
            finally:
                for process in processes:
                    if process.poll() is None:
                        process.terminate()
                for process in processes:
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                for log in logs:
                    log.close()
            validate_videos(out / "measured", args.duration * 24)
        if {"horizonkv", "ar_diffusion_baseline"} <= comparison.keys():
            h, b = comparison["horizonkv"], comparison["ar_diffusion_baseline"]
            rq = (h["requests_per_minute"] / b["requests_per_minute"] - 1) * 100
            p90_change = (h["p90_ms"] / b["p90_ms"] - 1) * 100
            comparison.update(
                throughput_improvement_percent=rq,
                p90_change_percent=p90_change,
                thresholds_met=rq >= 20
                and p90_change <= 30
                and max(h["failure_rate"], b["failure_rate"]) <= 0.01,
            )
        write_json(args.output / f"round{round_id}" / "comparison.json", comparison)
        all_results.append(comparison)
        print(f"COMPARISON round={round_id} {json.dumps(comparison)}", flush=True)
    write_json(args.output / "comparison.json", all_results)
    pairs = [r for r in all_results if "throughput_improvement_percent" in r]
    if pairs:
        aggregate = {
            "rounds_completed": len(pairs),
            "requests_per_case_per_round": args.requests,
            "mean_throughput_improvement_percent": sum(
                r["throughput_improvement_percent"] for r in pairs
            )
            / len(pairs),
            "all_rounds_thresholds_met": all(r["thresholds_met"] for r in pairs),
        }
        write_json(args.output / "aggregate.json", aggregate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("serve", "run"):
        sub = commands.add_parser(name)
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--host", default="127.0.0.1")
        sub.add_argument("--port", type=int, default=18600)
        sub.add_argument("--duration", type=int, default=10)
        if name == "serve":
            sub.add_argument(
                "--case", choices=("horizonkv", "ar_diffusion_baseline"), required=True
            )
            sub.add_argument("--gpu", required=True)
            sub.add_argument(
                "--correctness-log",
                action="store_true",
                help="Record KV diagnostics for HZK_GN0001; adds synchronization",
            )
        else:
            sub.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
            sub.add_argument("--requests", type=int, default=32)
            sub.add_argument("--rounds", type=int, default=3)
            sub.add_argument("--warmup-seconds", type=float, default=60)
            sub.add_argument("--timeout", type=float, default=1800)
            sub.add_argument("--load-timeout", type=float, default=1800)
            sub.add_argument("--cases", default="ar_diffusion_baseline,horizonkv")
    args = parser.parse_args()
    if args.duration <= 0:
        parser.error("duration must be positive")
    if args.command == "run" and (
        args.requests <= 0 or args.rounds <= 0 or args.warmup_seconds <= 0 or args.timeout <= 0
    ):
        parser.error("requests, rounds, warmup-seconds and timeout must be positive")
    (serve if args.command == "serve" else run)(args)


if __name__ == "__main__":
    main()
