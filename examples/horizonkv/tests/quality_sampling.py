#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fixed 5-prompt x 3-seed, paired 10-second video sampling and HTML review."""

from __future__ import annotations

import argparse
import csv
import html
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

from http_throughput import ROOT, service_config, write_json

CASES = ("ar_diffusion_baseline", "horizonkv")
SEEDS = (42, 123, 2026)
PROMPTS = (
    (
        "fox_meadow",
        "A cinematic shot of a red fox walking slowly through a sunlit green meadow, "
        "natural motion, realistic fur, stable camera.",
    ),
    (
        "person_walking",
        "A full-body shot of a woman wearing a blue jacket walking along a park path, "
        "then turning her head toward the camera. Natural body movement, consistent face "
        "and clothing, soft daylight, stable camera.",
    ),
    (
        "city_camera",
        "A smooth cinematic camera tracking forward along a rainy city street at night, "
        "passing parked cars and glowing shop windows. Neon reflections on wet pavement, "
        "realistic perspective, continuous camera movement.",
    ),
    (
        "water_pouring",
        "A close-up shot of a hand slowly pouring clear water from a glass pitcher into "
        "a transparent glass on a wooden table. A continuous stream, realistic splashes "
        "and reflections, soft window light, stable camera.",
    ),
    (
        "dogs_playing",
        "Two dogs, one golden and one black, running and playing together across a grassy "
        "field. They cross paths and turn around, natural coordinated motion, consistent "
        "fur colors and body shapes, sunny afternoon, wide stable camera shot.",
    ),
)


def opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def health(url, case, timeout=10):
    with opener().open(url.rstrip("/") + "/health", timeout=timeout) as response:
        result = json.load(response)
    if not result.get("ready") or result.get("case") != case:
        raise ValueError(f"Service is not ready for {case}: {result}")
    return result


def prepare(args):
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        schema_version=1,
        duration_seconds=10,
        width=832,
        height=480,
        fps=24,
        frames=240,
        seeds=list(SEEDS),
        prompts=[
            dict(id=f"p{i:02d}_{name}", text=text) for i, (name, text) in enumerate(PROMPTS, 1)
        ],
        cases=list(CASES),
        samples=[],
        complete=False,
    )
    for case in CASES:
        for prompt in manifest["prompts"]:
            for seed in SEEDS:
                manifest["samples"].append(
                    dict(
                        case=case,
                        prompt_id=prompt["id"],
                        prompt=prompt["text"],
                        seed=seed,
                        video=f"{case}/{prompt['id']}_seed{seed}.mp4",
                        status="pending",
                    )
                )
    with (args.output / "visual_review.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "prompt_id", "seed", "reviewer", "preferred_pipeline", "semantic_match",
                "temporal_consistency", "motion_quality", "artifacts", "comments",
            ]
        )
        for prompt in manifest["prompts"]:
            for seed in SEEDS:
                writer.writerow([prompt["id"], seed, "", "", "", "", "", "", ""])
    save(args.output, manifest)
    return manifest


def save(output, manifest):
    manifest["complete"] = all(s["status"] == "complete" for s in manifest["samples"])
    write_json(output / "manifest.json", manifest)
    cards = []
    for prompt in manifest["prompts"]:
        for seed in SEEDS:
            videos = []
            for case in CASES:
                sample = next(
                    s
                    for s in manifest["samples"]
                    if s["case"] == case and s["prompt_id"] == prompt["id"] and s["seed"] == seed
                )
                video = (
                    '<video controls muted playsinline preload="none" '
                    f'src="{sample["video"]}"></video>'
                    if sample["status"] == "complete"
                    else f'<p>{html.escape(sample["status"])}</p>'
                )
                videos.append(f'<div><h3>{case}</h3>{video}</div>')
            cards.append(
                f'<section><h2>{prompt["id"]} · seed {seed}</h2>'
                f'<p>{html.escape(prompt["text"])}</p><div class="pair">{"".join(videos)}</div>'
                '<button onclick="playPair(this)">从头播放两边</button> '
                '<button onclick="this.closest(\'section\').querySelectorAll(\'video\')'
                '.forEach(v => v.pause())">暂停两边</button></section>'
            )
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>HorizonKV 生成质量对比</title><style>
body{font:16px sans-serif;margin:24px;background:#f5f5f5;color:#222}
section{background:white;padding:20px;margin:24px 0;border-radius:8px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px}
video{width:100%;aspect-ratio:832/480;background:#111}h3{font-size:16px}
button{padding:8px 16px;margin-top:12px;cursor:pointer}
@media(max-width:800px){.pair{grid-template-columns:1fr}}
</style><h1>HorizonKV 生成质量对比</h1>
<p>5 个固定 prompt × 3 个 seed；左侧 baseline，右侧 HorizonKV。
每条视频 10 秒、832×480、24 fps。请观察语义、主体一致性、运动与画面伪影。</p>
<p>成对播放从同一起点开始，浏览器播放不保证逐帧同步。相同 seed 不保证两套算法的初始噪声逐元素相同。</p>
""" + "\n".join(cards) + """
<script>
async function playPair(button) {
  const videos = [...button.closest('section').querySelectorAll('video')];
  if (videos.length !== 2) return;
  button.disabled = true;
  try {
    await Promise.all(videos.map(v => new Promise((resolve, reject) => {
      v.pause(); v.currentTime = 0;
      if (v.readyState >= 3) return resolve();
      v.addEventListener('canplay', resolve, {once:true});
      v.addEventListener('error', reject, {once:true});
      v.load();
    })));
    await Promise.all(videos.map(v => v.play()));
  } catch (e) { videos.forEach(v => v.pause()); alert('视频加载或播放失败'); }
  finally { button.disabled = false; }
}
</script></html>
"""
    (output / "index.html").write_text(page, encoding="utf-8")


def request_video(url, sample, output, timeout):
    import av

    path = output / sample["video"]
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".mp4.part")
    req = urllib.request.Request(
        url.rstrip("/") + "/generate",
        data=json.dumps(dict(prompt=sample["prompt"], seed=sample["seed"])).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    try:
        with opener().open(req, timeout=timeout) as response:
            if response.status != 200 or response.headers.get_content_type() != "video/mp4":
                raise ValueError("Expected HTTP 200 video/mp4")
            expected = int(response.headers.get("Content-Length", 0))
            if expected <= 0 or response.headers.get("X-Configuration-Verified") != "1":
                raise ValueError("Empty video or unverified pipeline configuration")
            if int(response.headers.get("X-Frames", 0)) != 240:
                raise ValueError("Service must generate 240 frames (10 seconds at 24 fps)")
            received = 0
            with partial.open("xb") as stream:
                while received < expected:
                    chunk = response.read(min(1 << 20, expected - received))
                    if not chunk:
                        raise EOFError("Truncated MP4 response")
                    stream.write(chunk)
                    received += len(chunk)
        # Header validation only: no extracted frames or contact sheets.
        with av.open(str(partial)) as container:
            if len(container.streams.video) != 1:
                raise ValueError("Expected one video stream")
            video = container.streams.video[0]
            if (video.frames, video.width, video.height, video.average_rate) != (240, 832, 480, 24):
                raise ValueError("Video metadata must be 240 frames, 832x480, 24 fps")
        partial.rename(path)
        sample.update(
            status="complete", bytes=received, elapsed_seconds=time.perf_counter() - start
        )
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def sample_case(args, manifest, case, url):
    write_json(args.output / f"{case}.health.json", health(url, case))
    samples = [s for s in manifest["samples"] if s["case"] == case]
    for index, sample in enumerate(samples, 1):
        print(f"{case} {index}/15: {sample['prompt_id']} seed={sample['seed']}", flush=True)
        sample.update(status="running", url=url)
        save(args.output, manifest)
        try:
            request_video(url, sample, args.output, args.timeout)
        except BaseException as exc:
            sample.update(status="failed", error=str(exc) or type(exc).__name__)
            raise
        finally:
            save(args.output, manifest)


def run(args, manifest):
    from omegaconf import OmegaConf

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.port))
    url = f"http://127.0.0.1:{args.port}"
    for case in CASES:
        out = args.output / case
        out.mkdir()
        cfg = service_config(SimpleNamespace(case=case, output=out, duration=10))
        (out / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
        env = os.environ.copy()
        env.update(
            PYTHONPATH=str(ROOT) + os.pathsep + env.get("PYTHONPATH", ""),
            PYTHONDONTWRITEBYTECODE="1",
            TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="4",
            MKL_NUM_THREADS="4",
            OPENBLAS_NUM_THREADS="1",
        )
        command = [
            sys.executable,
            str(Path(__file__).with_name("http_throughput.py")),
            "serve",
            "--case", case,
            "--gpu", args.gpu,
            "--host", "127.0.0.1",
            "--port", str(args.port),
            "--duration", "10",
            "--output", str(out),
        ]
        with (out / "service.log").open("w") as log:
            process = subprocess.Popen(
                command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
            )
            try:
                deadline = time.monotonic() + args.load_timeout
                while True:
                    if process.poll() is not None:
                        raise RuntimeError(f"Service exited during load: {out}/service.log")
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"Model load timed out: {out}/service.log")
                    try:
                        health(url, case, timeout=1)
                        break
                    except (OSError, urllib.error.URLError):
                        time.sleep(1)
                sample_case(args, manifest, case, url)
            finally:
                if process.poll() is None:
                    process.terminate()
                try:
                    code = process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    process.kill()
                    code = process.wait()
                write_json(out / "exit_status.json", dict(exit_code=code))
            if code:
                raise RuntimeError(f"Service shutdown failed: {out}/service.log")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "client"):
        sub = commands.add_parser(name)
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--timeout", type=float, default=1800)
        sub.add_argument("--dry-run", action="store_true")
        if name == "run":
            sub.add_argument("--gpu", default="0")
            sub.add_argument("--port", type=int, default=18600)
            sub.add_argument("--load-timeout", type=float, default=600)
        else:
            sub.add_argument("--baseline-url", required=True)
            sub.add_argument("--horizonkv-url", required=True)
    args = parser.parse_args()
    if args.timeout <= 0 or (args.command == "run" and args.load_timeout <= 0):
        parser.error("Timeouts must be positive")
    manifest = prepare(args)
    if not args.dry_run:
        if args.command == "run":
            run(args, manifest)
        else:
            for case, url in zip(CASES, (args.baseline_url, args.horizonkv_url)):
                sample_case(args, manifest, case, url)
    print(f"{'PLAN' if args.dry_run else 'COMPLETE'}: {args.output / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
