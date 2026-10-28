# HorizonKV video generation in FlagScale

FlagScale runs the distilled **Wan2.1-14B autoregressive** model with HorizonKV
through its diffusion inference engine. HorizonKV uses frame retrieval, compacted
RoPE, RASA and OAE to accelerate generation with a bounded GPU KV cache. The
AR+Diffusion pipeline is retained only as an efficiency baseline.

Install dependencies with Python 3.10 and CUDA toolkit 12.4 (`nvcc` on PATH):

```bash
bash examples/horizonkv/setup_env.sh
```

Download the [Krea 14B checkpoint](https://huggingface.co/krea/krea-realtime-video)
to the directory used by the default config (run from the FlagScale root):

```bash
.venvs/horizonkv-worker/bin/python -m huggingface_hub.cli.hf download krea/krea-realtime-video \
  krea-realtime-video-14b.safetensors \
  --local-dir models/horizonkv/checkpoints/krea
```

The VAE, T5 and tokenizer are also required. Download only these shared assets
from Wan2.1; the 1.3B DiT weights are unnecessary:

```bash
.venvs/horizonkv-worker/bin/python -m huggingface_hub.cli.hf download Wan-AI/Wan2.1-T2V-1.3B \
  --include 'Wan2.1_VAE.pth' 'models_t5_umt5-xxl-enc-bf16.pth' 'google/umt5-xxl/*' \
  --local-dir models/horizonkv/wan_models/Wan2.1-T2V-1.3B
```

Run HorizonKV from the FlagScale root:

```bash
.venvs/horizonkv-worker/bin/flagscale run -p examples/horizonkv/conf -n inference -a test
```

To compare HorizonKV with the AR+Diffusion baseline:

```bash
RUN_ID=xl0001 bash examples/horizonkv/tests/run_efficiency_comparison.sh
```

This runs the HZK_XL0001 HTTP client test: concurrency one, 10-second videos,
three measured requests per case and three rounds. First-frame latency means the
complete MP4 is received, saved and available for the user to open; it uses the
same completion event as end-to-end latency. The client checks MP4 metadata
without decoding or extracting frames. Both Krea pipelines use
the same FP16 streaming VAE decoder; the baseline uses six history latent frames.
See [the test instructions](tests/README.md) for a separate client and all three test cases.

For the third-party HZK_GN0001 correctness case, start either pipeline as an
independent HTTP service, or collect both sets of videos, logs and sampled frames:

```bash
RUN_ID=gn0001 bash examples/horizonkv/tests/run_correctness.sh
```

See [the test instructions](tests/README.md) for separate service
commands, log locations and the differences between the two implementations.
