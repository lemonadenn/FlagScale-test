# HorizonKV 测试说明

本文统一说明第三方方案 `horizonkv_test.docx` 的三个用例。环境和权重准备见
[HorizonKV 示例说明](../README.md)。以下命令均从 FlagScale 仓库根目录执行。

| 用例 | 测试目标 | 运行入口 |
| --- | --- | --- |
| HZK_GN0001 | 正确性、视频完整性、KV 与稀疏注意力行为 | `run_correctness.sh` |
| HZK_XL0001 | 客户端单请求延迟 | `run_efficiency_comparison.sh` |
| HZK_XL0002 | 固定并发下的服务吞吐 | `run_http_throughput.sh` |


## 共同配置与准备

测试服务通过 FlagScale `InferenceEngine` 加载 `ARDiffusionPipeline` 或
`HorizonKVPipeline`。每个实例为一个常驻进程、一份权重、batch=1，提供
`GET /health` 与 `POST /generate`；生成接口返回完整 MP4。

两边固定相同的 DiT、T5、VAE 权重、分辨率和去噪 timesteps。默认输出为
10 秒、832×480、24 fps、240 帧；使用 `http_throughput.py` 中的红狐狸草地
prompt。正确性和延迟用例固定 seed=42；吞吐用例使用相同的 seed 序列。

- 原生基线统一使用 **6 个历史 latent frames + 3 个当前 latent frames**，KV 总容量为 9。
- 两边共用 **FP16 streaming VAE 解码器**，每 3 个 latent 解码一块，统一裁掉开头
  3 个像素帧。基线额外保留算法所需的上下文边界 VAE 重编码。
- HorizonKV 使用 CPU 历史 KV、稀疏检索及每头默认 15 帧的 GPU cache。
  两边的上下文和 KV 管理算法仍有差异，须在配置差异清单中说明。

运行前确认 GPU 空闲、权重存在、输出目录未被使用。脚本不覆盖已有运行目录，
重复运行须更换 `RUN_ID`。常用设置如下：

| 设置 | 用途 |
| --- | --- |
| `HORIZONKV_GPU` | 正确性、延迟用例使用的 GPU，默认 0 |
| `GPUS` | 吞吐副本的 GPU 列表，默认 `0,1,2,3,4,5,6,7` |
| `PORT` | 起始服务端口，默认 18600 |
| `PYTHON_BIN` | 指定 Python；默认 `.venvs/horizonkv-worker/bin/python` |
| `HORIZONKV_ASSETS`、`KREA_CHECKPOINT` | 共享资产目录、DiT checkpoint 路径 |
| `CONTAINER_IMAGE_ID` | 正确性、延迟报告记录的镜像 ID |
| `GPU_CLOCK_POLICY`、`NTP_STATUS` | 延迟报告记录的现场时钟策略与对时状态 |

正确性与延迟入口还支持通过 `HORIZONKV_ENV` 指定虚拟环境。吞吐入口使用自定义
环境时显式传入 `PYTHON_BIN`。服务启动后不要更改资产和模型配置。

## HZK_GN0001：正确性与 KV 行为

### 一键运行

```bash
RUN_ID=gn0001 HORIZONKV_GPU=0 \
  bash examples/horizonkv/tests/run_correctness.sh
```

脚本依次启动 baseline → 固定请求与校验 → 关闭并记录退出码 → 启动 HorizonKV
→ 同一请求与校验 → 关闭。启动超时默认 600 秒，请求超时默认 1800 秒，支持
`--load-timeout` 和 `--timeout` 调整。

正确性客户端逐帧解码视频，并保存第 0、12、…、228 帧：每秒 2 张，共 20 张 PNG。
此步骤专用于正确性检查，延迟用例不执行解码或抽帧。

### 分别启动与请求

终端 A 启动 baseline 常驻服务：

```bash
RUN_ID=manual_gn0001 HORIZONKV_GPU=0 PORT=18600 \
  bash examples/horizonkv/tests/run_pipeline_service.sh ar_diffusion_baseline
```

终端 B 检查就绪并请求：

```bash
curl --fail http://127.0.0.1:18600/health
.venvs/horizonkv-worker/bin/python examples/horizonkv/tests/correctness.py request \
  --url http://127.0.0.1:18600 \
  --output benchmarks/correctness/manual_gn0001/ar_diffusion_baseline
```

在终端 A 按 Ctrl+C，确认 `SERVICE_STOP` 后，将服务命令的 case 改为 `horizonkv`
启动另一套服务，再将客户端输出目录改为 `benchmarks/correctness/manual_gn0001/horizonkv`
发送相同请求。服务不会在请求结束后退出，可重复使用；重复请求应指定新的客户端目录。

`CASE_ROOT` 可指定单个服务的日志目录。手动导出两边配置和差异：

```bash
.venvs/horizonkv-worker/bin/python examples/horizonkv/tests/correctness.py prepare \
  --output benchmarks/correctness/manual_gn0001
```

### 日志核查与判定

| 日志事件 | 内容与统计范围 |
| --- | --- |
| `SERVICE_START` / `SERVICE_READY` / `SERVICE_STOP` | 加载、就绪、资源释放及退出 |
| `REQUEST_START` / `REQUEST_COMPLETE` | prompt、seed、HTTP 状态及输出规格 |
| `KV_SUMMARY` | 实际缓存容量、去噪步数、历史重算次数等元数据 |
| `KV_WINDOW` | 每个 block 完成 clean KV 提交后，第 0 层各 head 的保留、加载和淘汰；含 head 0 的帧 ID |
| `KV_TRACE_SUMMARY` | 稀疏 CUDA 后端实际调用/成功次数、快照数及净淘汰数 |

`KV_WINDOW` 是相邻快照的净变化，不是所有层的统计，也不是总传输量。
GPU cache 的 15 帧容量与检索窗口 `window=180` 不同：10 秒请求生成 63 个 latent，
会发生 GPU 槽位淘汰，但不会触发 180 帧检索窗口截断。历史 KV 保存在 CPU 并按需回传，
HorizonKV 的 `historical_recompute_forwards=0`；baseline 通常记录 20 次历史重算。
不能把这些日志解释成 HorizonKV 执行了历史重算或已经触发检索窗口截断。

正确性诊断会增加 GPU 同步，不能用其耗时判断性能。延迟和吞吐入口默认关闭诊断。
新版正确性方案已取消显存曲线步骤。

自动校验证明输出规格和可解码性。黑帧、花屏、跳变、主体及语义一致性仍需 3 名
测试人员分别观看视频与抽检图，并填写 `visual_review.csv`。

### 输出

```text
benchmarks/correctness/<RUN_ID>/
  spec.json / request.json
  ar_diffusion_baseline.yaml / horizonkv.yaml / config_diff.json
  environment.json / nvidia-smi.txt / weights_sha256.json
  git-head.txt / git-status.txt / summary.json / visual_review.csv
  <case>/
    service.log / gpu0.yaml / gpu0.runtime.json
    health.json / exit_status.json
    request.json / output.mp4 / validation.json / samples/*.png
  horizonkv/kv_events.jsonl / kv_trace_summary.json
```

`gpu0` 随所选 GPU 编号变化。日志包括模型加载 stdout/stderr 和异常；退出码来自
实际服务进程。`config_diff.json` 保留实现差异，不声称只改变了一个 HorizonKV 开关。

## HZK_XL0001：客户端单请求延迟

### 运行

按第三方方案的采样数量运行：

```bash
RUN_ID=xl0001 HORIZONKV_GPU=0 \
  bash examples/horizonkv/tests/run_efficiency_comparison.sh
```

默认按 baseline → HorizonKV 成对交替，共 3 轮；每次切换均释放旧模型并重新加载。
每轮 baseline 预热 1 条、HorizonKV 预热 3 条，每边串行测 3 条正式请求。预热与模型
加载不计入统计，启动超时 600 秒，请求超时 1800 秒，无自动重试，失败即停止。

如果需要两边各 **1 条预热 + 3 条正式请求，只做 1 轮**：

```bash
RUN_ID=latency_warm1_measure3 HORIZONKV_GPU=0 \
  bash examples/horizonkv/tests/run_efficiency_comparison.sh \
  --rounds 1 --requests 3 --baseline-warmup 1 --horizonkv-warmup 1
```

`ROUNDS`、`MEASURE_RUNS`、`BASELINE_WARMUP_RUNS`、`HORIZONKV_WARMUP_RUNS` 和
`DURATION_SECONDS` 也可调整运行规模。`DRY_RUN=1` 仅导出配置和规格，不加载模型。
改变采样条件后，报告会如实标记是否满足完整方案。

### 首帧和端到端定义

**首帧时延定义为：请求发出，到完整视频接收并保存好、用户可以打开观看的时间。**
服务完成生成及 MP4 编码后通过 `POST /generate` 返回完整文件。

客户端在发送前记录 `t_start_unix`，按 `Content-Length` 收齐 MP4、写入并关闭文件后，
同时记录 `video_available_unix`、`first_frame_arrival_unix` 和 `t_end_unix`。
`video_available_ms`、`first_frame_ms` 和 `latency_ms` 使用同一次单调时钟结束采样，
在当前完整文件交付流程中相等。时间包含推理、VAE、MP4 编码、HTTP 传输和落盘；
不包含加载、预热和计时后的元数据检查。没有启动播放器测量屏幕实际渲染时刻。

延迟客户端不生成预览 PNG、不抽帧、不逐帧解码，只用 PyAV 读取视频流头信息，
核对帧数、分辨率和帧率，保存 `video_metadata.json`。元数据校验不代表完整解码
或画面质量检查。`spec.json` 的 `timing_schema_version=2` 和
`first_frame_definition=complete_mp4_saved_and_available_to_open` 标识当前定义。

### 独立客户端

服务端启动不带正确性诊断的实例；远端访问时增加 `HOST=0.0.0.0`：

```bash
CASE_ROOT=benchmarks/manual_latency/baseline PORT=18600 \
  bash examples/horizonkv/tests/run_pipeline_service.sh ar_diffusion_baseline --performance
```

客户端执行：

```bash
.venvs/horizonkv-worker/bin/python examples/horizonkv/tests/http_latency.py client \
  --case ar_diffusion_baseline --url http://SERVER:18600 \
  --warmup 1 --requests 3 --output benchmarks/manual_latency/client_baseline
```

测试另一条路径时，停止 baseline，启动 `horizonkv` 服务，并同步更改客户端的
`--case` 和输出目录。独立客户端不负责自动切换服务或计算两边对照报告。

### 统计与输出

每轮使用正式请求的算术均值，计算 `R_T = (1 - T_hzkv / T_base) × 100%`。
每轮要求 R_T ≥ 10%，HorizonKV 平均首帧不高于 baseline；三轮 R_T 极差 ≤ 5 个
百分点，以三轮算术平均值汇总。极差超标时标记需排查环境并追加 2 轮，保留原始数据。

```text
benchmarks/http_latency/<RUN_ID>/
  spec.json / environment.json / weights_sha256.json / nvidia-smi.txt
  git-head.txt / git-status.txt / <case>.yaml / aggregate.json
  round<N>/comparison.json
  round<N>/<case>/
    service.log / gpu0.yaml / gpu0.runtime.json / exit_status.json
    client/health.json / client/summary.json
    client/{warmup,measured}/request<N>/
      request.json / request_0000.mp4 / video_metadata.json
```

## HZK_XL0002：服务吞吐

### 运行

按第三方方案运行并发 8、每组 32 请求、共 3 轮：

```bash
REQUESTS=32 ROUNDS=3 RUN_ID=xl0002 \
  bash examples/horizonkv/tests/run_http_throughput.sh
```

预验证可使用 `REQUESTS=24 ROUNDS=1`。包装脚本默认 `ROUNDS=1`，完整测试须显式设为 3。
常用参数为 `GPUS`、`REQUESTS`、`ROUNDS`、`WARMUP_SECONDS`、`TIMEOUT_SECONDS`、
`DURATION_SECONDS` 和 `PORT`。默认预热至少 60 秒，请求超时 1800 秒，无自动重试。
正式现场超时应至少为实测单请求均值的 3 倍。

### 并发和计时

每张 GPU 一个独立模型副本，客户端每个副本保持一个在途 HTTP 请求，完整接收并
写盘后立即提交下一条。因此 8 张卡对应并发 8、batch=1，属于数据并行副本。
每个实例串行处理请求，避免有状态 KV/VAE 的请求串扰。

预热持续发请求至少 60 秒，并等待在途请求结束。如果单条请求超过 60 秒，则
完成一波 8 请求后开始正式计数。每轮 baseline 完成后释放所有副本，再加载 HorizonKV，
两边副本数、输出规格、prompt、seed 序列、编码方式与 CPU 线程设置相同。

计时包含推理、VAE、MP4 编码、HTTP 传输和客户端落盘，不含加载、预热和事后
视频解码检查。吞吐客户端保留逐视频解码校验，不导出抽帧图片。

### 统计与输出

- 请求吞吐 `Q = 成功请求数 / 正式阶段墙钟秒数 × 60`，单位 req/min。
- 帧吞吐 = 成功输出帧数 / 同一段墙钟秒数，单位 frames/s。
- 提升率 `R_Q = (Q_hzkv / Q_base - 1) × 100%`。
- 每轮 R_Q ≥ 20%，P90 延迟上升不超过 30%，失败率不超过 1%；共做 3 轮取均值。

预验证遇到请求失败立即停止并保留记录。单请求延迟倒数不能代替固定并发下的
完成任务数统计。旧 `run_service_throughput.sh` 是串行推理且依赖缺失脚本，不作为本用例入口。

结果位于 `benchmarks/http_throughput/<RUN_ID>/`，含各轮配置、服务日志、运行时
KV 元数据、请求提交/完成时间、HTTP 状态、MP4、解码检查、req/min、frames/s、
P50/P90、每轮 `comparison.json` 及最终 `aggregate.json`。

## 固定 prompt / seed 的生成质量采样

质量采样复用上述两套 pipeline 和共享权重，固定 5 个英文 prompt、3 个 seed
（`42`、`123`、`2026`），每套 pipeline 生成 15 个视频，共 30 个。
每条视频为 **10 秒、832×480、24 fps、240 帧**，不抽帧、不生成预览图。

| Prompt ID | 场景 | 主要观察内容 |
| --- | --- | --- |
| `p01_fox_meadow` | 狐狸在草地行走 | 毛发、主体外观和运动连续性 |
| `p02_person_walking` | 人物行走并转头 | 人脸、肢体、衣着一致性 |
| `p03_city_camera` | 雨夜街道向前运镜 | 空间结构、透视和运镜稳定性 |
| `p04_water_pouring` | 向玻璃杯倒水 | 手部、流体、透明材质和物体交互 |
| `p05_dogs_playing` | 两只不同毛色的狗追逐 | 多主体运动、遮挡和身份一致性 |

完整 prompt 固定在 `quality_sampling.py` 中，并写入输出的 `manifest.json`。
脚本不更改模型采样配置，按 pipeline → prompt → seed 的固定顺序执行，
不额外发送预热请求，不把本任务耗时用作性能测试结果。
相同 seed 用于配对比较，不代表两套算法的初始噪声逐元素相同。

### 本机一键采样

```bash
RUN_ID=quality_5x3 HORIZONKV_GPU=0 \
  bash examples/horizonkv/tests/run_quality_sampling.sh
```

脚本先在指定单卡上启动 baseline，完成 15 个视频后释放服务，再启动 HorizonKV
完成相同的 15 个请求。使用 `PYTHON_BIN`、`HORIZONKV_ENV`、`HORIZONKV_ASSETS`、
`KREA_CHECKPOINT` 设置环境和权重，与其他测试入口一致。`PORT` 默认 18600。
完整采样耗时较长；只生成采样计划和对比页面、不加载模型时使用：

```bash
DRY_RUN=1 RUN_ID=quality_plan \
  bash examples/horizonkv/tests/run_quality_sampling.sh
```

输出目录默认 `benchmarks/quality_sampling/<RUN_ID>/`，也可通过 `OUTPUT_ROOT` 指定。
已有目录会被拒绝；请求失败立即停止，保留已完成视频、失败信息和服务日志，
不自动重试或覆盖。重新运行时更换 `RUN_ID`。

### 连接已有服务

服务端通过 `run_pipeline_service.sh <case> --performance` 启动，每套服务固定
10 秒输出；两套服务需要分别使用不同端口或不同机器。客户端可在互联机器执行：

```bash
python examples/horizonkv/tests/quality_sampling.py client \
  --baseline-url http://BASELINE_SERVER:18600 \
  --horizonkv-url http://HORIZONKV_SERVER:18601 \
  --output benchmarks/quality_sampling/remote_5x3
```

跨机器访问时服务端需设置 `HOST=0.0.0.0`，并保证端口可达。
客户端需要 Python 和 PyAV（`av==13.1.0`），不需要 GPU 或模型权重。

### 可视化查看

采样完成后直接用浏览器打开输出目录中的 `index.html`。页面按 prompt 和 seed
排列 15 组对比，每组左侧 baseline、右侧 HorizonKV，支持从头播放两边及暂停两边。
浏览器播放不保证逐帧同步，可使用各视频控件单独查看。
打开页面时需保留两套 pipeline 的子目录及视频相对位置。

- `ar_diffusion_baseline/`、`horizonkv/`：各 15 个 MP4，例如 `p01_fox_meadow_seed42.mp4`。
- `manifest.json`：完整 prompt、seed、输出规格、逐视频状态与失败原因。
- `visual_review.csv`：15 组配对的人工评审表，可填写偏好、语义匹配、时序一致性、运动与伪影。
- 本机一键模式还保留服务配置、运行时元数据、日志及服务退出码。

视频下载后只检查 MP4 头部规格，不执行逐帧质量判定。生成质量由人工观看评审，
本脚本不计算 VBench 分数。默认输出位于已忽略的 `benchmarks/`，不加入 Git。

## 验收条件、历史记录与 Git 管理

脚本保留 `formal_acceptance=false`。自动阈值通过不代表完成正式验收：还需确认
配置实现差异、正确性人工评审和用例中的历史重算措辞。正式性能现场还需记录
镜像、权重哈希、GPU 时钟/功耗策略、NTP 和温度；脚本不自动锁频。

本机吞吐客户端连接本机多个端口，未验证第三方要求的独立客户端和 25GbE 网络。
该服务是 FlagScale diffusion 测试服务，不是 vLLM serving 后端的功能集成。

历史证据可能使用 BF16 原生 VAE，或将首帧定义为生成中的预览 PNG 到达时间。
当前为共用 FP16 streaming 解码器、完整 MP4 可打开时延。比较历史结果前须核对
实现、采样数量和计时定义，旧日志和哈希保持原样，不能充作当前实现的实测证据。

仅跟踪测试源码和说明文档。`benchmarks/`、日志、`correctness_evidence/`、
`latency_evidence/`、生成视频和抽帧图片由 `.gitignore` 排除，保存在本机，不加入仓库。
