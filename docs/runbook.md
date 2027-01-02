# 本机运行与复核手册

以下命令默认在仓库根目录的 Git Bash 执行。Windows PowerShell 的等价写法见第 2 节。准备 Docker Desktop 的 WSL2 Linux 引擎和支持 `up --wait` 的 Compose。检查与推流脚本只用 Python 标准库，建议 Python 3.12 或 3.13。视频测试另需 PATH 中的 FFmpeg、ffprobe 和可选的 VLC。

## 1. 启动

首次构建需要获取基础镜像和 Python 包。仓库已有默认值。新机器可按 [.env.example](../.env.example) 创建本地 `.env`，已有配置按需编辑。8080 冲突时写入 `WEB_PORT=18080`，子网冲突时可用 `GUARD_PREFIX=172.28.42` 生成 `172.28.42.0/24`，先确认拟用网段空闲。

~~~bash
docker compose config --quiet
docker compose up -d --build --wait
docker compose ps
docker compose port web-console 80
python scripts/smoke_test.py
python -m unittest discover -s tests -p "test_*.py" -v
~~~

预期六个容器 healthy。按 `docker compose port` 打印的地址访问控制台，例如 [本机 18080](http://127.0.0.1:18080) 或 [模板默认 8080](http://127.0.0.1:8080)。`/api/health` 中 `mqtt_connected=true`。视觉探针返回 `bootstrap-stub`，处理帧数为 0。仅模拟联调时无需下载模型。并行项目必须同时设置 RTSP_HOST_PORT、MQTT_HOST_PORT、CONTROL_API_HOST_PORT、VISION_HOST_PORT、WEB_PORT 和 GUARD_PREFIX。

## 2. 验证告警和反馈

打开控制台后，在已布防的本地测试环境执行下列命令。`--publish` 将同一模拟倒地事件以 QoS 1 发送两次，留下一条带 `smoke-` 设备前缀的真实数据库记录，并触发一次反馈。脚本从 Compose 获取 Web 端口，调用 Broker 镜像中的命令行客户端。

~~~bash
python scripts/smoke_test.py --publish
python scripts/run_benchmark.py --name smoke --stage M0 --repeat 3 -- python scripts/smoke_test.py
docker compose exec -T control-api python -c 'from urllib.request import urlopen; print(urlopen("http://feedback-service:9000/api/feedback/state").read().decode())'
~~~

核对同一 `event_id`、HIGH 提醒和适配器 ALERT。点击确认，重启控制服务再刷新，确认记录仍为已处理。撤防后脚本会主动退出。要验证消费者端撤防拦截，可在撤防时通过 Broker 重投[事件示例](api.md)，将示例版本替换为最新值，再检查没有新增记录。

若需要隔离实验数据，保留当前项目运行并在新的 PowerShell 终端设置独立项目名、全部宿主端口和 Docker 子网。RTSP、MQTT、控制 API、视觉 API 和 Web 端口都要一起设置，不能只修改 WEB_PORT。启动前确认端口与网段空闲，结束后使用同一组变量执行停止命令。
~~~powershell
$env:COMPOSE_PROJECT_NAME = 'depthops-review'
$env:RTSP_HOST_PORT = '18554'
$env:MQTT_HOST_PORT = '11883'
$env:CONTROL_API_HOST_PORT = '18000'
$env:VISION_HOST_PORT = '18001'
$env:WEB_PORT = '18081'
$env:GUARD_PREFIX = '172.28.43'
Test-NetConnection 127.0.0.1 -Port 18554
Test-NetConnection 127.0.0.1 -Port 11883
Test-NetConnection 127.0.0.1 -Port 18000
Test-NetConnection 127.0.0.1 -Port 18001
Test-NetConnection 127.0.0.1 -Port 18081
docker network ls
docker compose config --quiet
docker compose up -d --build --wait
python scripts/smoke_test.py
docker compose down
Remove-Item Env:COMPOSE_PROJECT_NAME, Env:RTSP_HOST_PORT, Env:MQTT_HOST_PORT, Env:CONTROL_API_HOST_PORT, Env:VISION_HOST_PORT, Env:WEB_PORT, Env:GUARD_PREFIX -ErrorAction SilentlyContinue
~~~

## 3. RTSP 文件回放或摄像头

将授权 MP4 放在 `data/videos/sample.mp4`。在单独的终端选择一种输入，Ctrl+C 停止发布。换源后复用 `live`。`VISION_INPUT_MODE` 用于标注来源，可设为 `file` 或 `camera`。

~~~bash
python scripts/push_video.py --file data/videos/sample.mp4
~~~

Windows 摄像头使用 DirectShow，先列设备，再将示例名称替换为实际名称。FFmpeg 列设备后退出属于正常行为。

~~~bash
ffmpeg -hide_banner -list_devices true -f dshow -i dummy
python scripts/push_video.py --camera "Integrated Camera"
~~~

另开终端检查 H.264 视频。默认项目让 VLC 打开 `rtsp://127.0.0.1:8554/live` 并启用 RTSP over TCP。隔离项目使用 RTSP_HOST_PORT 对应的宿主端口，例如 `rtsp://127.0.0.1:18554/live`。容器内订阅者始终使用 `rtsp://media-server:8554/live`。当前测试覆盖推流和分发，M3 才由视觉服务消费流并产生识别事件。

~~~bash
ffprobe -v error -rtsp_transport tcp -show_entries stream=codec_name,width,height -of json rtsp://127.0.0.1:8554/live
docker compose logs --since 2m media-server
~~~

## 4. GPU 和离线复现

宿主 NVIDIA 驱动与 WSL2 GPU 可用后，用相同项目名应用 GPU 覆盖配置，检查运行中容器。

~~~bash
docker compose -f docker-compose.yml -f compose.gpu.yml config --quiet
docker compose -f docker-compose.yml -f compose.gpu.yml up -d --build --wait
docker compose exec -T vision-service nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
~~~

恢复基础配置可重新执行 `docker compose up -d --wait`。GPU 设备可见后，M2 还需安装匹配的 ORT 及运行库、记录实际 provider 和模型性能。模型位置见[准备说明](../models/README.md)。

离线演示前先在线构建同名项目，保留本机镜像，准备本地视频和独立模型包。在缓存完整的机器执行 `docker compose up -d --no-build --pull never --wait`。跨机器时需另行携带对应架构与项目名的镜像归档。模型、镜像和测试录像均独立于源码压缩包。

## 5. 故障排查与停止

| 现象 | 检查和恢复 |
| --- | --- |
| Docker 连接失败 | `docker version` 核对 Server，切换 Docker Desktop 到 Linux 容器并启动 WSL2 引擎 |
| 网络或端口冲突 | 查 `docker compose ps` 和本机占用，按第 1 节修改 `.env`。改网段前先执行 `docker compose down` |
| 配置修改未生效 | `.env` 中的阈值只在首次建库写入。运行中通过控制台或 API 修改，409 时重读配置 |
| 设备列表为空 | 查看视觉模式、主题前缀和心跳。M0 没有生产端，模拟事件只生成告警记录 |
| 无告警 | 核对布防、配置版本、事件 UUID、设备与 topic、`mqtt_connected` 和 `docker compose logs --since 2m control-api` |
| 反馈不可用 | 默认检查 `feedback-service`。真实宿主服务使用 `FEEDBACK_URL=http://host.docker.internal:9000` 并重建控制容器。失败保留告警和反馈日志 |
| RTSP 无法播放 | 检查文件路径、FFmpeg 是否在运行、TCP 传输和 `live` 路径。媒体健康探针可在无人推流时通过 |

~~~bash
docker compose logs --since 2m
docker compose down
~~~

常规停止保留数据库、抓拍和 Broker 命名卷。重启时使用原项目名和相同卷配置。

## 6. 成员 A 数据、训练、标定与视觉运行时流水线

以下命令均在仓库根目录执行。干净检出中的 `models/` 仅有说明文件。MediaPipe 任务文件、Depth Anything V2 权重和本轮四分类 CNN 权重 `pose_temporal_head.onnx` 需按[模型清单](../spec/model-manifest.yaml)从外部或本地产物注入 `models/`。现场标定 JSON 仍缺失，因此默认入口会对深度支路报告 `calibration_missing`，不能把公开 TUM 标定当作现场机位标定。四分类训练使用 OF-Syn、GMDCSA24 和 URFall 的混合公开数据，窗口指标与现场事件验收分开记录。

### 6.1 数据索引与输入清单

数据索引支持校验、按人员或录制分组切分和文件哈希。`split` 会重新校验索引，分组跨越集合时返回非零。

~~~bash
python scripts/dataset.py validate --index data/index.json
python scripts/dataset.py split --index data/index.json --output data/index.split.json --seed 42
python scripts/dataset.py hash data/videos/sample.mp4
~~~

输入清单记录授权、来源、日期、时间段和标签，构建时计算文件大小与 SHA-256，校验时检查字段、日期顺序、重复路径和枚举值。

~~~bash
python scripts/input_manifest.py build --video data/videos/sample.mp4 --output artifacts/<run_id>/inputs/manifest.json --source self_recorded --license CC-BY-NC-SA-4.0 --consent-ref CONSENT-001 --recorded-on 2026-12-29 --delete-by 2027-06-30 --participant-group P01 --recording-id R01 --scene lab --camera cam01 --action normal --expected-alarm-level NONE --start-sec 0 --end-sec 10 --near false
python scripts/input_manifest.py validate --manifest artifacts/<run_id>/inputs/manifest.json
~~~

`push_video.py` 新增 `--once` 只推一次，`--segments` 按 JSON 数组或 `{"segments":[...]}` 顺序逐段推送并在标准输出记录 `segment_start`/`segment_end`。

~~~bash
python scripts/push_video.py --file data/videos/sample.mp4 --once
python scripts/push_video.py --segments artifacts/<run_id>/inputs/segments.json
~~~

### 6.2 特征提取、训练与导出

按上节生成分组索引。每条完整录制独立提取一次，缓存文件以 `recording_id.npz` 命名。以下第一行以录制 ID `sample` 为例。每段标注采用左闭右开时间区间，至少需要 16 个连续有效样本。组装后核对三组四类支持数，再启动训练。CPU 环境可将 `--device cuda` 改为 `--device cpu`。本轮已完成的混合公开数据集包含 OF-Syn、GMDCSA24 和 URFall，窗口与事件级结果分开记录。

~~~bash
python scripts/extract_features.py --video data/videos/sample.mp4 --model models/pose_landmarker_lite.task --output artifacts/<run_id>/features/sample.npz --fps 5 --stride 4 --window 16
python scripts/build_dataset.py --index data/index.split.json --features-dir artifacts/<run_id>/features --output artifacts/<run_id>/features/dataset.npz
python scripts/train_pose.py --dataset artifacts/<run_id>/features/dataset.npz --output-dir artifacts/<run_id>/models/pose --model cnn --epochs 50 --seed 42 --device cuda --export-onnx
~~~

没有真实数据时可运行合成数据 smoke，仅验证训练、早停、指标输出和 ONNX 导出的代码路径，输出目录会写入 `synthetic: true`：

~~~bash
python scripts/train_pose.py --synthetic-smoke --epochs 2 --export-onnx --output-dir artifacts/<run_id>/models/pose
~~~

训练输出 `best.pt`、`history.json`、`metrics.json` 和可选的 `pose.onnx`。导出后脚本在同一批验证窗口比较 PyTorch 与 ORT，要求最大绝对误差 ≤1e-4 且标签一致率 1.0。

本轮训练和消融复现命令如下：

~~~bash
python scripts/prepare_four.py
python scripts/train_pose.py --task pose --dataset artifacts/role-a-four/dataset.npz --output-dir artifacts/role-a-four/cnn --model cnn --balanced --device cuda --export-onnx
python scripts/train_pose.py --task pose --dataset artifacts/role-a-four/dataset.npz --output-dir artifacts/role-a-four/mlp --model mlp --balanced --device cuda --export-onnx
python scripts/ablate_pose.py --directory artifacts/role-a-four --device cuda
~~~

数据集 SHA-256 为 `8d24751422f90145810db15582fe10cf6a85cf3388ce85ad69f5a399ab81beeb`。训练脚本会在 `run.json` 中记录数据摘要，混合来源不会被标记为 synthetic-only。

#### UR Fall 二分类实验

从校方页面获取 camera 0 的 30 段 fall 和 40 段 adl 预览 MP4、对应的 70 份同步 CSV 以及 urfall-cam0-falls.csv 和 urfall-cam0-adls.csv。将 142 个文件按原名放到 artifacts/urfall-5060/raw/。准备 FFmpeg、模型清单指定的 MediaPipe Lite 和支持 CUDA 的 PyTorch。数据按 CC BY-NC-SA 4.0 用于非商业学术实验，引用见第五章。[校方数据页](https://fenix.ur.edu.pl/mkepski/ds/uf.html)

~~~bash
python scripts/prepare_urfall.py --root artifacts/urfall-5060 --fps 10
python scripts/train_pose.py --task urfall --dataset artifacts/urfall-5060/10fps/dataset.npz --output-dir artifacts/urfall-5060/10fps/cnn --model cnn --balanced --device cuda --export-onnx
python scripts/train_pose.py --task urfall --dataset artifacts/urfall-5060/10fps/dataset.npz --output-dir artifacts/urfall-5060/10fps/mlp --model mlp --balanced --device cuda --export-onnx
~~~

复跑 5 FPS 时把采样率改成 5，训练路径同步改为 5fps。各目录保存 split.json、dataset.npz，每种模型独立保存 run.json、训练历史、最佳权重和 ONNX。二分类输出顺序为 non_fall、fall，视觉服务要求四类输入头，请将实验权重保存在独立目录。

#### OmniFall 二分类实验

将 [OmniFall](https://huggingface.co/datasets/simplexsigil2/omnifall/tree/83572a37b9e3081df8c06a56874b1d1f2a19386c) 放到 `artifacts/omnifall/upstream`，保持官方目录结构。OF-Syn 需要 Git LFS 实体文件 `data_files/omnifall-synthetic_av1.tar` 和 FFmpeg 的 AV1 解码器。实拍实验另取 [GMDCSA24](https://doi.org/10.5281/zenodo.12921216)，将含 `Subject 1` 等目录的根路径传给 `--gmdcsa24`。OmniFall README 的 License 部分对标注及划分声明 CC BY-NC-SA 4.0，原视频遵循各自来源的条款。

Windows 下可将已校验的 9,716,480,000 字节归档放在下方 `--archive` 指定的位置，仓库内只保留 LFS 指针。直接使用完整检出的仓库时，省略该选项。归档 SHA-256 为 `c1f7b3beeedf2ffbdb3a3c131da512ceef0d788a93aac93c656b3978a945f13a`。

```bash
python scripts/prepare_omnifall.py --root artifacts/omnifall/upstream --archive artifacts/omnifall/omnifall-synthetic_av1.tar --train-per-class 512 --output artifacts/omnifall/syn.npz
python scripts/train_pose.py --task omnifall --dataset artifacts/omnifall/syn.npz --output-dir artifacts/omnifall/syn-cnn --model cnn --balanced --device cuda --export-onnx
python scripts/prepare_omnifall.py --root artifacts/omnifall/upstream --gmdcsa24 artifacts/omnifall/gmdcsa24 --output artifacts/omnifall/real.npz
python scripts/train_pose.py --task omnifall --dataset artifacts/omnifall/real.npz --output-dir artifacts/omnifall/real-cnn --model cnn --balanced --device cuda --export-onnx
```

OF-Syn 使用官方 random 划分和种子 42，在各集合内按整段是否含 fall 或 fallen 分层抽取，训练每组上限 512 段，验证及测试各 128 段。省略抽样参数可处理全部录像。GMDCSA24 使用官方跨参与者划分。两者均按 5 FPS、连续 16 帧、步长 4 组窗，以最后一帧的左闭右开区间为准，fall 和 fallen 合为正类，排除 other、重叠和缺失标签。NPZ 中的 records 记录每段的划分和窗口目标，空目标表示无可用窗口。二分类 ONNX 仅供离线实验，线上四分类接口另需 bend 和 intrusion 标注。

### 6.3 深度标定

标定脚本接受已测量的锚点样本 JSON，或直接用深度 ONNX 与图片/框清单测量。远、中、近各至少 30 个有效样本，要求 `far < mid < near` 且相邻 IQR 不重叠，否则返回非零。

~~~bash
python scripts/calibrate_depth.py --samples-json artifacts/<run_id>/depth/samples.json --version cam01-20261229 --device-id cam01 --output models/calibration.json
python scripts/calibrate_depth.py --model models/depth_anything_v2_vits_dynamic.onnx --items-json artifacts/<run_id>/depth/items.json --version cam01-20261229 --output models/calibration.json --target-h 252 --target-w 448
~~~

### 6.4 视觉服务启动与环境变量

视觉服务需要 MediaPipe 任务文件、四分类姿态头和运行依赖。缺少任一必需项时，健康接口返回 `bootstrap-stub` 和 `ready=false`。深度权重、标定缺失或机位不匹配时，检查 `degraded_reason`，姿态和禁区判定可以继续运行。用 `/metrics` 核对各模型 provider 和待发、丢弃、发布失败数。MQTT 重试队列在内存中最多保存 100 条，进程重启后清空。

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `DEVICE_ID` | `cam01` | 设备标识，用于 topic 和抓拍路径 |
| `INPUT_MODE` | `file` | 输入来源标识 |
| `TARGET_FPS` | `5` | 采样目标帧率 |
| `RTSP_URL` | `rtsp://media-server:8554/live` | TCP 拉流地址 |
| `CONFIG_URL` | `http://control-api:8000/api/config` | 配置轮询地址，2 秒周期、6 秒过期 |
| `SNAPSHOT_ROOT` | `/data/snapshots` | 抓拍根目录 |
| `MQTT_HOST` / `MQTT_PORT` / `MQTT_EVENT_TOPIC_PREFIX` | `mqtt-broker` / `1883` / `guard` | MQTT 3.1.1、QoS 1 发布 |
| `POSE_LANDMARKER_MODEL` | `/models/pose_landmarker_lite.task` | MediaPipe 姿态任务文件 |
| `POSE_HEAD_MODEL` | `/models/pose_temporal_head.onnx` | 四类时序分类头 |
| `DEPTH_MODEL` | `/models/depth_anything_v2_vits_dynamic.onnx` | 相对深度 ONNX |
| `CALIBRATION_PATH` | `/models/calibration.json` | 标定文件 |
| `POSE_THRESHOLD` | `0.70` | 姿态分类置信门限 |
| `REGION_POLYGON` | 空 | 归一化多边形 JSON，至少 3 个顶点 |
| `MODEL_VERSION` | `pose-head-0.1.0` | 写入事件与心跳的模型版本 |

~~~bash
python -m unittest discover -s tests -p "test_vision_runtime.py" -v
docker compose up -d --build --wait vision-service
curl http://127.0.0.1:8001/health
~~~

### 6.5 模型推理基准

`model_benchmark.py` 使用 ONNX Runtime 预热 2 次后重复计时，默认目标 P95 为姿态 50 ms、深度 500 ms，输出 JSON 含 target、measured、denominator、provider 和状态。

~~~bash
python scripts/model_benchmark.py --model models/pose_temporal_head.onnx --kind pose --runs 20 --output artifacts/<run_id>/benchmarks/pose.json
python scripts/model_benchmark.py --model models/depth_anything_v2_vits_dynamic.onnx --kind depth --runs 20 --output artifacts/<run_id>/benchmarks/depth.json
python scripts/model_benchmark.py --model artifacts/<run_id>/models/pose/pose.onnx --kind pose --runs 10 --output artifacts/<run_id>/benchmarks/pose-synthetic.json
~~~

### 6.6 测试入口

~~~bash
python -m unittest discover -s tests -p "test_*.py" -v
python scripts/run_tests.py --manifest tests/test_manifest.json --run-id role-a-unit-20261229
ruff check .
~~~

测试清单包含既有 `unit-tracelog` 和 A 主责的 9 条单元测试，覆盖特征、深度、状态机、抓拍与配置缓存、数据集、训练导出、标定、输入清单和视觉运行时。`ruff check .` 与 `ruff format --check .` 均已通过。
