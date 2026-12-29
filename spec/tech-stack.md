# 技术栈调研与选型决策

调研核验日期为 2026-12-28。决策以两人维护、Windows 单机、8GB 显存、四类可训练样本、断开摄像头可复现和本地反馈为前提。M0 指当前可运行的工程骨架，目标方案的量化判据见 [RPD](rpd.md)。

## 1. 总体方案比较

| 方案 | 能回答的问题 | 开发、经济与资源成本 | 隐私、环境与复现 | 决策 |
| --- | --- | --- | --- | --- |
| A 单目二维骨架 + 区域规则 | 倒地、弯腰和区域停留，框尺度可作近距代理 | 利用现有摄像头，训练时只缓存骨架，计算支路少 | 本地提取，每个机位需重画区域，已有 MP4 可重放 | 作为 E2 基线和深度失效时的降级路径 |
| B 单目骨架 + 自训时序头 + 相对深度 | A 的能力及独立近距提醒，可研究深度与滞回的收益 | 利用现有硬件，增加深度推理、锚点采样、许可核对与多支路测试工时 | RGB 本机处理、触发才抓拍。降低输入尺寸和抽帧率可调算力，须实测能耗与漏报 | **采用**，覆盖多协议闭环、外部模型和定制训练 |
| C 专用 RGB-D 或双目设备 | 通过额外传感器提供设备量程内的几何信息 | 另购硬件、安装与同步标定，需维护驱动和额外通道 | 同步深度录像可复现，历史普通 MP4 缺少深度通道。额外设备带来耗电与更新成本 | 保留为后续硬件对照 |

第 3 章按相同场景比较场地布置、可解释性、授权、工时、设备购置、离线复现和能耗。已有硬件按增量成本核算，采购价来自真实询价。电量取整机平均瓦数 × 小时数 / 1000，电费再乘当地单价。只有显卡读数时单列 GPU 能耗。

## 2. 工程组件与版本

| 边界 | 所选方案 | 比较依据 |
| --- | --- | --- |
| 采集与流媒体 | 宿主 FFmpeg，MediaMTX 1.23.0，RTSP/TCP | 统一 MP4 和 DirectShow 输入，保留一路发布、多路读取。对比进程内读摄像头，视觉重启与 VLC 监看可独立。RTMP 转接会额外引入转换环节 |
| 事件 | Eclipse Mosquitto 2.1.4，Paho MQTT 2.2.0，3.1.1/QoS 1 | 单机只需按设备发布订阅。对比 HTTP 直发，可独立观察及重连。EMQX 的额外管理组件对单机实验贡献有限 |
| 控制 | Python 3.12.16，FastAPI 0.125.0、Pydantic 2.14.4、Uvicorn 0.36.1、HTTPX 0.28.1 | 数据校验、OpenAPI、WS 与异步反馈共用进程。相较拆分 Flask 与独立推送进程，省去进程间状态同步 |
| 存储 | Python 内置 SQLite 3.46.1，WAL + 命名卷 | 低频事件、单写服务，备份成本低。PostgreSQL 在多写者和远程访问场景再评估 |
| Web | Nginx 1.30.9，React 19 + TypeScript + Vite 8 + Tailwind CSS 4 + shadcn/ui，Biome lint/format | 组件化实现配置、列表、提醒和响应式布局，同源代理可离线演示；构建产物由 Nginx 托管。Biome 与 CI/pre-commit 统一前端规范 |
| 反馈 | HTTP 状态适配器，目标为宿主机本地中文 TTS + 二维虚拟形象 | 与控制进程隔离，受理结果可测。对比云 TTS，省去网络依赖和发送敏感文本。对比实时三维渲染，有利于控制显存竞争 |

镜像及基础镜像以 digest 固定，Python 直接依赖在各服务 `requirements.txt` 固定。表中组件为本次构建读取的版本，发布时还需导出全部传递依赖和镜像归档清单。文件推流实测环境为 Windows FFmpeg 9.0。[Compose 网络](https://docs.docker.com/compose/how-tos/networking/) · [FFmpeg](https://ffmpeg.org/ffmpeg-all.html) · [MediaMTX 安装](https://mediamtx.org/docs/kickoff/install) · [Mosquitto 镜像](https://hub.docker.com/_/eclipse-mosquitto)

- MediaMTX 选择 `1-ffmpeg` 变体，提供健康检查所需 shell 与 wget。控制 API 9997 仅在容器内探测。宿主端走回环映射，服务间按名称访问。[镜像构建定义](https://github.com/bluenviron/mediamtx/blob/main/scripts/dockerhub.mk) · [RTSP 协议](https://ffmpeg.org/ffmpeg-protocols.html#rtsp)
- Paho 使用回调 API v2，重连后在 on_connect 重新订阅。接收线程先提交数据库，再将广播和播报交给事件循环。QoS 1 允许重投，唯一键约束落库，需对账派发结果。[Paho 迁移说明](https://eclipse.dev/paho/files/paho.mqtt.python/html/migrations.html) · [MQTT 3.1.1 规范](https://docs.oasis-open.org/mqtt/mqtt/v3.1.1/os/mqtt-v3.1.1-os.html)
- WS 连接由单个 Uvicorn 进程管理，刷新和重连通过 HTTP 补查历史。SQLite WAL、SHM 和主文件同卷。Nginx 显式转发 Upgrade 和 Connection。[FastAPI WebSocket](https://fastapi.tiangolo.com/advanced/websockets/) · [SQLite WAL](https://www.sqlite.org/wal.html) · [Nginx 反代](https://nginx.org/en/docs/http/websocket.html)
- 播报 M4 拟用 Windows 本地语音引擎，枚举已安装中文语音，依据播放开始和完成信号驱动自制或获授权的三态二维动作。无合适音色时可用本地授权录音覆盖固定提示词。验证应包含真实发声及可见动作。[Microsoft SpeechSynthesizer](https://learn.microsoft.com/en-us/dotnet/api/system.speech.synthesis.speechsynthesizer)

## 3. 视觉路线与数据

### 3.1 骨架和定制分类

选 MediaPipe Pose Landmarker Lite 的单人 VIDEO 模式。33 个关键点能提供髋、肩、踝与可见度。将归一化横纵坐标还原为像素再消除平移和尺度，保留可见度，另留原图足点及有效位，避免归一化抹去禁区位置。视频帧以递增毫秒时间输入。多人目标与跨视角关联留作独立课题。[MediaPipe 任务文档](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python) · [Lite 模型卡](https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Lite) · [Linux 轮包](https://pypi.org/project/mediapipe/0.10.35/)

以 PyTorch 1D-CNN 为主方案，展平窗口的 MLP 为对照。Conv1d 沿时间共享权重，可利用连续动作信息。相比整段 RGB 视频网络，缓存的输入为 `102×16` 个 FP32 数，单窗口裸特征 6528 字节。类别、步长、阈值及导出校验见 RPD 第 8 节。[Conv1d 输入约定](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv1d.html) · [PyTorch ONNX 导出](https://docs.pytorch.org/docs/stable/onnx.html)

UR Fall 有 30 段跌倒、40 段日常活动，仅 camera 0 在两类均有，选其 RGB 以降低视角泄漏。按同步索引对齐标签，增补授权的实验室弯腰、蹲下、禁区停留和主动躺卧。校方许可 CC BY-NC-SA 4.0，使用时引用指定论文，遵守非商业及相同方式共享要求。自录素材单独留存授权和归属记录。[校方数据与引用说明](https://fenix.ur.edu.pl/mkepski/ds/uf.html)

### 3.2 相对深度

Depth Anything V2 Small 的上游权重采用 Apache-2.0。MiDaS 轻量版可作备用，切换需重做预处理核对、标定和实验。选 Small 的依据为许可、动态导出可获得性与实测输入可运行。算法性能比较需用同一批现场数据。[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) · [MiDaS](https://github.com/isl-org/MiDaS)

上游参考实现默认 `input_size=518`、保留宽高比并按 14 对齐。社区导出的静态图为 opset 18、518×518，动态相对深度图为 opset 17，H 和 W 分别被 14 整除。原设想的 256×384 不满足该图约束，故采用 252×448 和 378×672 两档。归一化后输入 NCHW，输出相对量经本机位标定再用双阈值。[上游预处理实现](https://github.com/DepthAnything/Depth-Anything-V2/blob/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf/depth_anything_v2/dpt.py) · [社区导出规格](https://github.com/fabio-sim/Depth-Anything-ONNX/releases/tag/v2.0.0) · [导出代码许可](https://github.com/fabio-sim/Depth-Anything-ONNX/blob/v2.0.0/LICENSE)

### 3.3 GPU 兼容与降级

Windows Docker Desktop 使用 WSL2。Compose 覆盖文件只为视觉容器申请 1 块 NVIDIA GPU。本机已从容器内读取 RTX 5060 Laptop、8151 MiB、驱动 621.47。该验证仅覆盖设备透传。[Windows GPU](https://docs.docker.com/desktop/features/gpu/) · [Compose GPU](https://docs.docker.com/compose/how-tos/gpu-support/) · [NVIDIA 架构与工具链](https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html)

M2 优先评估 Python 3.12、`onnxruntime-gpu==1.26.0`、CUDA 12.8 与 cuDNN 9.x，训练环境单独安装匹配驱动的 PyTorch。ORT 1.27 起 PyPI GPU 默认 CUDA 13，升级需同步核对运行库。CPU 和 GPU 环境各选一种 ORT 包。实际验收加载两张 ONNX 图，记录会话 provider、算子分配、延迟和显存。显存紧张时先降低抽帧与分辨率，再测试 CPU 路径。[ORT CUDA 兼容矩阵](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) · [ORT 运行接口](https://onnxruntime.ai/docs/api/python/api_summary.html)

## 4. 选型实测边界

以下记录来自本机初始化阶段。素材以合成视频和空白张量为主，真实场景评价按 RPD 第 14 节执行。

| 项目 | 实际观察 | 尚需验证 |
| --- | --- | --- |
| 姿态任务文件 | 宿主 MediaPipe 0.10.35 CPU 加载成功，3 帧 480×270 空白视频采样均无目标 | 实拍关键点、四类训练、模型导出 |
| 深度动态 ONNX | 宿主 ORT 运行模块 1.24.4 CPU，零张量 `[1,3,252,448]`、`[1,3,378,672]` 分别得到同高宽的有限深度图 | 机位标定、GPU 性能、真实误差 |
| RTSP | 循环 H.264 MP4，两路 ffprobe 并行以 TCP 读到 480×270 | 摄像头、VLC 与真实视觉持续并读 |
| 控制闭环 | Chrome、Nginx、Mosquitto、API、SQLite、WS 和适配器完成模拟告警、重复投递、撤防、确认、容器重启及反馈中断恢复 | 真实触发帧、抓拍归档、语音动画、30 分钟负载 |

两份预训练文件以字节流校验，摘要和长度已写入[模型清单](model-manifest.yaml)。自训权重和现场标定在 M2 生成后登记。
