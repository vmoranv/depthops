# 运行架构

五个核心服务和一个反馈适配器在同一桥接网络运行。服务间使用 Compose DNS。`GUARD_PREFIX=172.20.0` 生成 `172.20.0.0/24` 及各静态地址。宿主推流和 VLC 使用回环地址，视频链与控制链可独立测试。目标算法及各地址见 [RPD 第 6 节](../spec/rpd.md)。

## 当前联调路径

~~~mermaid
flowchart LR
  MP4[宿主 MP4 或摄像头] -->|FFmpeg · RTSP TCP| M[media-server .10]
  M --> VLC[VLC / ffprobe]
  S[模拟消息脚本] -->|QoS 1| Q[mqtt-broker .11]
  Q --> C[control-api .30]
  C --> DB[(db-data)]
  C -->|HTTP| F[feedback-service .50]
  B[浏览器] <-->|HTTP / WS| W[web-console .40]
  W <-->|同源代理| C
  M -. M3 取流 .-> V[vision-service .20]
  V -. M3 事件和心跳 .-> Q
  C -. M3 配置 .-> V
~~~

宿主映射默认仅限 `127.0.0.1`。RTSP 8554、MQTT 1883、视觉探针 8001、控制 API 8000、控制台默认 8080。MediaMTX API 9997 与反馈 9000 只在容器内网使用。MediaMTX 探针检查路径列表，Mosquitto 探针发布本地健康消息，HTTP 服务各自探活。控制台的连接状态、视频是否可读和模型就绪度需分别核验。

## 事件一致性

~~~mermaid
sequenceDiagram
  participant P as MQTT 发布者
  participant C as control-api
  participant D as SQLite
  participant W as 控制台
  participant F as 反馈播报服务
  P->>C: 通过 Broker 投递 event
  C->>C: 校验设备、格式和等级
  C->>D: 写事务内读取布防、比较版本、按 UUID 插入
  alt 新告警提交
    par 事件通知
      C-->>W: WS alarm
    and 自动反馈
      C->>F: POST /api/feedback
      F-->>C: 受理或超时
      C->>D: 写反馈结果
    end
    W->>C: POST /api/alarms/{id}/ack
    C->>D: 持久化 handled
  else 重复、撤防或版本失效
    C-->>C: 结束本次处理
  end
~~~

`NONE` 观测只推状态，心跳按时间更新设备行。控制 API 单进程管理 WebSocket，Paho 线程将已提交的结果交给事件循环。若提交后进程意外终止，重连可重新查询告警，播报缺口需根据 `feedback_logs` 对账。

## 视觉运行时模块

`vision-service/src/` 已按职责拆分视觉运行时模块，当前作为 M3 实现骨架接入容器：

- `features.py`：33 点关键点归一化与 102 维特征、滑窗堆叠。
- `depth.py`：深度图预处理/还原、ROI 分位数、锚点标定与相对分数映射。
- `state_machine.py`：双阈值、连续计数、WARN→HIGH 升级、解除、冷却、撤防与配置过期清空。
- `config_client.py`：2 秒轮询、6 秒过期的配置缓存与版本采用。
- `snapshot.py`：抓拍路径校验、越界防护与临时文件原子改名。
- `capture.py`：RTSP/TCP 采样、无效帧检查、时间回退标记和 1/2/4/8 秒重连退避。
- `inference.py`：MediaPipe 姿态关键点、ONNX 姿态分类头与深度推理会话（优先 CUDA，回退 CPU）。
- `publisher.py`：MQTT 3.1.1、QoS 1 事件与心跳发布。
- `pipeline.py`：逐帧编排、目标跳变重置、禁区停留、抓拍失败仍发布、心跳与后台线程。
- `main.py`：健康、指标和状态接口；缺少模型文件或依赖时保持 `bootstrap-stub`、`ready=false` 并返回 `degraded_reason`。

当前仓库 `models/` 只有说明文件，真实任务文件、姿态头 ONNX、深度 ONNX 和标定 JSON 尚未准备，因此容器默认仍走降级路径；真实模型推理、GPU 后端和 RTSP 长跑证据按 M1–M6 补齐。

## 卷和设备

- `db-data` 持久化 `/data/db` 及 WAL 相关文件。`mqtt-data` 用于 Broker 数据。不同 Compose 项目名对应不同的命名卷。
- `snapshot-data` 为视觉与控制共享的 `/data/snapshots`。M3 写 JPEG，M4 按告警 ID 取图。`./models` 只读挂载到 `/models`。
- `compose.gpu.yml` 仅为视觉服务申请一块设备。M0 允许从容器检查 GPU 可见性，实际模型与执行后端按[选型记录](../spec/tech-stack.md)接入。
