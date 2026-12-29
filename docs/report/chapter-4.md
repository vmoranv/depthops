# 第 4 章 详细设计与实现（成员 A：算法与视觉运行时）

本章对应 RPD 第 18 节第 4 章中成员 A 负责的算法部分，覆盖数据与输入清单、关键点特征、时序分类头训练与 ONNX 导出、单目深度标定、分级告警状态机、抓拍以及与成员 B 控制事务的协作边界。当前仓库已落地代码和单元测试，并完成合成数据 smoke；真实授权数据、真实模型权重和现场标定尚未就绪，涉及真实指标的结论在第 5 章明确标注为 N/A。

## 4.1 模块划分与运行边界

| 模块 | 位置 | 职责 |
| --- | --- | --- |
| 数据索引 | `scripts/dataset.py` | 授权字段校验、标签优先级、按人员/录制分组切分、文件哈希 |
| 输入清单 | `scripts/input_manifest.py` | 评测视频授权信息、哈希、时间段和标签清单的构建与校验 |
| 特征提取 | `services/vision-service/src/features.py`、`scripts/extract_features.py` | 33 点关键点归一化、102 维特征、滑窗缓存 |
| 训练与导出 | `scripts/train_pose.py` | 1D-CNN/MLP 训练、早停、指标、opset 17 ONNX 导出与数值核验 |
| 模型基准 | `scripts/model_benchmark.py` | ONNX Runtime P50/P95 耗时与 provider 记录 |
| 深度与标定 | `services/vision-service/src/depth.py`、`scripts/calibrate_depth.py` | 深度预处理/还原、ROI p50、三锚点标定与相对分数映射 |
| 状态机 | `services/vision-service/src/state_machine.py` | 双阈值、连续计数、WARN→HIGH 升级、解除、冷却、撤防/配置过期 |
| 配置同步 | `services/vision-service/src/config_client.py` | 2 秒轮询、6 秒过期的配置缓存与版本采用 |
| 采集与推理 | `services/vision-service/src/capture.py`、`inference.py` | RTSP/TCP 采样、重连退避、MediaPipe 关键点、姿态头与深度 ONNX 会话 |
| 抓拍与发布 | `services/vision-service/src/snapshot.py`、`publisher.py` | 抓拍路径安全校验、临时文件原子改名、MQTT 3.1.1 QoS 1 发布 |
| 编排与入口 | `services/vision-service/src/pipeline.py`、`main.py` | 逐帧编排、心跳、后台线程、健康/指标/状态接口与无模型降级 |
| 输入回放 | `scripts/push_video.py` | 文件循环、`--once` 单次、摄像头 DirectShow、`--segments` 逐段推送 |

视觉服务与成员 B 的边界保持不变：视觉服务只负责采样、推理、状态机、抓拍和 MQTT 发布；布防状态、配置版本、UUID 幂等入库、WebSocket 通知和反馈转发由 `control-api` 在单一写事务中负责。视觉服务通过 `GET /api/config` 读取配置，通过 `guard/{device_id}/event` 与 `guard/{device_id}/heartbeat` 发布事件和心跳。

## 4.2 数据索引与授权输入清单

`dataset.py` 要求每条记录包含来源、许可、同意引用、匿名参与者组、录制 ID、场景、机位、起止时间、动作、区域、近距标记、期望告警级别、split 和删除期限。校验规则包括：

- `action ∈ {normal, bend, fall, intrusion, unknown}`，`expected_alarm_level ∈ {NONE, WARN, HIGH}`，`split ∈ {train, val, test}`。
- `0 ≤ start_sec < end_sec`，`delete_by` 必须为 `YYYY-MM-DD` 且不早于当天才视为仍授权。
- 同一 `participant_group` 或 `recording_id` 不得跨 split，直接阻断相邻帧跨集合泄漏。
- `split` 子命令在重新校验后按分组贪心分配，默认比例 `70%/15%/15%`、随机种子 `42`，同时以整体数量和类别数量偏差构造代价，尽量保持类别平衡；相同输入和种子结果确定。
- 标签冲突按 `fall > intrusion（region_valid 且 dwell_sec ≥ 2）> bend/crouch > normal > unknown` 的顺序确定，与 RPD 第 8.2 节一致。

`input_manifest.py` 的 `build` 在写入前检查文件存在、授权字段非空、日期顺序、时间段和枚举值，并计算文件大小与 SHA-256；`validate` 检查 `schema_version=1.0`、必需字段、64 位小写 SHA-256、重复路径和日期合法性。当前 CLI 构建时将 `region` 固定写为 `null`，区域多边形通过视觉服务环境变量 `REGION_POLYGON` 配置，后续若需按片段记录区域应在清单构建命令中补充参数。

`push_video.py` 保持原有 `--file` 默认循环和 `--camera` DirectShow 行为，新增 `--once` 只推一次，`--segments` 读取非空 JSON 数组或 `{"segments":[...]}`，每段独立调用一次 FFmpeg 并在标准输出打印 `segment_start`/`segment_end`，用于 M1 分段时间表和跨段重置。

## 4.3 关键点特征与滑窗

`features.py` 使用 MediaPipe Pose Landmarker Lite 的 33 个关键点，输入每点 `(x, y, visibility)`。设第 `i` 点原图坐标为 `(x_i, y_i)`，髋中点为 `(h_x, h_y)`，肩中点到髋中点的距离为尺度 `s`：

~~~text
h_x = (x_23 + x_24) / 2,  h_y = (y_23 + y_24) / 2
s   = hypot((x_11 + x_12)/2 - h_x, (y_11 + y_12)/2 - h_y)
x'_i = (x_i - h_x) / s,   y'_i = (y_i - h_y) / s
~~~

可见度低于 0.5 或坐标非有限的点三通道置零；髋或肩不可见、尺度非有限或 `s ≤ 1e-6` 时返回 `None`，不生成特征帧。前 99 维按固定索引展开 `(x', y', visibility)`，附加 3 维足点特征：

~~~text
foot_x = mean(x_27, x_28 中可见踝点)
foot_y = mean(y_27, y_28 中可见踝点)
features[99:102] = (foot_x / W, foot_y / H, foot_valid)
~~~

无可见踝点时三维置零。`stack_windows` 按 `window=16`、`stride=4`（训练）生成 `[N, 16, 102]` 窗口；在线推理每个采样帧追加一帧，保持最近 16 帧，即在线步长 1。训练脚本接受 `(N,16,102)` 或转置后的 `(N,102,16)`，导出与在线均使用 `[1,102,16]` 输入。

## 4.4 时序分类头训练、导出与模型基准

`train_pose.py` 实现两组可比较模型：

- `PoseCNN`：`Conv1d(102→64, k=3, s=1, p=1) → ReLU → Conv1d(64→32, k=3, s=1, p=1) → ReLU → 时间维平均池化 → Linear(32→4)`。
- `PoseMLP`：展平 `102×16=1632` 维 → `Linear(1632→64) → ReLU → Linear(64→4)`，作为 RPD E1 对照组。

默认超参与 RPD 第 8.2 节一致：`seed=42`、AdamW、学习率 `0.001`、交叉熵、batch 16、最多 50 轮；验证集 macro-F1 连续 8 轮无提升早停并恢复验证最佳权重。每轮记录 `train_loss`、`train_acc`、`val_loss`、`val_acc`、`val_macro_f1`，输出 `best.pt`、`history.json` 和 `metrics.json`。指标计算按类一对其余给出 precision、recall、F1、support、宏平均和混淆矩阵，分母为零时返回 `null` 而不是伪造 0。

导出固定 `batch=1`、opset 17、FP32，输入名 `features`、形状 `[1,102,16]`，输出名 `logits`、形状 `[1,4]`，并用 `onnx.checker` 校验。随后在同一批验证窗口上分别运行 PyTorch 与 ONNX Runtime `CPUExecutionProvider`，记录最大绝对误差和标签一致率，通过条件为最大绝对误差 `≤1e-4` 且标签一致率 `1.0`。当前导出脚本默认以 CPU 做一致性核验，GPU provider 证据需在目标机补测。

`model_benchmark.py` 支持 `--kind pose|depth`、`--runs`、可选 `--input` `.npy` 和 `--target-p95-ms`。默认目标 P95 为姿态 `50 ms`、深度 `500 ms`；脚本预热 2 次后逐次计时，使用 `ceil(p*n)` 取分位数，输出 `target`、`measured`（p50/p95/min/max）、`denominator`、`provider`、输入输出形状和 `status`。当前固定 `CPUExecutionProvider`，未产生真实模型或 GPU 数据。

## 4.5 单目深度预处理与标定

`depth.py` 按 RPD 第 8.3 节实现 Depth Anything V2 Small 动态 ONNX 的预处理与还原：

1. 校验目标高宽均为 14 的倍数（默认 `252×448`），按 `scale = min(target_h/H, target_w/W)` 等比缩放，除以 255 后用 ImageNet 均值 `[0.485,0.456,0.406]`、标准差 `[0.229,0.224,0.225]` 归一化，居中补零到目标尺寸，输出 NCHW FP32，并记录原图尺寸、缩放比例、缩放后尺寸和补边偏移。
2. 推理后将深度图裁去补边并线性插值回原图。按目标框四边各内缩 15% 取 ROI，有限像素不足 ROI 一半时返回缺失；默认取 p50 为 `raw_score`，p75 作为后续消融可配置分位数。
3. 标定要求远、中、近各至少 30 个有限样本，取各组中位数 `f, m, n` 和四分位区间 `[Q1, Q3]`，要求 `f < m < n` 且相邻 IQR 不重叠（`far.Q3 < mid.Q1` 且 `mid.Q3 < near.Q1`），否则报错并暂停近距告警。标定 JSON 保存 `schema_version`、`version`、`device_id`、`aggregation`、`anchors`、`iqr`、`sample_counts` 和 `created_at`。
4. 相对分数映射为分段线性：

~~~text
r <= m:  s = 0.5 * (r - f) / (m - f)
r >  m:  s = 0.5 + 0.5 * (r - m) / (n - m)
depth_score = clip(s, 0, 1)
~~~

锚点依次映射为 0、0.5、1，禁止逐帧 min-max。深度缺失、标定无效、ROI 有效像素不足或推理异常时，`DepthEstimator` 返回 `depth_score=None` 并带原因码，状态机将该支路计数清零，姿态倒地和禁区判定仍独立工作。

## 4.6 分级告警状态机

`AlarmStateMachine` 的每帧处理顺序固定为：撤防或配置过期 → 已有活动告警的升级、解除与持续 → 空闲态冷却与新告警候选。配置约束为 `0 ≤ exit_thresh < enter_thresh ≤ 1`、`1 ≤ consecutive_frames ≤ 30`、`0 ≤ cooldown_sec ≤ 3600`、`config_version` 为正整数。

近距支路使用滞回：有效深度 `≥ enter` 置近态，`≤ exit` 清近态，中间沿用上一状态；深度无效时清近态并归零近距计数。三类条件独立计数，任一条件为假或输入无效即归零，不跨原因拼接 N 帧：

~~~text
high = fall_count >= N or intrusion_count >= N
warn = near_count >= N
eligible = armed and config_fresh and (high or warn)
~~~

状态转换按 RPD 第 8.4 节表顺序实现：

| 条件 | 输出与动作 |
| --- | --- |
| 撤防或 `config_fresh=false` | 清空窗口、计数、冷却和活动告警，`alarm_level=NONE`，原因 `disarmed` 或 `config_stale` |
| 活动 WARN 且 high 成立 | 当帧升级 HIGH，生成新 UUID，记录合并原因，`transition_reason=upgraded_to_high` |
| 活动告警且连续 N 个安全样本 | 解除并回 IDLE，`transition_reason=resolved`；安全要求对应支路有效、姿态有效且为 normal/bend、当前原始风险条件均为假 |
| 仍有活动告警 | 仅更新观测，`active_hold`，持续或暂时降级不重发 |
| 空闲且处于冷却期 | 除“上次为 WARN 且 high 成立”外，返回 `cooldown`，不产生新事件 |
| 空闲且 high 成立 | 生成 HIGH 和 UUID，原因 `fall_confirmed` 或 `intrusion_confirmed` |
| 空闲且仅 warn 成立 | 生成 WARN 和 UUID；若姿态为 fall/intrusion 则输出标签降为 `unknown` |
| 其余 | 输出 NONE 观测 |

配置版本变化时 `apply_config` 清空计数、滞回、活动告警、冷却和特征窗口；版本未变时保留状态。人工确认不改变活动告警状态或解除计数，只由控制服务更新 `handled` 字段。事件输出包含 `pose_label`、`pose_conf`、`depth_score`、`is_near`、`alarm_level`、`event_id`、`transition_reason`、`consecutive_count`、`cooldown_remaining`、`config_version`、`calibration_version` 和 `armed`。

## 4.7 抓拍、配置同步与控制事务协作

`VisionPipeline.step` 每帧依次完成：配置准备与新鲜度判断、时间回退检测、无效帧与目标有效性检查、目标跳变重置（中心位移超过上一框最大边长的 0.5 倍或尺寸比超过 2）、特征追加、禁区足点停留判断、姿态分类与置信门限 0.70、深度推理、状态机、事件补全、抓拍、MQTT 发布、指标记录和每 5 秒心跳。

- **禁区**：多边形至少 3 个顶点，边界算区内；足点有效且在区内连续达到 2 秒才允许 `intrusion`，否则降为 `unknown` 并记录 `region_unconfigured`、`foot_invalid`、`outside_region` 或 `region_dwell_pending`。
- **抓拍**：仅 WARN/HIGH 且帧存在时写 JPEG，键为 `{device_id}/{UTC日期}/{event_id}.jpg`。`snapshot.py` 拒绝绝对路径、反斜杠、冒号、盘符、`.`/`..` 段和解析后越界符号链接；先写同目录临时文件再 `os.replace` 原子改名，失败时清理临时文件。抓拍失败不阻断事件发布，事件保留 `snapshot_path=null` 和 `failure_reason`。
- **配置同步**：`ConfigCache` 默认轮询周期 2 秒、过期时间 6 秒；拉取失败保留旧配置并维持上次成功时间，超过 6 秒 `config_fresh=false`，状态机按 `config_stale` 清空活动告警，健康接口给出 `config_stale` 降级原因。版本变化时清空特征窗口、足点计时和判定历史。
- **MQTT 发布**：`MqttPublisher` 使用 MQTT 3.1.1、QoS 1、不 retain，主题 `guard/{device_id}/event` 和 `guard/{device_id}/heartbeat`，客户端 ID `vision-{device_id}`，keepalive 30 秒，重连延迟 1–30 秒。当前离线时发布返回失败并记录 `last_error`；尚未实现最多 100 条待发事件队列，需在 M3/M5 联调阶段补齐或明确降级边界。
- **控制事务协作**：视觉服务为每个新告警生成 UUID 并写入事件，控制服务在同一 SQLite 写事务中核对布防状态、`config_version` 和 `event_id` 唯一约束，提交后才推送 WebSocket 并触发自动反馈。撤防提交后旧配置事件无法入库；重复投递依赖控制端唯一键去重。视觉端不直接写数据库。
- **运行时与降级**：`main.py` 启动时检查 `POSE_LANDMARKER_MODEL`、`POSE_HEAD_MODEL`、`DEPTH_MODEL`、`CALIBRATION_PATH` 四个文件及 `cv2`、`numpy`、`onnxruntime`、`mediapipe` 依赖。任一缺失时保持 `bootstrap-stub`、`ready=false` 并在 `/health` 返回 `degraded_reason`（例如 `models_missing: ...`）；文件与依赖齐全时启动 RTSP 采集、配置轮询、推理、状态机、抓拍、MQTT 发布及 `vision-runtime`、`vision-heartbeat` 后台线程。`/health`、`/healthz`、`/metrics`、`/api/state` 暴露就绪度、模式、provider、实际 FPS、处理帧数、P50/P95 耗时、配置版本和标定版本。

## 4.8 需求追踪与当前证据状态

| 需求 | 关联 AC/KPI/NFR | 实现位置 | 当前状态 |
| --- | --- | --- | --- |
| FR-001、FR-002 | AC-002、NFR-005 | `push_video.py`、`capture.py` | 单元测试验证命令构造与重连退避；真实推流/VLC 双读待补 |
| FR-003 | AC-002、AC-009 | `capture.py`、`pipeline.py` | 单元测试验证采样时钟、无效帧、时间回退与重置；真实 RTSP 待补 |
| FR-004、FR-005、FR-006 | AC-003、AC-005、NFR-001 | `features.py`、`train_pose.py`、`pipeline.py` | 单元测试通过；合成数据训练/导出 smoke 通过；真实数据训练与指标待补 |
| FR-007、FR-008 | AC-004、AC-009、NFR-006 | `depth.py`、`calibrate_depth.py`、`inference.py` | 单元测试通过；真实深度 ONNX 与现场标定 JSON 待补 |
| FR-009、FR-010 | AC-005、KPI-007 | `state_machine.py`、`pipeline.py` | 单元测试覆盖 RPD 样例、阈值边界、升级、解除、冷却和撤防；真实消融待补 |
| FR-012 | AC-006、AC-009 | `publisher.py` | 单元测试验证主题、负载和离线安全；真实 Broker 联调待补 |
| FR-016 | AC-006、AC-009 | `snapshot.py`、`pipeline.py` | 单元测试验证原子写、路径安全和写失败仍发布；真实共享卷待补 |
| FR-018、FR-019 | AC-001、AC-010、AC-011、NFR-003、NFR-010 | `main.py`、`config_client.py` | 单元测试验证无模型 stub、配置过期与版本切换；真实模型/GPU 启动待补 |
| FR-020 | AC-003、AC-004、AC-012、NFR-006、NFR-007 | `dataset.py`、`input_manifest.py`、训练/标定脚本 | 单元测试通过；授权数据与真实复跑待补 |

可复现命令：

~~~bash
python -m unittest discover -s tests -p "test_*.py" -v
python scripts/run_tests.py --manifest tests/test_manifest.json --run-id role-a-unit-20261229
python scripts/train_pose.py --synthetic-smoke --epochs 2 --export-onnx --output-dir artifacts/role-a-synthetic/models/pose
python scripts/model_benchmark.py --model artifacts/role-a-synthetic/models/pose/pose.onnx --kind pose --runs 10 --output artifacts/role-a-synthetic/benchmarks/pose-synthetic.json
~~~

当前没有真实授权视频、真实姿态任务文件/姿态头 ONNX/深度 ONNX/现场标定 JSON；`spec/model-manifest.yaml` 中 `pose_temporal_head` 仍为 `pending_training`、`calibration_version` 仍为 `null`。上述缺口在第 5 章统一列为 N/A 及待补原因，M1–M6 阶段门不因此标为完成。
