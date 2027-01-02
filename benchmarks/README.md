# Benchmark 基建

benchmark 以固定输入、固定配置和独立 `run_id` 为边界。每次运行写入 `artifacts/<run_id>/benchmarks/` 和 `artifacts/<run_id>/tracelog/`，保存清单、CSV、摘要、标准输出、标准错误和可关联的 JSONL 事件。`artifacts/` 已加入 `.gitignore`，运行结果通过报告或发布清单引用。

## 统一输出

`python scripts/run_benchmark.py` 默认生成以下文件。

- `benchmarks/benchmark_manifest.json`，记录阶段、命令、工作目录、重复次数、超时和结果路径
- `benchmarks/results.csv`，每个样本一行，包含耗时、返回码、超时、状态和日志路径
- `benchmarks/summary.json` 与 `benchmarks/summary.md`，提供机器可读和人工复核摘要
- `tracelog/events.jsonl`，记录 `benchmark_start`、`command_start`、`command_end`、`benchmark_end` 和 `run_end`

命令级 runner 还会把运行环境摘要和可选的实验元数据写入 `benchmark_manifest.json` 与 `summary.json`。元数据可通过 JSON 字符串或 JSON 文件传入，字段按冻结矩阵使用，例如 `input_hash`、`config_version`、`model_version`、`target`、`measured`、`denominator`、`provider`、`exception` 和 `retest`。

```powershell
python scripts/run_benchmark.py --name pose-m2 --stage M2 --repeat 3 `
  --metadata-json '{"input_hash":"sha256:...","config_version":7,"model_version":"pose-2026-12-28","target":{"p95_ms":80},"measured":{"p95_ms":54.2},"denominator":1200,"provider":"CUDAExecutionProvider","exception":null,"retest":{"required":false}}' `
  -- python scripts/run_inference_benchmark.py
```

未提供元数据时，runner 只代表命令级耗时和返回码脚手架。视觉指标、资源采样和故障采集器必须在同一 `run_id` 下补齐上述字段，缺样、分母为零或未复测要明确写出原因。

历史兼容字段仍保留在 `summary.json` 中。

- `run_id`、`name`、`command`、`cwd`、`started_at`、`finished_at`
- 每个样本的 `duration_ms`、`returncode`、`timed_out` 和输出日志路径
- `mean_duration_ms`、`p50_duration_ms`、`p95_duration_ms`、成功数和失败数
- `trace_log`，用于关联命令开始、结束和异常事件

## 冻结矩阵与模型基准

`benchmarks/frozen_matrix.json` 由成员 A 冻结，包含 6 条 A 主责用例（`M1-RTSP-DUAL-READ`、`M2-POSE-EXPORT`、`M2-DEPTH-CALIB`、`M3-STATE-MACHINE`、`M6-RESOURCE-30MIN`、`M6-ABLATION`）。每条记录 `stage`、`owner`、`requirement`、`input_hash`、`config_version`、`model_version`、`target`、`measured`、`denominator`、`provider`、`status`、`exception` 和 `retest`。当前矩阵已填入真实公开数据、GPU 联调和回放结果。M2-POSE-EXPORT、M2-DEPTH-CALIB、M3-STATE-MACHINE、M6-ABLATION、M6-RESOURCE-30MIN 为 PASS。M1-RTSP-DUAL-READ 仍为 FAIL，公开多片段实验已覆盖跨段和断流恢复，但没有真实摄像头切换，且 VLC 记录了重开、丢帧和 discontinuity。M6-RESOURCE-30MIN 的 6 FPS 复验完成 1800 秒，实测 5.5667 FPS，360 次健康轮询成功，另有 1 次短暂 HTTP 探针超时。详细证据见 `artifacts/role-a-e2e/replay-c8707890/`、`artifacts/role-a-m1/m1-multisegment-t053935z/`、`artifacts/depth-validation/REPORT.md` 和 `artifacts/role-a-four/`。

`python scripts/model_benchmark.py` 用 ONNX Runtime 预热 2 次后重复运行并输出 JSON，默认目标 P95 为姿态 50 ms、深度 500 ms，当前固定使用 `CPUExecutionProvider`。

```powershell
python scripts/model_benchmark.py --model models/pose_temporal_head.onnx --kind pose --runs 20 --output artifacts/<run_id>/benchmarks/pose.json
python scripts/model_benchmark.py --model models/depth_anything_v2_vits_dynamic.onnx --kind depth --runs 20 --output artifacts/<run_id>/benchmarks/depth.json
python scripts/model_benchmark.py --model artifacts/<run_id>/models/pose/pose.onnx --kind pose --runs 10 --output artifacts/<run_id>/benchmarks/pose-synthetic.json
```

输出包含 `target.p95_ms`、`measured`（p50/p95/min/max）、`denominator`、`provider`、输入输出形状和 `status`。`--input` 可传入 `.npy` 固定输入，`--target-p95-ms` 可覆盖目标值。合成数据训练出的 `pose.onnx` 只用于验证训练、导出和基准代码路径，结果不得写入正式模型清单或当作真实模型指标。

## 阶段矩阵

| 阶段 | benchmark | 主要指标 | 输入冻结条件 |
| --- | --- | --- | --- |
| M0 | 控制链 smoke | 启动时间、MQTT 去重、反馈受理 | Compose 配置和模拟事件版本固定 |
| M1 | RTSP 双读 | 连续读取时长、帧数、断流恢复、跨段误报 | MP4 哈希、推流参数和 TCP 传输固定 |
| M2 | 模型推理 | 单帧耗时 P50/P95、provider、显存、四类指标 | 测试集、输入尺寸、模型 SHA 固定 |
| M3 | 端到端告警 | 采帧到告警、MQTT 到 WS、状态机延迟 | 配置版本、阈值、抽帧率固定 |
| M4 | 反馈与留存 | WARN/HIGH/IDLE 受理耗时、失败率、抓拍索引一致性、清理数量 | 反馈组件版本、留存期限和告警事件集固定 |
| M5 | 处置与故障 | 配置冲突、断流重连、Broker 恢复、反馈降级、WS 补偿和人工确认 | 故障注入脚本、恢复窗口和处置操作固定 |
| M6 | 资源与消融 | 30 分钟稳定性、CPU、显存、功耗、FPR、召回、抖动 | 同一测试清单，每轮只改变一个因素 |

未运行的 benchmark 保持为空或标注 `N/A` 及原因。模板执行成功不等于视觉算法指标达标。
