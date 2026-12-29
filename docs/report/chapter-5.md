# 第 5 章 测试与结果分析（成员 A：算法与实验部分）

本章对应 RPD 第 18 节第 5 章中成员 A 负责的算法与实验部分，记录当前已执行的单元测试、合成数据 smoke、模型基准和静态检查结果，并明确区分“单元/合成验证”与“N/A 待真实数据/真实模型/目标机证据”。所有实测数值均来自本机实际命令输出；合成数据结果不得当作真实模型指标。

## 5.1 证据总览

| 项目 | 状态 | 实际结果 | 证据路径 |
| --- | --- | --- | --- |
| 全量单元测试 | 已完成 | `Ran 85 tests ... OK`，返回码 0 | 终端输出；`artifacts/role-a-unit-20261229/tests/` |
| 测试清单 runner | 已完成 | `run_id=role-a-unit-20261229`，10/10 PASS，0 FAIL，0 SKIP | `artifacts/role-a-unit-20261229/tests/summary.json`、`results.jsonl`、`tracelog/events.jsonl` |
| 合成数据训练/导出 smoke | 合成验证 | epochs=2，opset 17，最大绝对误差 `3.3527612686157227e-08`，标签一致率 `1.0`，`passed=true` | `artifacts/role-a-synthetic/models/pose/{pose.onnx,metrics.json,history.json,best.pt}` |
| 合成模型基准 smoke | 合成验证 | runs=10，P50 `0.0194 ms`，P95 `0.0214 ms`，provider `CPUExecutionProvider`，目标 50 ms，`PASS` | `artifacts/role-a-synthetic/benchmarks/pose-synthetic.json` |
| `ruff check .` | 已完成 | `All checks passed!`，返回码 0 | 终端输出 |
| `ruff format --check .` | 已完成 | `39 files already formatted`，返回码 0 | 终端输出 |
| 真实数据训练、混淆矩阵、曲线、消融 | N/A | 缺真实授权视频/数据集和标签，`benchmarks/frozen_matrix.json` 对应项保持 `pending`、`measured=null` | 待补 `artifacts/<run_id>/metrics/`、`benchmarks/` |
| 真实模型/GPU 推理与 30 分钟资源 | N/A | 缺真实模型权重/标定，Docker daemon 未运行、VLC 与 paho-mqtt 未安装 | 待补 `artifacts/<run_id>/benchmarks/`、`resources.csv`、任务管理器与 `nvidia-smi` 证据 |
| VLC 与多协议联调、摄像头断开复现 | N/A | 未执行真实 10 分钟 RTSP 双读和真实 Broker 联调 | 待补 `artifacts/<run_id>/inputs/`、`tracelog/` |

测试环境：Python 3.13.7，Windows 11，git commit `4e51f5206cac5a9cb78f5578da744147137921c0`；测试清单 `tests/test_manifest.json` 包含既有 `unit-tracelog`（owner B、reviewer A）和 9 条 A 主责单元测试（owner A、reviewer B）。A 主责测试覆盖 `test_features.py`、`test_depth.py`、`test_state_machine.py`、`test_vision_io.py`、`test_dataset.py`、`test_training_pipeline.py`、`test_calibration.py`、`test_input_manifest.py`、`test_vision_runtime.py`。

## 5.2 合成数据训练、导出与基准结果

执行命令与结果：

~~~bash
python scripts/train_pose.py --synthetic-smoke --epochs 2 --export-onnx --output-dir artifacts/role-a-synthetic/models/pose
~~~

返回码 0。脚本打印 `WARNING: synthetic smoke data only; metrics are not real`，输出 `synthetic=true`、`model=cnn`、`best_epoch=1`、`epochs_run=2`；验证/测试集各 8 个随机合成样本（每类 2 个），仅用于验证代码路径，其 accuracy 0.25、macro-F1 0.1 不具模型评估意义，不写入模型清单。导出核验结果：

- opset：17
- 输入/输出：`features [1,102,16]` / `logits [1,4]`
- 最大绝对误差：`3.3527612686157227e-08`（目标 `≤1e-4`）
- 标签一致率：`1.0`
- `passed=true`

~~~bash
python scripts/model_benchmark.py --model artifacts/role-a-synthetic/models/pose/pose.onnx --kind pose --runs 10 --output artifacts/role-a-synthetic/benchmarks/pose-synthetic.json
~~~

返回码 0。合成小模型在 CPU 上 P50 `0.0194 ms`、P95 `0.0214 ms`、最小 `0.019 ms`、最大 `0.0214 ms`，`denominator=10`，`provider=CPUExecutionProvider`，相对默认目标 P95 50 ms 为 `PASS`。该数值只证明训练→导出→基准脚本链路可运行，不代表真实姿态头精度或目标机性能。

## 5.3 曲线与混淆矩阵

真实训练曲线、四类 precision/recall/F1、宏平均和混淆矩阵当前为 N/A：缺少真实授权数据集、标签索引和可训练样本，无法按人员/会话完成无泄漏拆分，也无法满足 AC-003。代码已具备输出能力：`history.json` 保存每轮训练/验证 loss 与 accuracy，`metrics.json` 保存验证/测试逐类指标和混淆矩阵；`benchmarks/frozen_matrix.json` 的 `M2-POSE-EXPORT` 仍为 `pending`、`measured=null`，目标为 4 类、opset 17、最大绝对误差 `≤1e-4`、标签一致率 `1.0`。待真实数据到位后按锁定种子执行训练，并在报告正文绘制 loss/accuracy 曲线和混淆矩阵，不能使用本节合成 smoke 数值替代。

## 5.4 基线与消融

RPD E1–E5 与 `M6-ABLATION` 当前均为 N/A，尚未执行真实对照实验：

- E1：MLP 与 1D-CNN 对比已实现同一特征、拆分和训练预算的代码入口（`--model mlp|cnn`），但缺真实数据，无法给出各类支持数、宏 F1 和耗时差值。
- E2：二维姿态/禁区规则对比并联近距、框尺度代理对比单目深度，待真实事件与深度分数记录。
- E3：单阈值 0.78 与滞回 0.78/0.68 对比，待真实边界验证片段；单元测试已验证滞回中间带行为。
- E4：N=1 与 N=3、冷却 0 秒与 10 秒对比，待真实回放；状态机单元测试已覆盖 RPD 样例、冷却抑制和解除。
- E5：CPU/GPU、两种分辨率、5/10 FPS 资源对比，待真实模型和目标机 GPU；当前无 GPU 证据。

`benchmarks/frozen_matrix.json` 的 6 条 A 主责用例（`M1-RTSP-DUAL-READ`、`M2-POSE-EXPORT`、`M2-DEPTH-CALIB`、`M3-STATE-MACHINE`、`M6-RESOURCE-30MIN`、`M6-ABLATION`）全部保持 `pending`，`measured`、`denominator`、`provider` 为 `null`，`evidence_note` 均为“未执行，不能当已通过”。

## 5.5 VLC 与多协议联调、摄像头断开复现

真实 VLC 与视觉节点同路 TCP 双读 10 分钟、摄像头采集后断开切换四类 MP4、MQTT Broker 事件/心跳联调均未执行，原因：本机 Docker daemon 未运行，VLC 未安装，`paho-mqtt` 未安装，且无真实模型/标定与授权视频，AC-002 相关证据为 N/A。

当前可复现的单元级验证包括：

- `test_input_manifest.py`：`push_video.py` 的文件循环、`--once`、DirectShow 摄像头、`--segments` 逐段一次命令构造和互斥参数校验；输入清单字段/哈希/日期校验；冻结矩阵 schema 校验。
- `test_vision_io.py`：配置缓存拉取失败保留旧配置、6 秒过期边界、非法配置不覆盖旧值；抓拍路径穿越与越界符号链接拒绝。
- `test_vision_runtime.py`：RTSP 重连退避 `1/2/4/8` 秒、采样时钟、无效帧检测、时间回退与流丢失重置；无模型时 `/health` 返回 `bootstrap-stub`/`ready=false`；MQTT 发布主题与离线安全。
- `test_vision_runtime.py` 的摄像头断开/时间回退场景：重置后清空特征窗口和计数，但保留已有活动 HIGH 告警直至重新获得有效解除证据；真实断流重连和跨段不串窗仍需在 M1/M3 实机复现。

## 5.6 故障恢复

当前已用单元测试验证的故障行为：

| 故障/异常 | 单元验证结果 | 真实联调状态 |
| --- | --- | --- |
| 抓拍写入失败 | `HIGH` 事件仍发布，`snapshot_path=null`，`failure_reason` 含 `snapshot_failed`，事件 ID 与发布一致 | 共享卷写失败实测待补（AC-009） |
| 配置拉取失败或超过 6 秒 | 状态机按 `config_stale` 清空活动告警，输出 `NONE`，`degraded_reason` 含 `config_stale` | 真实 control-api 配置同步待补 |
| 撤防 | `transition_reason=disarmed`，清空计数、冷却和活动告警 | 控制端事务与撤防拦截由成员 B 联调 |
| 配置版本变化 | 采用新版本并清空特征窗口、计数和活动告警；同版本保留状态 | 真实 409/版本竞争联调待补 |
| 深度缺失/标定失效 | 深度输出 `None`，近距支路计数清零，倒地和禁区支路仍可工作 | 真实深度模型与标定待补 |
| MQTT 离线 | 发布返回失败并记录 `last_error`，不阻塞状态机主流程 | Broker 断连恢复与待发队列待补 |
| 时间回退/流重置 | 清空特征与计数，保留活动告警，等待重新获得解除证据 | 真实 RTSP 断流/循环回放待补 |

真实断流、Broker、反馈服务、抓拍卷故障注入和恢复后对账属于 M5/AC-009，当前未执行，不宣称已通过。

## 5.7 延迟、显存与连续运行

- **延迟**：仅有合成小模型 CPU 基准 P50 `0.0194 ms`、P95 `0.0214 ms`，不能代表真实姿态头/深度模型或目标机延迟；KPI-005（有效处理 5–10 FPS、解码/姿态/深度/融合 P50/P95）待真实模型和目标机实测。
- **显存**：KPI-006（整卡显存峰值 ≤7168 MiB）与 AC-010 要求的 `nvidia-smi` 和任务管理器证据尚未采集，当前 N/A；`model_benchmark.py` 固定使用 `CPUExecutionProvider`，真实 GPU provider 需目标机补齐 ORT CUDA 与驱动后复测。
- **连续运行**：KPI-004 与 AC-010 要求的 30 分钟连续运行、每 5 秒采样容器状态/重启次数/处理帧数/心跳、CPU/内存/GPU 利用率与显存均未执行，当前 N/A；需先补齐真实模型与标定，再在目标机执行 `M6-RESOURCE-30MIN` 并保存 `resources.csv`、任务管理器截图和 `nvidia-smi` 记录。
- **静态检查**：`ruff check .` 通过；`ruff format --check .` 通过（39 个文件已符合格式）。

## 5.8 可复现命令与返回码

~~~bash
python -m unittest discover -s tests -p "test_*.py" -v
# 返回码 0；Ran 85 tests in ~2.8s，OK

python scripts/run_tests.py --manifest tests/test_manifest.json --run-id role-a-unit-20261229
# 返回码 0；summary.json: total=10, passed=10, failed=0, skipped=0, status=PASS
# 证据：artifacts/role-a-unit-20261229/tests/{summary.json,results.jsonl,commands/,*.stdout.log}
#       artifacts/role-a-unit-20261229/tracelog/events.jsonl

python scripts/train_pose.py --synthetic-smoke --epochs 2 --export-onnx --output-dir artifacts/role-a-synthetic/models/pose
# 返回码 0；合成 smoke；export: opset=17, max_abs_error=3.3527612686157227e-08, label_agreement=1.0, passed=true
# 证据：artifacts/role-a-synthetic/models/pose/{best.pt,history.json,metrics.json,pose.onnx}

python scripts/model_benchmark.py --model artifacts/role-a-synthetic/models/pose/pose.onnx --kind pose --runs 10 --output artifacts/role-a-synthetic/benchmarks/pose-synthetic.json
# 返回码 0；runs=10, p50=0.0194ms, p95=0.0214ms, provider=CPUExecutionProvider, status=PASS
# 证据：artifacts/role-a-synthetic/benchmarks/pose-synthetic.json

ruff check .
# 返回码 0；All checks passed!

ruff format --check .
# 返回码 0；39 files already formatted
~~~

## 5.9 未完成项与补测条件

以下项目不得写成已完成，需在对应阶段补齐后更新冻结矩阵和报告：

1. **M1 输入与媒体**：收集授权自录/公开数据、冻结四类片段和输入清单，准备真实 MediaPipe `.task` 与 VLC；执行摄像头采集断开切换 MP4、VLC 与视觉同路 TCP 双读 10 分钟、片段边界不串窗，补 `M1-RTSP-DUAL-READ`。
2. **M2 模型与标定**：完成真实数据分组、特征提取、1D-CNN 训练、MLP 对照、四类指标/混淆矩阵/曲线、ONNX 导出核验；采集远中近各 ≥30 样本并生成标定 JSON，更新 `spec/model-manifest.yaml` 的 `pose_temporal_head` 和 `calibration_version`，补 `M2-POSE-EXPORT`、`M2-DEPTH-CALIB`。
3. **M3 视觉闭环**：在目标机安装/配置 `paho-mqtt` 或对应运行环境，准备真实模型与标定，启动视觉服务验证真实 RTSP 消费、MQTT 事件/心跳、配置同步、抓拍和逐帧轨迹，补 `M3-STATE-MACHINE`。
4. **M5/M6 集成与资源**：完成真实 Broker/控制 API/反馈服务联调、故障注入恢复、GPU provider 与显存记录、30 分钟连续运行和 E1–E5 消融，补 `M6-RESOURCE-30MIN`、`M6-ABLATION`，并附任务管理器与 `nvidia-smi` 证据。
5. **文档与复核**：CHG-004、CHG-005 当前状态为 accepted，需复核人 B 按复测命令签收后改为 verified；真实实验完成前 M1–M6 阶段门保持未完成。
