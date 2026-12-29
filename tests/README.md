# 测试基建

测试分为四层，所有运行都使用独立 `run_id` 并把命令、版本、日志和结果写入 `artifacts/<run_id>/`。源码仓库只保留测试代码和契约，不提交运行数据。

| 层级 | 目标 | 入口 | 证据 |
| --- | --- | --- | --- |
| 单元与契约 | 校验 JSONL、消息模型、状态机纯函数和路径规则 | `python -m unittest discover -s tests -p "test_*.py" -v` | `test-result.xml` 或终端返回码 |
| 集成 | 验证 Compose、MQTT、SQLite、HTTP、WS 和反馈适配器 | `python scripts/smoke_test.py`、`--publish` | `smoke.json`、服务日志、数据库查询 |
| 回放 | 固定 MP4、摄像头切换、VLC 双 TCP 读取和跨片段清窗 | `python scripts/push_video.py` 配合 `ffprobe` | 输入清单、媒体日志、状态轨迹 |
| 故障与长跑 | 断流、Broker、反馈服务、抓拍失败和 30 分钟资源采样 | M5/M6 专用脚本和 benchmark runner | 故障时间线、资源 CSV、恢复对账 |

## 当前可运行入口

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
python scripts/run_tests.py --manifest tests/test_manifest.json --run-id role-a-unit-20261229
python scripts/smoke_test.py
python scripts/smoke_test.py --publish
python scripts/run_benchmark.py --name smoke --stage M0 --repeat 3 -- python scripts/smoke_test.py
```

成员 A 流水线测试可单独运行：

```powershell
python -m unittest discover -s tests -p "test_features.py" -v
python -m unittest discover -s tests -p "test_depth.py" -v
python -m unittest discover -s tests -p "test_state_machine.py" -v
python -m unittest discover -s tests -p "test_vision_io.py" -v
python -m unittest discover -s tests -p "test_dataset.py" -v
python -m unittest discover -s tests -p "test_training_pipeline.py" -v
python -m unittest discover -s tests -p "test_calibration.py" -v
python -m unittest discover -s tests -p "test_input_manifest.py" -v
python -m unittest discover -s tests -p "test_vision_runtime.py" -v
```

`tests/test_manifest.json` 固定必需测试的 `test_id`、类别、前置条件、责任人、复核人、证据路径、命令、工作目录、期望返回码和超时。清单当前包含既有 `unit-tracelog`（owner B、reviewer A）和 9 条 A 主责视觉/数据流水线单元测试（owner A、reviewer B），证据目录均为 `artifacts/<run_id>/tests/`。`run_tests.py` 会在 `artifacts/<run_id>/tests/` 生成 `test_manifest.json`、`results.jsonl`、`summary.json`、`commands/` 以及标准输出和标准错误，并将事件追加到同一 run 的 `tracelog/events.jsonl`。使用 `--run-id` 可让 benchmark、test 和其他采集器共用同一个证据目录。清单中 `enabled=false` 的测试也会生成 `SKIP` 记录和原因，整体命令返回非零，避免把未执行项目误标为通过。

`run_benchmark.py` 只测命令耗时和返回码。FPS、MQTT 到 WebSocket 延迟、FPR、召回、显存和功耗必须由对应阶段的采集器写入同一个 run 目录，并在报告中标出样本数和测量口径。
