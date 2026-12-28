# Trace Log 基建

所有跨服务实验事件使用 UTF-8 JSONL。每行必须包含 `schema_version`、`timestamp`、`run_id`、`component`、`stage`、`event`、`level`、`test_id`、`frame_id`、`event_id`、`config_version`、`model_version`、`expected`、`actual`、`result`、`reason` 和 `phase_times`。这些字段允许使用 `null` 表示当前事件不适用。`device_id` 和结构化 `data` 为可选扩展字段。时间统一使用 UTC RFC 3339。机器可读约束见 [schema.json](schema.json)。

## 生成与校验

```powershell
python scripts/tracelog.py emit `
  --output artifacts/run-example/tracelog/events.jsonl `
  --run-id run-example `
  --component vision-service `
  --stage M3 `
  --event frame_processed `
  --data-json '{"fps":5,"latency_ms":42.1}'

python scripts/tracelog.py validate artifacts/run-example/tracelog/events.jsonl
```

事件命名采用过去式或明确状态。建议至少记录 `run_start`、`frame_processed`、`config_applied`、`event_published`、`event_received`、`alarm_persisted`、`feedback_completed`、`fault_detected`、`reconnected` 和 `run_end`。`run_id` 在同一证据目录中保持一致，`event_id` 用于跨 RTSP、MQTT、SQLite、WS 和反馈结果对账。

`scripts/run_benchmark.py` 和 `scripts/run_tests.py` 会自动写入命令级 trace。两个执行器可通过 `--run-id` 共享 `tracelog/events.jsonl`。M3 视觉服务接入后，逐帧状态轨迹和资源采样应复用这一格式，禁止只保留无法关联的散乱文本日志。
