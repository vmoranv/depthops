# M0 接口契约

运行中的 HTTP 参数与响应模型可在 [OpenAPI](http://127.0.0.1:8000/docs) 核对。当前网页通过 Nginx 同源访问 `/api/` 和 `/ws/events`。视觉采样、按时间检索、反馈结果查询、抓拍及分组统计的目标接口见 [RPD 第 9 节](../spec/rpd.md)。

## MQTT 3.1.1

默认 Broker 为 `mqtt-broker:1883`，宿主地址 `127.0.0.1:1883`。控制服务订阅 `guard/+/event` 与 `guard/+/heartbeat`。UTF-8 JSON，默认 QoS 1，设备名使用字母或数字开头的 1–64 位字母数字及 `_.-`。时间写带时区的 ISO 8601 字符串。业务事件禁止 retain。

### 事件与观测

向 `guard/cam01/event` 发送下例时，需把 `config_version` 换为 GET `/api/config` 返回的当前版本，并为新告警生成新 UUID。部署默认值为首次建库版本 1。

~~~json
{
  "schema_version": "1.0",
  "event_id": "bbd60714-ae29-4688-9d8e-10cdb794c539",
  "device_id": "cam01",
  "timestamp": "2026-12-28T00:00:31.120Z",
  "armed": true,
  "config_version": 1,
  "pose_label": "normal",
  "pose_conf": 0.94,
  "depth_score": 0.82,
  "is_near": true,
  "alarm_level": "WARN"
}
~~~

| 字段或组合 | 消费规则 |
| --- | --- |
| `schema_version`、`device_id` | 事件固定字符串 `1.0`。设备必须匹配主题 |
| `event_id` | 业务告警用标准带连字符 UUID。重投复用原 ID，库中统一小写 |
| `armed`、`config_version` | 业务告警要求 armed 为 true、服务端处于布防状态且版本相同。版本须为正整数 |
| `pose_label`、`pose_conf` | normal、bend、fall、intrusion、unknown，置信度 [0,1] |
| `depth_score`、`is_near` | 标定后的 [0,1] 相对分数或 null。null 时近距只能为 false |
| `alarm_level=NONE` | 只推状态，最近 128 个观测 ID 在当前进程内去重 |
| `alarm_level=WARN` | 仅近距，标签为 normal、bend 或 unknown，自动反馈 WARN |
| `alarm_level=HIGH` | fall 或 intrusion，可同时近距，自动反馈 ALERT |
| 可选字段 | `snapshot_path` 仅限相对键，另有 `model_version`、`calibration_version`、`failure_reason`、`transition_reason`、`consecutive_count`、`cooldown_remaining` |

非法数据、主题错配及订阅时收到的 retained 业务事件由消费者丢弃。告警以 SQLite 唯一键去重，重复投递不会再次触发 WS 和反馈。Paho 已连接时即使数据库写入失败，Broker 确认也无法代替应用入库确认。

### 心跳

向 `guard/cam01/heartbeat` 每 5 秒上报，实际发送时使用当前时间。`schema_version`、`model_version`、`provider` 可省略。过期 15 秒查询为 OFFLINE，只接受更新的时间。比服务端超前超过 15 秒的心跳视为无效。

~~~json
{
  "schema_version": "1.0",
  "device_id": "cam01",
  "timestamp": "2025-01-01T00:00:00Z",
  "status": "DEGRADED",
  "fps": 0,
  "latency_ms": 0,
  "uptime_sec": 45,
  "provider": null,
  "config_version": null
}
~~~

`status` 可为 ONLINE、DEGRADED、OFFLINE。FPS、毫秒耗时和运行秒数均为非负数。`config_version` 是视觉端最近成功采用的控制配置版本，尚未同步时为 null。启动骨架时设备列表可能为空，当前视觉服务尚未发布真实心跳。

## 控制 API

| 方法 | 路径 | 行为 |
| --- | --- | --- |
| GET | `/api/health` | 进程状态、`mqtt_connected` 和时间，直连 8000 也可用 `/health` 或 `/healthz` |
| GET | `/api/alarms` | `page=1`，`page_size=20`，每页 1–100。可选 `level=HIGH` 或 `WARN` 及 `device_id`，按 id 倒序，返回 items、page、page_size、total |
| GET | `/api/alarms/{id}` | 返回数据库行含 `event_id`、`received_at`、`raw_json`、`handled` 和最近一条 `feedback`。未知 ID 为 404 |
| POST | `/api/alarms/{id}/ack` | 无请求体，返回 id 和 `handled=true`，重复确认有效，未知 ID 为 404 |
| GET | `/api/config` | 返回下例各配置及 `id`、`updated_at`。SQLite 行内布尔值以 0 或 1 呈现 |
| PUT | `/api/config` | 提交配置并返回新版本 |
| POST | `/api/arming` | 与 PUT 共用处理逻辑，每次成功写入版本递增 |
| GET | `/api/devices` | 返回设备数组，含最近时间、实际状态、帧率、延迟、运行时长、模型版本、`config_version` 和 provider。视觉端尚未同步时 `config_version` 为 null |
| POST | `/api/feedback` | 转发至 `FEEDBACK_URL`，返回 `state`、`success` 和 `error`，失败时检查响应体与 feedback_logs |

配置写入示例。`is_armed` 和两个阈值必填，满足 `0 ≤ exit < enter ≤ 1`。`consecutive_frames` 允许 1–30，省略重置为 3。`cooldown_sec` 允许 0–3600，省略重置为 10。界面应先读再写完整值。提交旧版本返回 409，省略版本会跳过冲突校验。输入错误返回 422 和 `detail`。

~~~json
{
  "is_armed": true,
  "enter_thresh": 0.78,
  "exit_thresh": 0.68,
  "consecutive_frames": 3,
  "cooldown_sec": 10,
  "config_version": 1
}
~~~

自动反馈来自新入库告警。人工调用可省略 `event_id`，`state` 是 IDLE、WARN 或 ALERT，文本 1–500 字符。适配器内网 `GET http://feedback-service:9000/api/feedback/state` 查询最近一次受理指令。适配器重启后恢复 IDLE，历史反馈日志保存在控制数据库。
告警详情的反馈结果按 event_id 取 feedback_logs 中最新记录，返回 state、success、error、created_at，尚无异步反馈结果时返回 null，success 为 JSON 布尔值。
告警详情中的 `feedback` 结构为 `{"state":"ALERT","success":true,"error":null,"created_at":"..."}`，按 `event_id` 取最近一条记录，尚无派发结果时为 null。

~~~json
{
  "state": "WARN",
  "text": "人员接近警戒范围，请保持安全距离。",
  "event_id": "bbd60714-ae29-4688-9d8e-10cdb794c539"
}
~~~

## WebSocket 与视觉探针

同源 `/ws/events` 连接后接收 `server_seq`、`type`、`data`。`data` 是校验后的 MQTT 载荷。`type` 为 alarm、state 或 device_status。序号随进程重启清零，应用按 `event_id` 关联告警。重连后通过 HTTP 补查历史。示例为精简的观测消息。

~~~json
{
  "server_seq": 42,
  "type": "state",
  "data": {
    "schema_version": "1.0",
    "event_id": "930e0c49-070c-4a63-af17-0b249af7c659",
    "device_id": "cam01",
    "timestamp": "2026-12-28T00:01:02Z",
    "pose_label": "unknown",
    "pose_conf": 0,
    "depth_score": null,
    "is_near": false,
    "alarm_level": "NONE",
    "armed": false
  }
}
~~~

视觉服务端口 8001 的 `/health` 和 `/healthz` 标明 `mode=bootstrap-stub`、`model_loaded=false`、`ready=false`。`/metrics` 返回目标 FPS、已处理帧数、后端和耗时占位，`/api/state` 初始为 unknown、NONE。真实推理与发布按 M2–M3 接入。
