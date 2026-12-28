"""Check the Compose stack and optionally inject one duplicate alarm pair."""

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
http = build_opener(ProxyHandler({}))


def compose(*args: str, payload: bytes | None = None) -> str:
    result = subprocess.run(
        ["docker", "compose", *args],
        cwd=ROOT,
        input=payload,
        stdout=subprocess.PIPE,
        timeout=15,
        check=True,
    )
    return result.stdout.decode().strip()


def get(url: str):
    with http.open(url, timeout=5) as response:
        return json.load(response)


def check_publish(base: str, config: dict) -> None:
    if not config["is_armed"]:
        raise SystemExit("当前已撤防。请在布防后执行 --publish。")
    settings = json.loads(compose("config", "--format", "json"))
    env = settings["services"]["control-api"]["environment"]
    prefix = env["MQTT_EVENT_TOPIC_PREFIX"].strip("/")
    event_id = str(uuid4())
    device = "smoke-" + event_id[:8]
    event = {
        "schema_version": "1.0",
        "event_id": event_id,
        "device_id": device,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "pose_label": "fall",
        "pose_conf": 0.92,
        "depth_score": None,
        "is_near": False,
        "alarm_level": "HIGH",
        "armed": True,
        "config_version": config["config_version"],
        "model_version": "smoke",
    }
    line = json.dumps(event).encode() + b"\n"
    compose(
        "exec",
        "-T",
        "mqtt-broker",
        "mosquitto_pub",
        "-q",
        "1",
        "-l",
        "-t",
        f"{prefix}/{device}/event",
        payload=line * 2,
    )
    deadline = time.monotonic() + 6
    while time.monotonic() < deadline:
        history = get(f"{base}/api/alarms?device_id={device}")
        if history["total"]:
            if history["total"] != 1 or history["items"][0]["event_id"] != event_id:
                raise SystemExit(f"重复消息或事件编号校验失败 {event_id}")
            print(f"已验证 MQTT 写入和去重，测试告警 {event_id}")
            return
        time.sleep(0.2)
    raise SystemExit(f"等待告警超时，请核对控制服务日志 {event_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="检查本机 Compose 服务")
    parser.add_argument(
        "--publish", action="store_true", help="写入一条模拟告警并触发反馈"
    )
    args = parser.parse_args()
    base = "http://" + compose("port", "web-console", "80")
    with http.open(base, timeout=5) as response:
        if b"DepthOps" not in response.read():
            raise SystemExit("控制台主页校验失败")
    health = get(base + "/api/health")
    if health["status"] != "ok" or not health["mqtt_connected"]:
        raise SystemExit("控制 API 或 MQTT 连接异常")
    config = get(base + "/api/config")
    vision_base = "http://" + compose("port", "vision-service", "8001")
    vision = get(vision_base + "/health")
    if vision["status"] != "ok":
        raise SystemExit("视觉服务健康检查失败")
    print(
        f"控制台 {base}，MQTT 已连接，配置版本 {config['config_version']}，视觉模式 {vision['mode']}"
    )
    if args.publish:
        check_publish(base, config)


if __name__ == "__main__":
    main()
