from __future__ import annotations

import json
from typing import Any


class MqttPublisher:
    def __init__(
        self,
        host: str,
        port: int,
        topic_prefix: str,
        device_id: str,
        qos: int = 1,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        prefix = str(topic_prefix).strip("/")
        self.topic_prefix = prefix or "guard"
        self.device_id = str(device_id)
        self.qos = int(qos)
        self._client = None
        self._connected = False
        self.last_error: str | None = None

    @property
    def connected(self) -> bool:
        return bool(self._connected)

    @property
    def event_topic(self) -> str:
        return f"{self.topic_prefix}/{self.device_id}/event"

    @property
    def heartbeat_topic(self) -> str:
        return f"{self.topic_prefix}/{self.device_id}/heartbeat"

    def _on_connect(
        self, client, userdata, flags, reason_code, properties=None
    ) -> None:
        failed = getattr(reason_code, "is_failure", None)
        if failed is None:
            failed = reason_code != 0
        self._connected = not bool(failed)
        if self._connected:
            self.last_error = None
        else:
            self.last_error = f"mqtt_connect_refused: {reason_code}"

    def _on_disconnect(self, *args) -> None:
        self._connected = False

    def connect(self) -> bool:
        try:
            import paho.mqtt.client as mqtt
        except Exception as exc:
            self.last_error = f"paho_import_failed: {exc}"
            self._connected = False
            return False
        try:
            client_kwargs = {
                "client_id": f"vision-{self.device_id}",
                "protocol": mqtt.MQTTv311,
            }
            try:
                client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, **client_kwargs)
            except (AttributeError, TypeError):
                client = mqtt.Client(**client_kwargs)
            client.on_connect = self._on_connect
            client.on_disconnect = self._on_disconnect
            client.reconnect_delay_set(1, 30)
            self._client = client
            client.connect_async(self.host, self.port, keepalive=30)
            client.loop_start()
            return True
        except Exception as exc:
            self.last_error = f"mqtt_connect_failed: {exc}"
            self._connected = False
            return False

    start = connect

    def _publish(
        self, topic: str, payload: dict[str, Any], retain: bool = False
    ) -> bool:
        try:
            data = json.dumps(
                payload, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            self.last_error = f"mqtt_encode_failed: {exc}"
            return False
        client = self._client
        if client is None or not self._connected:
            if self.last_error is None:
                self.last_error = "mqtt_not_connected"
            return False
        try:
            info = client.publish(topic, data, qos=self.qos, retain=retain)
            if info is None or getattr(info, "rc", 0) != 0:
                self.last_error = f"mqtt_publish_failed: rc={getattr(info, 'rc', None)}"
                return False
            self.last_error = None
            return True
        except Exception as exc:
            self.last_error = f"mqtt_publish_failed: {exc}"
            return False

    def publish_event(self, event: dict[str, Any]) -> bool:
        return self._publish(self.event_topic, event, retain=False)

    def publish_heartbeat(self, payload: dict[str, Any]) -> bool:
        return self._publish(self.heartbeat_topic, payload, retain=False)

    def stop(self) -> None:
        client = self._client
        self._client = None
        self._connected = False
        if client is None:
            return
        try:
            client.loop_stop()
        except Exception:
            pass
        try:
            client.disconnect()
        except Exception:
            pass
