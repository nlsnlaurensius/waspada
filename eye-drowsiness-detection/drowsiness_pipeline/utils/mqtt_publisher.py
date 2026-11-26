"""Publish detector status under the Raspberry Pi's hardware serial number."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from drowsiness_pipeline.logic.sensor_fusion import EcgSample, FsrSample, FusionResult, SensorFrame


def read_raspi_serial() -> str:
    """Read the Pi serial used as RaspiUniqueID in the dashboard."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("serial") and ":" in line:
                serial = line.split(":", 1)[1].strip()
                if serial and all(char in "0123456789abcdefABCDEF" for char in serial):
                    return serial
    device_tree = Path("/proc/device-tree/serial-number")
    if device_tree.exists():
        serial = device_tree.read_text(encoding="utf-8").strip("\x00\n ")
        if serial and all(char in "0123456789abcdefABCDEF" for char in serial):
            return serial
    raise RuntimeError("Raspberry Pi serial not found in /proc/cpuinfo or device tree")


class MqttPublisher:
    def __init__(
        self,
        latitude: float,
        longitude: float,
        host: str = "broker.hivemq.com",
        port: int = 8883,
        raspi_id: str | None = None,
    ) -> None:
        import paho.mqtt.client as mqtt

        self.latitude = latitude
        self.longitude = longitude
        self.raspi_id = raspi_id or read_raspi_serial()
        if not self.raspi_id or not all(c.isalnum() or c in "_-" for c in self.raspi_id):
            raise ValueError("Raspberry Pi ID contains unsupported characters")
        self.topic = f"/waspada/logs/{self.raspi_id}"
        self._client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self._client.tls_set()
        self._client.connect(host, port, keepalive=60)
        self._client.loop_start()

    def publish(self, drowsy: bool, *, fusion: FusionResult | None = None,
                frame: SensorFrame | None = None,
                ecg_sample: EcgSample | None = None,
                fsr_sample: FsrSample | None = None) -> None:
        data = {
            "latitude": self.latitude,
            "longitude": self.longitude,
            "drowsy": drowsy,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if fusion is not None and frame is not None:
            data["signals"] = {
                "ear": {"drowsy": fusion.ear_flag, "weight": 0.50},
                "ecg": {"drowsy": fusion.ecg_flag, "weight": 0.30,
                        "source": "fsr_demo_proxy", "state": frame.ecg_state},
                "fsr": {"drowsy": fusion.fsr_flag, "weight": 0.20,
                        "left_mv": frame.left_mv, "right_mv": frame.right_mv,
                        "left_state": frame.left_state, "right_state": frame.right_state},
                "score": fusion.score,
            }
        elif ecg_sample is not None or fsr_sample is not None:
            signals = {}
            if ecg_sample is not None:
                signals["ecg"] = {
                    "raw_mv": ecg_sample.raw_mv,
                    "lo_plus": ecg_sample.lo_plus,
                    "lo_minus": ecg_sample.lo_minus,
                    "source": "ad8232_raw",
                }
            if fsr_sample is not None:
                signals["fsr"] = {
                    "left_mv": fsr_sample.left_mv,
                    "right_mv": fsr_sample.right_mv,
                    "source": "fsr_raw",
                }
            data["signals"] = signals
        payload = json.dumps(data)
        result = self._client.publish(self.topic, payload, qos=1, retain=False)
        if result.rc != 0:
            raise RuntimeError(f"MQTT publish failed with code {result.rc}")

    def close(self) -> None:
        self._client.loop_stop()
        self._client.disconnect()
