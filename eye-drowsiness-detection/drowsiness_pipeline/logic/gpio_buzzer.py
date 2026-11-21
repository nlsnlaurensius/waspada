"""Optional Raspberry Pi GPIO output for a physical active buzzer module."""

from __future__ import annotations

from drowsiness_pipeline.logic.sensor_fusion import FusionResult


def buzzer_should_be_active(
    *,
    eye_alert: bool,
    fusion: FusionResult | None,
    fusion_required: bool,
) -> bool:
    """Match the buzzer to the active alert source used by the application."""
    if fusion_required:
        return fusion is not None and (fusion.drowsy or fusion.score >= 1.0)
    return eye_alert


class GpioBuzzer:
    """Switch an active buzzer module using a Raspberry Pi BCM GPIO pin."""

    def __init__(self, pin: int) -> None:
        try:
            from gpiozero import OutputDevice
        except ImportError as exc:
            raise RuntimeError(
                "GPIO buzzer needs gpiozero. Install gpiozero and its lgpio backend on the Raspberry Pi."
            ) from exc

        self._device = OutputDevice(pin, active_high=True, initial_value=False)
        self._active = False

    def set_active(self, active: bool) -> None:
        active = bool(active)
        if active == self._active:
            return
        if active:
            self._device.on()
        else:
            self._device.off()
        self._active = active
        print(f"[Buzzer] {'ON' if active else 'OFF'}", flush=True)

    def close(self) -> None:
        self._device.off()
        self._device.close()
        self._active = False
