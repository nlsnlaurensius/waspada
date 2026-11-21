import unittest

from drowsiness_pipeline.logic.sensor_fusion import FusionResult
from drowsiness_pipeline.logic.gpio_buzzer import buzzer_should_be_active


class GpioBuzzerPolicyTests(unittest.TestCase):
    def test_fusion_alert_activates_buzzer(self):
        result = FusionResult(1.0, True, True, True, True)
        self.assertTrue(
            buzzer_should_be_active(eye_alert=True, fusion=result, fusion_required=True)
        )

    def test_no_fresh_fusion_keeps_buzzer_off_in_combined_mode(self):
        self.assertFalse(
            buzzer_should_be_active(eye_alert=True, fusion=None, fusion_required=True)
        )

    def test_eye_only_mode_uses_eye_alert(self):
        self.assertTrue(
            buzzer_should_be_active(eye_alert=True, fusion=None, fusion_required=False)
        )
        self.assertFalse(
            buzzer_should_be_active(eye_alert=False, fusion=None, fusion_required=False)
        )


if __name__ == "__main__":
    unittest.main()
