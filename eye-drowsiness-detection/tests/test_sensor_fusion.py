import unittest

from drowsiness_pipeline.logic.sensor_fusion import (
    calculate_fusion,
    parse_ecg_sample,
    parse_fsr_sample,
    parse_sensor_frame,
)


class SensorFusionTests(unittest.TestCase):
    def test_uart_frame_and_three_channel_score(self):
        frame = parse_sensor_frame(b"F,7973,142,142,0,0,0\n")
        self.assertIsNotNone(frame)
        result = calculate_fusion(True, frame)
        self.assertAlmostEqual(result.score, 1.0)
        self.assertTrue(result.drowsy)
        self.assertTrue(result.ecg_flag)
        self.assertTrue(result.fsr_flag)

    def test_closed_eyes_with_both_hands_held_does_not_cross_threshold(self):
        frame = parse_sensor_frame(b"F,7197,3139,3106,1,1,1\n")
        self.assertIsNotNone(frame)
        result = calculate_fusion(True, frame)
        self.assertAlmostEqual(result.score, 0.5)
        self.assertFalse(result.drowsy)

    def test_weaker_ecg_channel_contributes_to_score(self):
        frame = parse_sensor_frame(b"F,7198,2400,2300,1,1,2\n")
        self.assertIsNotNone(frame)
        result = calculate_fusion(False, frame)
        self.assertAlmostEqual(result.score, 0.3)
        self.assertTrue(result.ecg_flag)
        self.assertFalse(result.fsr_flag)

    def test_invalid_frame_is_rejected(self):
        self.assertIsNone(parse_sensor_frame(b"F,1,142,142\n"))
        self.assertIsNone(parse_sensor_frame(b"F,1,4000,142,0,0,0\n"))
        self.assertIsNone(parse_sensor_frame(b"F,1,142,142,0,0,3\n"))

    def test_real_ecg_and_fsr_uart_records_parse_as_separate_inputs(self):
        ecg = parse_ecg_sample(b"E,501,1650,0,0\n")
        fsr = parse_fsr_sample(b"F,77,2780,3020\n")
        self.assertEqual((ecg.sequence, ecg.raw_mv, ecg.lo_plus, ecg.lo_minus), (501, 1650, 0, 0))
        self.assertEqual((fsr.sequence, fsr.left_mv, fsr.right_mv), (77, 2780, 3020))

    def test_malformed_raw_uart_records_are_rejected(self):
        self.assertIsNone(parse_ecg_sample(b"E,1,4000,0,0\n"))
        self.assertIsNone(parse_ecg_sample(b"E,1,1200,2,0\n"))
        self.assertIsNone(parse_fsr_sample(b"F,1,142,142,1,1,1\n"))
        self.assertIsNone(parse_fsr_sample(b"F,1,-1,142\n"))


if __name__ == "__main__":
    unittest.main()
