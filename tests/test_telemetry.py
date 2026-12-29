import unittest
import tempfile
from pathlib import Path

from uav_monitoring.telemetry import TelemetrySample, TelemetrySeries


class TelemetrySeriesTests(unittest.TestCase):
    def test_strict_csv_detects_clock_reset_before_sorting(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "telemetry.csv"
            path.write_text("timestamp,latitude,longitude,altitude,roll,pitch,yaw\n"
                            "0,47,8,30,0,0,0\n0.08,47,8,30,0,0,0\n0.04,47,8,30,0,0,0\n")
            with self.assertRaisesRegex(ValueError, r"csv:4: .*strictly increase"):
                TelemetrySeries.from_csv(path, strict=True)
            self.assertAlmostEqual(TelemetrySeries.from_csv(path).interpolate(.06).timestamp, .06)

    def test_loads_sample_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"telemetry.csv"
            path.write_text("timestamp,latitude,longitude,altitude,roll,pitch,yaw\n0,47,8,30,0,0,0\n1,47,8,30,0,0,0\n")
            series = TelemetrySeries.from_csv(path)
        self.assertEqual(len(series), 2)
        self.assertEqual(series.first_timestamp, 0.0)
        self.assertEqual(series.last_timestamp, 1.0)

    def test_interpolation_yaw_wrap_and_no_extrapolation(self):
        series = TelemetrySeries([TelemetrySample(0,47,8,30,0,0,179),
                                  TelemetrySample(1,47.001,8.001,40,0,0,-179)])
        value = series.interpolate(.5, max_gap_s=.5)
        self.assertAlmostEqual(value.altitude,35)
        self.assertAlmostEqual(abs(value.yaw),180)
        with self.assertRaises(LookupError):
            series.interpolate(2)
        with self.assertRaises(LookupError):
            series.interpolate(.5,max_gap_s=.1)
        self.assertEqual(series.interpolate(0).timestamp,0)

    def test_duplicate_timestamps_rejected(self):
        value = TelemetrySample(0,47,8,30,0,0,0)
        with self.assertRaises(ValueError):
            TelemetrySeries([value,value])

    def test_interpolation_crosses_dateline(self):
        series = TelemetrySeries([
            TelemetrySample(0, 47, 179, 30, 0, 0, 0),
            TelemetrySample(1, 47, -179, 30, 0, 0, 0),
        ])
        self.assertAlmostEqual(abs(series.interpolate(0.5).longitude), 180)

    def test_interpolation_keeps_nonzero_attitude(self):
        series = TelemetrySeries([
            TelemetrySample(0, 47, 8, 30, 25, -15, 120),
            TelemetrySample(1, 47, 8, 30, 25, -15, 120),
        ])
        value = series.interpolate(0.5)
        self.assertAlmostEqual(value.roll, 25)
        self.assertAlmostEqual(value.pitch, -15)
        self.assertAlmostEqual(value.yaw, 120)

    def test_single_sample_only_supports_exact_time(self):
        value = TelemetrySample(0, 47, 8, 30, 0, 0, 0)
        series = TelemetrySeries([value])
        self.assertEqual(series.interpolate(0, max_gap_s=0), value)
        for timestamp in (-0.1, 0.1):
            with self.assertRaises(LookupError):
                series.interpolate(timestamp)

    def test_interpolation_checks_both_brackets(self):
        series = TelemetrySeries([
            TelemetrySample(0, 47, 8, 30, 0, 0, 0),
            TelemetrySample(1, 47, 8, 30, 0, 0, 0),
        ])
        with self.assertRaises(LookupError):
            series.interpolate(0.01, max_gap_s=0.5)

    def test_invalid_interpolation_arguments_rejected(self):
        series = TelemetrySeries([TelemetrySample(0, 47, 8, 30, 0, 0, 0)])
        for timestamp in (float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                series.interpolate(timestamp)
        for gap in (-1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                series.interpolate(0, max_gap_s=gap)

    def test_nearest_prefers_earlier_sample_on_tie(self):
        series = TelemetrySeries(
            [
                TelemetrySample(0.0, 30.0, 70.0, 40.0, 0.0, 0.0, 0.0),
                TelemetrySample(1.0, 31.0, 71.0, 40.0, 0.0, 0.0, 0.0),
            ]
        )
        self.assertEqual(series.nearest(0.5).timestamp, 0.0)

    def test_rejects_sample_outside_max_gap(self):
        series = TelemetrySeries(
            [TelemetrySample(0.0, 30.0, 70.0, 40.0, 0.0, 0.0, 0.0)]
        )
        with self.assertRaises(LookupError):
            series.nearest(1.0, max_gap_s=0.2)

    def test_rejects_invalid_coordinates(self):
        with self.assertRaises(ValueError):
            TelemetrySample(0.0, 91.0, 70.0, 40.0, 0.0, 0.0, 0.0)


if __name__ == "__main__":
    unittest.main()
