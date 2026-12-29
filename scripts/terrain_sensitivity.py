"""Analytic cross-section of a planar hillside. No simulator or surveyed terrain."""
import argparse
import math
from pathlib import Path

from dataset_generator.common import write_json
from uav_monitoring.geolocation import CameraModel, FlatGroundGeolocator
from uav_monitoring.telemetry import TelemetrySample


def experiment():
    camera = CameraModel(1000, 800, 500, 500, 500, 400)
    flat = FlatGroundGeolocator(camera)
    rows = []
    for altitude in (20, 50, 100):
        for tilt in (0, 15, 30, 45, 60):
            pose = TelemetrySample(0, 0, 0, altitude, 0, tilt, 0)
            for grade in (-.2, -.1, 0., .1, .2):
                # Independent triangle solution using the law of sines.
                angle, slope = math.radians(tilt), math.atan(grade)
                length = altitude * math.sin(angle) / math.cos(angle - slope)
                north = length * math.cos(slope)
                plane = FlatGroundGeolocator(camera, ground_gradient_ne=(grade, 0))
                estimate = plane.locate(500, 400, pose)
                rows.append(dict(agl_m=altitude, tilt_deg=tilt, rise_per_m=grade,
                                 reference_north_m=north,
                                 flat_bias_m=flat.locate(500, 400, pose).north_m - north,
                                 plane_error_m=math.hypot(estimate.north_m - north, estimate.east_m)))
    return dict(cases=rows, max_plane_error_m=max(r['plane_error_m'] for r in rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output file')
    write_json(args.output, experiment())
