"""Controlled perturbations and nonlinear Monte Carlo checks of the NE ellipse."""
import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np

from scripts.evaluate_geometry import evaluate
from uav_monitoring.geolocation import CameraModel, FlatGroundGeolocator
from uav_monitoring.telemetry import TelemetrySample, TelemetrySeries
from uav_monitoring.uncertainty import CHI2_95, Noise, estimate, project

HEIGHTS = (20, 30, 50, 75, 100, 150)
TILTS = (0, 15, 30, 45, 60)
POINTS = [(u, v) for u in (0, 500, 999) for v in (0, 400, 799)]
ANGLES = (.1, .5, 1, 2, 5)
PIXELS = (1, 2, 5, 10, 20)
STEPS = dict(u_px=PIXELS, v_px=PIXELS, height_m=(.5, 1, 2, 5),
             roll_deg=ANGLES, pitch_deg=ANGLES, yaw_deg=ANGLES)


def sweep(geo):
    for h in HEIGHTS:
        for tilt in TILTS:
            pose = TelemetrySample(0, 0, 0, h, 0, tilt, 0)
            for u, v in POINTS:
                case = dict(height_m=h, tilt_deg=tilt, u=u, v=v)
                try:
                    base = project(geo, u, v, pose, np.zeros(6))
                except ValueError:
                    yield dict(case, status='invalid_reference')
                    continue
                for i, (field, steps) in enumerate(STEPS.items()):
                    for value in steps:
                        for sign in (-1, 1):
                            delta = sign*value
                            row = dict(case, parameter=field, delta=delta)
                            try:
                                error = project(geo, u, v, pose, np.eye(6)[i]*delta)-base
                                yield dict(row, status='ok', error_m=float(np.linalg.norm(error)),
                                           delta_ne_m=error.tolist())
                            except ValueError:
                                yield dict(row, status='invalid_perturbation')


def monte_carlo(geo, pose, u, v, speed, noise, rng, draws):
    rate = np.array([speed, 0.])
    prediction = estimate(geo, u, v, pose, noise, rate=rate)
    inverse = np.linalg.inv(prediction['covariance_ne_m2'])
    reference = project(geo, u, v, pose, np.zeros(6))
    errors = []
    for delta in rng.normal(size=(draws, 9))*list(vars(noise).values()):
        try:
            shifted = project(geo, u, v, pose, delta[:6])
        except ValueError:
            continue
        errors.append(shifted-reference+delta[6:8]+rate*delta[8])
    result = dict(height_m=pose.altitude, tilt_deg=pose.pitch, u=u, v=v, speed_m_s=speed,
                  predicted=prediction, valid=len(errors), rejected=draws-len(errors))
    if errors:
        e = np.asarray(errors)
        distances = np.linalg.norm(e, axis=1)
        result.update(empirical_rms_m=float(np.sqrt(np.mean(distances**2))),
                      p90_m=float(np.percentile(distances, 90)),
                      fraction_95=float(np.mean(np.sum((e @ inverse)*e, axis=1) <= CHI2_95)))
    return result


def timing_sweep(geo):
    """Fixed frame, delayed telemetry. Compare interpolation to independent planar motion."""
    radius = 6378137*(1-6.69437999014e-3)
    for speed in (0, 5, 10, 15, 20):
        for yaw_rate in (0, 30):
            series = TelemetrySeries([
                TelemetrySample(t, math.degrees(speed*t/radius), 0, 100, 0, 0, yaw_rate*t)
                for t in np.linspace(-.3, .3, 13)])
            for ms in (-250,-100,-50,-25,-10,10,25,50,100,250):
                dt = ms/1000
                loc = geo.locate(750, 400, series.interpolate(dt))
                ne = [math.radians(loc.latitude)*radius, math.radians(loc.longitude)*6378137-50]
                angle = math.radians(yaw_rate*dt)
                expected = [speed*dt-50*math.sin(angle), 50*(math.cos(angle)-1)]
                yield dict(speed_m_s=speed, yaw_rate_deg_s=yaw_rate, shift_ms=ms,
                           delta_ne_m=ne, error_m=math.hypot(*ne),
                           analytic_residual_m=math.dist(ne, expected))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--noise', type=Path, default=Path('configs/uncertainty_example.json'))
    parser.add_argument('--draws', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=303)
    args = parser.parse_args()
    if args.draws <= 0:
        parser.error('draws must be positive')
    noise = Noise.load(args.noise)
    geo = FlatGroundGeolocator(CameraModel(1000, 800, 500, 500, 500, 400))
    rng = np.random.default_rng(args.seed)
    args.output.mkdir(parents=True)
    counts = {}
    with (args.output/'sweep.jsonl').open('x') as out:
        for row in sweep(geo):
            status = row['status']
            counts[status] = counts.get(status, 0)+1
            out.write(json.dumps(row, allow_nan=False)+'\n')
    timing = list(timing_sweep(geo))
    checks = [monte_carlo(geo, TelemetrySample(0, 0, 0, h, 0, tilt, 0),
                          u, v, 10, noise, rng, args.draws)
              for h in (20, 75, 150) for tilt in (0, 30, 60) for u, v in [(500,400),(900,600)]]
    report = dict(seed=args.seed, draws_per_case=args.draws, sigmas=vars(noise),
                  camera=asdict(geo.camera), geometry=evaluate(), counts=counts,
                  timing=timing, monte_carlo=checks)
    (args.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
