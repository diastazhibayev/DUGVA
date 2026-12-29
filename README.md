# DUGVA

**Development of an Al-Based Framework for Detection, Tracking, and Geolocation of Ground Objects in UAV Video**

[Quick start](#quick-start) · [Flight review](#flight-review) · [Architecture](#architecture) · [Validation](#validation)

DUGVA helps you follow a vehicle through a drone recording and estimate where it was on the ground. Select a track in the local web app, jump to the corresponding frames and inspect the position estimates alongside the video.

## Quick start

Use Python 3.11 or 3.12. The following commands run from the repository root in Bash or WSL.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]" -r framework_v2/edge_requirements.txt
python framework_v2/workspace.py --open --model /path/to/yolo11n.pt --classes 2,3,5,7
```

Replace the model path with a trusted local checkpoint. The class IDs above select cars, motorcycles, buses and trucks for COCO weights. For a VisDrone checkpoint with zero-based labels, use `--classes 3,4,5,8` for cars, vans, trucks and buses.

The app listens on [127.0.0.1:8791](http://127.0.0.1:8791). Select **Choose a recording → Video only → Check inputs → Process flight** to review your first video. The local library lives in `framework_v2/.work/my_flights`. Press Ctrl+C in the terminal to stop the server.

## Flight review

| Available inputs | Mode | What you can inspect |
| --- | --- | --- |
| Video | **Video only** | Boxes, track IDs and timestamps |
| Video and surveyed ground points | **Calibrate area** | Local X and Y in metres after calibration checks |
| Video, timing, camera calibration, height and orientation | **Relative to the drone** | Ground offsets from the aircraft at each instant |
| The above plus aircraft latitude and longitude | **GPS and flight telemetry** | Estimated geographic positions on a map |

A drone-relative offset has a moving origin. To reconstruct a vehicle's route on a fixed map, use a surveyed area or synchronized aircraft positions.

## Architecture

```mermaid
flowchart LR
    A[Video frames] --> B[YOLO detection]
    B --> C[BoT-SORT tracking]
    A --> D[Frame timestamps]
    E[Flight log] --> F[Pose interpolation]
    D --> F
    C --> G[Frame coordinator]
    F --> G
    H[Camera calibration] --> I[Ground projection]
    G --> I
    G --> J[(Session store)]
    I --> J
    J --> K[Web review]
```

The [event engine](framework_v2/uav_events/engine.py) lets vision and pose processing run concurrently. One coordinator joins results by frame and commits them in order. The [session store](framework_v2/uav_events/store.py) supports later inspection and replay.

| Directory | Start here for |
| --- | --- |
| [framework_v2](framework_v2/) | Flight library, event processing and browser interface |
| [src/uav_monitoring](src/uav_monitoring/) | Camera geometry, telemetry, tracking and command-line processing |
| [simulation](simulation/) | Gazebo plugins and Blender rendering |
| [configs](configs/) and [scripts](scripts/) | Experiment settings, benchmarks and scoring |
| [tests](tests/) and [framework_v2/tests](framework_v2/tests/) | Component tests and regression checks |

## Validation

Run these checks without flight recordings or neural network weights after installation.

```bash
python -m pytest -q tests/test_geolocation.py tests/test_telemetry.py
PYTHONPATH=framework_v2 python -m unittest discover -s framework_v2/tests -p test_engine.py
```

The research workflow evaluates detection and identity continuity on VisDrone, vehicle positions on AGI-Coop and the full pipeline in controlled Gazebo/PX4 flights rendered with Blender. AGI-Coop calibration uses vehicle annotations, so its position comparisons cannot establish accuracy against independent GPS measurements.

For a new flight, check timing and camera orientation before interpreting distances. Report how often a target receives a valid position alongside the error on matched observations. A low error on a few visible frames can hide long gaps in a track.

Recordings, model weights, experiment archives and academic documents are kept outside this repository. Replay tools and tests that verify archived results require those local files.
