# DUGVA

**Development of an Al-Based Framework for Detection, Tracking, and Geolocation of Ground Objects in UAV Video**

[Quick start](#quick-start) · [Flight review](#flight-review) · [Architecture](#architecture) · [Validation](#validation)

DUGVA helps you follow a vehicle through a drone recording and estimate where it was on the ground. Select a track in the local web app, jump to the corresponding frames and inspect the position estimates alongside the video.

## Quick start

Use Bash on Linux or Ubuntu in WSL with Git, Python 3.11 or 3.12 and the matching `venv` package. The first install needs internet access. On Ubuntu 24.04 the prerequisites are `git python3 python3-venv libgl1 libglib2.0-0t64`.

```bash
git clone https://github.com/diastazhibayev/DUGVA.git
cd DUGVA
bash scripts/setup_cpu.sh
bash scripts/start_cpu.sh
```

Setup creates `.venv-dugva`, installs CPU builds of PyTorch and torchvision, and checks the [official YOLO11n checkpoint](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) against the SHA-256 digest in [prepare_demo.py](scripts/prepare_demo.py). Demo files stay in `framework_v2/.work/demo_inputs/`. If you already have the checkpoint, place it there as `yolo11n.pt` before setup.

Open [127.0.0.1:8791](http://127.0.0.1:8791) if the browser does not open automatically. Press Ctrl+C to stop the server. For subsequent launches, run just `bash scripts/start_cpu.sh`. The local library lives in `framework_v2/.work/my_flights`.

### Try a recording

1. Select **Choose a recording** and open `bus.mp4` from the demo folder. On Linux, press Ctrl+H to show the hidden `.work` folder. In WSL, run `wslpath -w "$PWD/framework_v2/.work/demo_inputs"` from the repository root and paste the resulting path into the Windows file picker.
2. Select **Video only → Check inputs → Process flight → Open result**. Look for one bus across ten frames. The track has no GPS coordinates yet.
3. Return to the library and select **Add telemetry** on that recording. Choose **GPS and flight telemetry**, attach `telemetry.csv` and select **Fixed nadir · field of view**. Enter 75° horizontal and 90° vertical. Keep the clock offset at 0 seconds and maximum gap at 0.5 seconds.
4. Confirm the demo settings, select **Check inputs → Reproject** and open the new result. Under **Export**, download **Observation table**. The CSV should contain latitude and longitude for all ten frames.

The clip repeats the Ultralytics bus photo. The telemetry describes a stationary aircraft at 50 m above ground. These artificial inputs exercise the workflow and cannot measure real-world accuracy.

### Bring your own video

Choose your recording instead of `bus.mp4`. Start with **Video only** unless you have matching telemetry or ground control points. Never reuse the demo telemetry or camera angles on a real flight.

The default COCO class IDs `2,3,5,7` select cars, motorcycles, buses and trucks. To use a trusted local VisDrone checkpoint with zero-based labels for cars, vans, trucks and buses, run the following command from the repository root after setup.

```bash
.venv-dugva/bin/python framework_v2/workspace.py --open --model /path/to/best.pt --classes 3,4,5,8
```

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

Run the public checks from the repository root. They need no flight recordings or neural network weights. The test reports identify skipped checks for missing archives and optional integrations.

```bash
source .venv-dugva/bin/activate
python -m pytest -q tests
python framework_v2/check.py
```

Use `python -m pytest -q tests -m 'not archive'` to exclude archived results even when present. For an audit with the original files available, run `DUGVA_REQUIRE_ARCHIVES=1 python -m pytest -q tests -m archive` and `python framework_v2/check.py --full`. These commands require the research archive under `docs/results/`, including the optional Berlin, Kim and POWDER studies under `public_geolocation/`. The full workspace check also requires the local flight 707 recording and model. Missing evidence causes an audit failure.

The research workflow evaluates detection and identity continuity on VisDrone, vehicle positions on AGI-Coop and the full pipeline in controlled Gazebo/PX4 flights rendered with Blender. AGI-Coop calibration uses vehicle annotations, so its position comparisons cannot establish accuracy against independent GPS measurements.

For a new flight, check timing and camera orientation before interpreting distances. Report how often a target receives a valid position alongside the error on matched observations. A low error on a few visible frames can hide long gaps in a track.

Recordings, model weights, experiment archives and academic documents are kept outside this repository. Replay tools and tests that verify archived results require those local files.
