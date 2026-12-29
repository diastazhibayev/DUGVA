"""Portable checks of frame links, six projections and sequence metrics for 707/06."""
from collections import Counter
import hashlib
import json
import math
from statistics import fmean, quantiles
import unittest

if __package__:
    from .test_flight_supplement import identity_and_hota, load
else:
    from test_flight_supplement import identity_and_hota, load


def iou(a, b):
    def area(box):
        x, y, right, bottom = box
        return max(0, right-x)*max(0, bottom-y)
    overlap = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return overlap/(area(a)+area(b)-overlap)


def centre(box):
    return [(x+y)*.5 for x, y in zip(box[:2], box[2:], strict=True)]


def subtract(a, b):
    return [x-y for x, y in zip(a, b, strict=True)]


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def mse(vectors):
    return fmean(dot(v, v) for v in vectors)


def rotate(x, y, degrees):
    theta = math.radians(degrees)
    c, s = math.cos(theta), math.sin(theta)
    return x*c-y*s, x*s+y*c


def scales(lat):
    """WGS84 metres per radian of longitude and latitude."""
    phi = math.radians(lat)
    e2 = 6.69437999014e-3
    d = 1-e2*math.sin(phi)**2
    radius = 6378137/math.sqrt(d)
    return radius*math.cos(phi), radius*(1-e2)/d


def px4_projection(uv, pose, origin):
    """Rotate FRD about each axis in turn and change the WGS84 tangent origin."""
    x, y, z = -uv[1], uv[0], 1.
    y, z = rotate(y, z, pose["roll"])
    z, x = rotate(z, x, pose["pitch"])
    north, east = rotate(x, y, pose["yaw"])
    e, n = scales(pose["latitude"])
    e0, n0 = scales(origin["latitude"])
    k = pose["altitude"]/z
    return [(math.radians(pose["longitude"]-origin["longitude"]) + east*k/e)*e0,
            (math.radians(pose["latitude"]-origin["latitude"]) + north*k/n)*n0]


class Study707(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load("study_707")
        cls.frames = cls.data["frames"]
        cls.transfer = load("flight_transfer")
        cls.ref, = cls.transfer["test"]
        cls.bias = load("bias_fit")
        cls.rows = [r for f in cls.frames for r in f["targets"].values()]
        cls.accepted = [r for r in cls.rows if r["accepted"]]

    def test_recording_and_profile(self):
        for key, published in (("flight_transfer", self.transfer), ("bias_fit", self.bias)):
            raw = json.dumps(published, sort_keys=True, allow_nan=False).encode()
            self.assertEqual(self.data["source_json_sha256"][key], hashlib.sha256(raw).hexdigest())
        self.assertEqual(self.data["domain"], "simulation")
        self.assertEqual((self.data["seed"], self.data["scenario"]), (707, "06"))
        self.assertEqual(self.data["profile"], self.transfer["fit"]["profile"])
        self.assertEqual(self.data["profile"], self.bias["settings"])
        self.assertEqual(self.data["decoded_pixels_sha256"], self.ref["pixels"])
        self.assertEqual(self.data["telemetry_sha256"], self.ref["telemetry"])
        hashes = self.data["source_sha256"]
        for filename in ("ground_truth.jsonl", "telemetry_raw.jsonl", "frame_mapping.jsonl",
                         "calibration.json", "car.dae", "targets.jsonl", "evaluation_raw.json"):
            digest, = [v for k, v in hashes.items() if k.endswith("/"+filename)]
            self.assertRegex(digest, "^[0-9a-f]{64}$")
        self.assertEqual(len(self.frames), 300)
        self.assertEqual(len(self.rows), 600)
        self.assertEqual(len(self.accepted), 574)
        self.assertEqual(len(self.accepted), self.data["summary"]["common_count"])
        self.assertEqual(Counter(r["status"] for r in self.rows), self.ref["observations"])
        for i, frame in enumerate(self.frames):
            self.assertEqual(frame["frame_id"], i)
            self.assertEqual(set(frame["targets"]), {"car_01", "car_02"})
            self.assertAlmostEqual(frame["px4"]["timestamp"], i/10)
            self.assertAlmostEqual(frame["capture_sim_s"], self.frames[0]["capture_sim_s"]+i/10)

    def test_unique_spatial_links_and_tracking(self):
        overlaps = []
        canonical = self.data["canonical_ids"]
        self.assertEqual(canonical, self.ref["stages"]["canonical_ids"])
        self.assertEqual(len(set(canonical.values())), 2)
        for f in self.frames:
            raw = f["yolo"]
            tracks = {tid: (score, box) for tid, score, box in f["botsort"]}
            self.assertEqual(len(tracks), len(f["botsort"]))
            gt = {name: row["box"] for name, row in f["targets"].items()}
            for box in [*gt.values(), *(b for _, b in raw), *(b for _, b in tracks.values())]:
                self.assertTrue(0 <= box[0] < box[2] <= 640 and 0 <= box[1] < box[3] <= 360)
            overlaps.append([list(gt), list(tracks), [[iou(g, b) for _, b in tracks.values()]
                                                       for g in gt.values()]])
            self.assertEqual(f["overlap"], overlaps[-1])
            seen_raw, seen_ids = [], []
            for name, row in f["targets"].items():
                matches = [i for i, (_, box) in enumerate(raw) if iou(gt[name], box) >= .25]
                ids = [tid for tid, (_, box) in tracks.items() if iou(gt[name], box) >= .25]
                self.assertEqual(row["accepted"], bool(matches))
                self.assertEqual(row["accepted"], bool(ids))
                self.assertEqual(row["accepted"], row["status"] == "located")
                if not matches:
                    self.assertNotIn("track_id", row)
                    self.assertNotIn("yolo_index", row)
                    continue
                self.assertEqual(matches, [row["yolo_index"]])
                self.assertEqual(ids, [row["track_id"]])
                self.assertEqual(ids, [canonical[name]])
                seen_raw += matches
                seen_ids += ids
                score, before = raw[matches[0]]
                confidence, after = tracks[ids[0]]
                self.assertEqual(score, confidence)
                self.assertEqual([k for k, (_, box) in tracks.items() if iou(box, before) >= .5], ids)
                self.assertEqual(row["box_iou"], iou(before, after))
            self.assertCountEqual(seen_ids, list(tracks))
            self.assertCountEqual(seen_raw, range(len(raw)))
        self.assertEqual(self.data["summary"]["min_box_iou"], min(r["box_iou"] for r in self.accepted))
        identity, hota = identity_and_hota(overlaps)
        self.assertEqual(self.data["tracking"], self.ref["tracking"])
        self.assertAlmostEqual(identity, self.ref["tracking"]["IDF1"], places=12)
        self.assertAlmostEqual(hota, self.ref["tracking"]["HOTA"], places=12)

    def test_six_projections_from_pixels_and_poses(self):
        cal = self.data["calibration"]
        k = cal["K"]
        for f in self.frames:
            position, rotation = f["camera_enu_m"], f["camera_flu_to_enu"]
            tracks = {tid: box for tid, _, box in f["botsort"]}
            for row in f["targets"].values():
                truth = row["ground_en_m"]
                offset = subtract([*truth, 0], position)
                forward, left, up = (dot(column, offset) for column in zip(*rotation, strict=True))
                pixels = {"oracle": [-left/forward, -up/forward]}
                if row["accepted"]:
                    for source, box in (("yolo", f["yolo"][row["yolo_index"]][1]),
                                        ("botsort", tracks[row["track_id"]])):
                        pixels[source] = [(p-k[i][2])/k[i][i] for i, p in enumerate(centre(box))]
                errors = row["errors_en_m"]
                self.assertEqual(set(errors), {p+"_"+s for p in pixels for s in ("px4", "oracle")})
                for key, (u, v) in pixels.items():
                    ray = [dot(axis, [1., -u, -v]) for axis in rotation]
                    self.assertLess(ray[2], 0)
                    hit = [position[i]-ray[i]*position[2]/ray[2] for i in range(2)]
                    px4 = px4_projection([u, v], f["px4"], cal["origin"])
                    self.assertLess(math.dist(errors[key+"_oracle"], subtract(hit, truth)), 1e-12)
                    self.assertLess(math.dist(errors[key+"_px4"], subtract(px4, truth)), 1e-8)

    def test_common_population_and_tolerances(self):
        stats = self.data["summary"]["metrics"]
        self.assertEqual(stats["botsort_px4"], self.bias["development"]["transfer_707_06_attempt_001"])
        self.assertEqual(set(stats), {p+"_"+s for p in ("oracle", "yolo", "botsort") for s in ("oracle", "px4")})
        for key, summary in stats.items():
            vectors = [r["errors_en_m"][key] for r in self.accepted]
            mean = [fmean(axis) for axis in zip(*vectors, strict=True)]
            distances = [math.hypot(*v) for v in vectors]
            centered = [subtract(v, mean) for v in vectors]
            self.assertEqual(summary["expected"], len(self.rows))
            self.assertLess(math.dist(summary["mean_en_m"], mean), 1e-12)
            self.assertAlmostEqual(summary["rmse_m"], math.sqrt(mse(vectors)), places=12)
            self.assertAlmostEqual(summary["centered_rms_m"], math.sqrt(mse(centered)), places=12)
            self.assertAlmostEqual(summary["bias_mse_share"], dot(mean, mean)/mse(vectors), places=12)
            p95 = quantiles(distances, n=100, method="inclusive")[94]
            self.assertAlmostEqual(summary["p95_m"], p95, places=12)
            self.assertEqual(summary["within_05_m"], sum(d <= .5 for d in distances))
            self.assertEqual(summary["within_1_m"], sum(d <= 1 for d in distances))
        for r in self.rows:
            distance = math.hypot(*r["errors_en_m"]["botsort_px4"]) if r["accepted"] else math.inf
            self.assertEqual(r["within_05_m"], distance <= .5)
            self.assertEqual(r["within_1_m"], distance <= 1)
        self.assertEqual(sum(r["within_05_m"] for r in self.rows), 1)
        self.assertEqual(sum(r["within_1_m"] for r in self.rows), 574)

    def test_table_and_paired_differences(self):
        report = self.data["summary"]
        legacy = self.ref["projection"]
        self.assertEqual(legacy["common_count"], len(self.accepted))
        for mode, rmse in legacy["common_rmse_m"].items():
            key = mode.replace("_pixel", "").replace("_pose", "").replace("detector", "botsort")
            common = [r["errors_en_m"][key] for r in self.accepted]
            available = [r["errors_en_m"][key] for r in self.rows if key in r["errors_en_m"]]
            self.assertAlmostEqual(math.sqrt(mse(common)), rmse, places=14)
            self.assertEqual(legacy["available"][mode]["valid_count"], len(available))
            self.assertAlmostEqual(math.sqrt(mse(available)), legacy["available"][mode]["rmse_m"], places=14)
        for pose in ("px4", "oracle"):
            before = [r["errors_en_m"]["yolo_"+pose] for r in self.accepted]
            after = [r["errors_en_m"]["botsort_"+pose] for r in self.accepted]
            change = report["botsort_minus_yolo"][pose]
            delta = [subtract(b, a) for a, b in zip(before, after, strict=True)]
            self.assertAlmostEqual(change["delta_rmse_m"], math.sqrt(mse(after))-math.sqrt(mse(before)), places=14)
            self.assertAlmostEqual(change["rms_shift_m"], math.sqrt(mse(delta)), places=14)
            better = sum(dot(b, b) < dot(a, a) for a, b in zip(before, after, strict=True))
            self.assertEqual(change["smaller_error_count"], better)

    def test_vector_decomposition(self):
        pose = [r["errors_en_m"]["oracle_px4"] for r in self.accepted]
        mean = [fmean(axis) for axis in zip(*pose, strict=True)]
        legacy = self.ref["projection"]
        self.assertLess(math.dist(mean, legacy["pose_mean_en_m"]), 1e-12)
        for source in ("yolo", "botsort"):
            full = [r["errors_en_m"][source+"_px4"] for r in self.accepted]
            increment = [subtract(f, p) for f, p in zip(full, pose, strict=True)]
            product = fmean(dot(p, d) for p, d in zip(pose, increment, strict=True))
            mean_step = [fmean(axis) for axis in zip(*increment, strict=True)]
            effect = self.data["summary"]["pixel_effect"][source]
            self.assertAlmostEqual(mse(full), mse(pose)+mse(increment)+2*product, places=14)
            self.assertAlmostEqual(effect["mean_dot_m2"], product, places=14)
            self.assertAlmostEqual(effect["increment_mse_m2"], mse(increment), places=14)
            self.assertLess(math.dist(mean_step, effect["mean_increment_en_m"]), 1e-12)
            if source == "botsort":
                self.assertAlmostEqual(product, legacy["mean_dot_m2"], places=14)
                self.assertAlmostEqual(product, -.2903, places=4)
                self.assertLess(math.dist(mean_step, legacy["pixel_increment_mean_en_m"]), 1e-12)
