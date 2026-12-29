"""Survey replay and a controllable two-dimensional hover fixture. No YOLO required."""
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from uav_events.engine import Bus, Incomplete
from uav_events.local_area import INPUT, LocalArea, check_local, local_projector, replay_local
from uav_events.local_stops import MATCHES, SURVEY, score_local_stops
from uav_events.sessions import DB, _make, png
from uav_events.store import Store
from uav_events.server import add_annotation
from uav_monitoring.config import PipelineConfig

SIZE = (320, 180)
GROUND = [[0, 0], [24, 0], [24, 12], [0, 12], [6, 4], [18, 8]]


def mark_frame(fid):
    p = [[40+10*x+fid*2, 30+10*y+fid] for x, y in GROUND]
    return dict(frame_id=fid, anchors=p[:4], checks=p[4:])


def survey():
    return dict(version=1, anchors=deepcopy(GROUND[:4]), checks=deepcopy(GROUND[4:]),
                rectified=True, tolerance_m=.25, auto_track=True, frames=[mark_frame(0), mark_frame(5)])


def fixture(parent):
    # Exact two-pixel pan in X, one-pixel pan in Y and stationary grid each frame.
    rng = np.random.default_rng(839)
    textures = [rng.integers(0, 256, (15,15), dtype=np.uint8) for _ in range(6)]

    def capture():
        for fid in range(8):
            marks = mark_frame(fid)
            frame = np.full((SIZE[1], SIZE[0]), 95, dtype=np.uint8)
            for i, (x, y) in enumerate(marks["anchors"] + marks["checks"]):
                if fid == 3 and i == 4:  # one check marker shifts away from its correct location
                    x += 7
                if fid == 6 and i == 5:  # occluded marker
                    continue
                frame[y-7:y+8, x-7:x+8] = textures[i]
            Image.fromarray(frame).convert("RGB").save(png(parent, fid))
            yield fid, fid/10, None

    def vision(fid, _):
        x, y = 40+2*fid+10*(8+fid), 30+fid+60
        return [], [dict(tracking_id=2, class_id=3, confidence=.83,
                         bbox=dict(x1=x-6, y1=y-4, x2=x+6, y2=y+4), **{"class": "car"})]

    return _make(parent, PipelineConfig(parent/"fixture.mp4"), width=SIZE[0], height=SIZE[1],
                 fps=10, expected=8, title="Survey check", source_id="known-pan",
                 relative=False, provenance={"kind":"fixture"}, source=capture(), vision=vision)


class GeometryTests(unittest.TestCase):
    def test_lens_corrects_markers_and_target_or_reports_missing_dependency(self):
        spec = survey()
        spec.update(rectified=False, lens=dict(width=320, height=180,
                    K=[[220,0,160],[0,220,90],[0,0,1]], distortion=[.06,0,0,0,0]))
        try:
            import cv2
        except ImportError:
            with self.assertRaisesRegex(ValueError, "OpenCV"):
                LocalArea(spec,*SIZE)
            return

        def distort(u,v):
            radius2 = ((u-160)**2 + (v-90)**2)/220**2
            return [u+(u-160)*.06*radius2,v+(v-90)*.06*radius2]

        for row in spec["frames"]:
            for key in ("anchors","checks"):
                row[key] = [distort(*p) for p in row[key]]
        mapper = LocalArea(spec,*SIZE)
        uav, sync = mapper.pose(0,0.)
        self.assertLess(sync["max_error_m"],1e-5)
        q=mapper.point(*distort(60,50),uav,0.)
        self.assertAlmostEqual(q["local_x_m"],2.,places=5)
        self.assertAlmostEqual(q["local_y_m"],2.,places=5)

    def test_projective_and_numeric_boundaries(self):
        spec = survey()
        def project(x,y):
            return [(36+10*x+1.2*y)/(1+x/100), (48+.3*x+8*y)/(1+x/100)]
        points = [project(*p) for p in GROUND]
        spec["frames"] = [dict(frame_id=0, anchors=points[:4], checks=points[4:])]
        mapper = LocalArea(spec, *SIZE)
        uav, sync = mapper.pose(0, 0.)
        self.assertLess(sync["max_error_m"], 1e-10)
        for p in [(4.2, 6.8), (0, 0), (24,12)]:
            q = mapper.point(*project(*p), uav, 0.)
            self.assertAlmostEqual(q["local_x_m"],p[0])
            self.assertAlmostEqual(q["local_y_m"],p[1])
            self.assertNotIn("latitude", q)
        self.assertIn("geolocation_error",mapper.point(4.,4.,uav,0.))
        self.assertIn("geolocation_error",mapper.point(*points[0],uav,.1))
        self.assertEqual(mapper.pose(0,None)[1]["status"],"unavailable")

    def test_independent_markers_can_veto_but_never_adjust_geometry(self):
        spec = survey()
        spec["frames"][0]["checks"][1][0] += 2
        mapper = LocalArea(spec, *SIZE)
        uav, sync = mapper.pose(0, 0.)
        self.assertAlmostEqual(sync["max_error_m"], .2)
        self.assertAlmostEqual(mapper.point(100.,70.,uav,0.)["local_x_m"],6.)
        spec["frames"][0]["checks"][1][0] += 1
        mapper = LocalArea(spec, *SIZE)
        uav, sync = mapper.pose(0,0.)
        self.assertEqual(sync["code"],"local_check_failed")
        self.assertIsNone(mapper.point(100.,70.,uav,0.)["local_x_m"])

    def test_bad_inputs(self):
        meta = dict(source_id="abc", width=320, height=180, stats={"frames":8})
        cases = [
            {"frames":[]}, {"source_id":"different"}, {"width":640},
            {"checks": [[0,0],[4,4]]}, {"checks": [[1,2],[3,15]]},
            {"checks": [[2,2],[2,2]]}, {"checks": [[True,6],[5,5]]},
            {"anchors": [[0,0],[1,2],[1,1],[0,2]]}, {"rectified":False},
            {"tolerance_m":-1}, {"tolerance_m":float("nan")}, {"frames":[mark_frame(9)]},
            {"frames":[mark_frame(1),mark_frame(1)]}, {"auto_track":"yes"},
            {"frames":[dict(mark_frame(0),tracked=True)]}, {"mode":"unknown"},
            {"frames":[dict(mark_frame(0),anchors=[[1,2],[50,2],[51,2],[52,2]])]},
            {"frames":[dict(mark_frame(0),checks=[[40,30],[50,80]])]},
        ]
        for opts in cases:
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                check_local(dict(survey(), **opts), meta)

    def test_unmarked_frame_retains_box_without_position(self):
        area = LocalArea(survey(), *SIZE)
        uav, sync = area.pose(2,.2)
        self.assertEqual(sync["code"],"local_unmarked")
        target = area(2,.2,uav,[dict(bbox=dict(x1=50,x2=70,y1=60,y2=72))])[0]
        self.assertIn("geolocation_error",target)
        self.assertIsNone(target["local_y_m"])
        self.assertEqual(target["bbox"]["x1"],50)

    def test_check_outside_corners_rejected_even_with_loose_limit(self):
        spec = dict(survey(),tolerance_m=100.)
        spec["frames"][0]["checks"][0]=[18,10]
        mapper = LocalArea(spec,*SIZE)
        self.assertEqual(mapper.pose(0,0.)[1]["code"],"local_check_failed")
        self.assertEqual(mapper.pose(5,.5)[1]["status"],"local")


class LocalReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.parent = Path(tmp.name)/"parent"
        self.child = Path(tmp.name)/"child"
        self.meta = fixture(self.parent)

    def test_controlled_pan_lost_marker_and_resume(self):
        with Store(self.parent/DB) as db:
            db.set_evaluation(0,0,{"error_m":42.})
            db.add_marker(dict(kind="bookmark",frame_id=0))
        events = []
        bus = Bus()
        bus.subscribe("FrameStored",lambda e:events.append(e.key.frame_id))
        meta = replay_local(self.parent,self.child,survey(),bus=bus)
        self.assertEqual(events,list(range(8)))
        self.assertEqual(meta["mode"],"local")
        self.assertEqual(meta["provenance"]["calibration"]["checked_frames"],4)
        self.assertEqual(meta["provenance"]["calibration"]["rejected_frames"],2)
        with Store(self.child/DB) as db:
            self.assertEqual(db.markers(),[])
            for row in db.frames():
                fid = row["frame_id"]
                t, = row["targets"]
                self.assertNotIn("evaluation", t)
                self.assertNotIn("latitude", t)
                if fid in (0,1,2,5):
                    self.assertAlmostEqual(t["local_x_m"],8+fid)
                    self.assertAlmostEqual(t["local_y_m"],6.)
                    continue
                self.assertIsNone(t["local_x_m"])
                expected = {3:"local_check_failed",6:"local_tracking_lost"}.get(fid,"local_unmarked")
                self.assertEqual(row["synchronization"]["code"],expected)
            self.assertEqual(len(db.find(bounds=(7.9,5.9,9.1,6.1))),2)
            self.assertIn("local_x_m", db.export("csv"))
            projector = local_projector(self.child,meta)
            m=add_annotation(db,projector,dict(frame_id=2,kind="point",u=144.,v=92.))
            self.assertAlmostEqual(m["local_x_m"],10.)
            self.assertNotIn("latitude",m)
        serial = replay_local(self.parent,self.child.with_name("serial"),survey(),parallel=False)
        self.assertEqual(serial["stats"]["prediction_sha256"],meta["stats"]["prediction_sha256"])

    def test_manual_only_and_calibration_hash(self):
        meta = replay_local(self.parent,self.child,dict(survey(),auto_track=False,anchor="bottom_center"))
        self.assertEqual(meta["provenance"]["calibration"]["checked_frames"],2)
        with Store(self.child/DB) as db:
            self.assertAlmostEqual(db.frame(0)["targets"][0]["local_y_m"],6.4)
            self.assertIsNone(db.frame(1)["targets"][0]["local_y_m"])
        (self.child/INPUT).write_text("{}",encoding="utf8")
        with self.assertRaisesRegex(Incomplete,"Changed local"):
            local_projector(self.child,meta)

    def test_insufficient_contrast_is_explicit(self):
        spec = survey()
        for p in spec["frames"][0]["checks"] + spec["frames"][0]["anchors"]:
            p[1]+=18
        meta = replay_local(self.parent,self.child,spec)
        mapper = local_projector(self.child,meta)
        self.assertEqual(mapper.pose(0,0.)[1]["status"],"local")
        self.assertEqual(mapper.pose(1,.1)[1]["code"],"local_tracking_unavailable")
        self.assertEqual(mapper.pose(5,.5)[1]["status"],"local")

    def test_changed_source_rejected(self):
        png(self.parent,1).write_bytes(b"changed")
        with self.assertRaisesRegex(Incomplete,"Source image"):
            replay_local(self.parent,self.child,survey())


    def test_parent_prediction_hash(self):
        with sqlite3.connect(self.parent/DB) as sql:
            original = json.loads(sql.execute("SELECT target FROM observations WHERE frame_id=0").fetchone()[0])
            original["confidence"] = .01
            sql.execute("UPDATE observations SET target=? WHERE frame_id=0",(json.dumps(original),))
        sql.close()
        with self.assertRaisesRegex(Incomplete,"Parent predictions"):
            replay_local(self.parent,self.child,survey())


class StopTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        fixture(root/"original")
        self.session = root/"local"
        self.meta = replay_local(root/"original",self.session,survey())
        self.reference, self.links = root/"stops.csv", root/"links.csv"
        self.run = self.meta["run_id"]

    def score(self, planned, associations, *, header=SURVEY):
        self.reference.write_text(header+"\n"+planned, encoding="utf-8")
        self.links.write_text(MATCHES+"\n"+associations, encoding="utf-8")
        return score_local_stops(self.session,self.reference,self.links)

    def test_all_stops_count_and_no_nearest_match(self):
        planned = ("known-pan,A,0,8.3,6\nknown-pan,B,1,9,6\nknown-pan,C,2,12.5,6\n"
                   "known-pan,D,3,11,6\nknown-pan,E,4,12,6\nknown-pan,F,5,13,6\n"
                   "known-pan,G,6,14,6\nknown-pan,H,7,-1,6\n")
        links = f"{self.run},A,2\n{self.run},C,2\n{self.run},F,99\n"
        report = self.score(planned,links)
        self.assertEqual([report[k] for k in ("planned","available","unavailable")],[8,2,6])
        self.assertEqual(report["coverage"],.25)
        self.assertEqual(report["within_half_m"],1)
        self.assertEqual(report["within_two_m"],1)
        self.assertAlmostEqual(report["rmse_m_available"],((.3**2+2.5**2)/2)**.5)
        self.assertEqual([s["status"] for s in report["stops"]],
                         ["measured","no_visual_match","measured","local_check_failed",
                          "local_unmarked","track_absent","local_tracking_lost","survey_outside_area"])
        self.assertEqual(report["prediction_sha256"],self.meta["stats"]["prediction_sha256"])
        with Store(self.session/DB) as db:
            self.assertNotIn("evaluation",db.frame(0)["targets"][0])

    def test_no_positions_returns_null_rmse(self):
        report = self.score("known-pan,A,0,8,6\n","")
        self.assertEqual(report["planned"],1)
        self.assertIsNone(report["rmse_m_available"])
        self.assertEqual(report["coverage"],0.)

    def test_invalid_ids_units_or_duplicate_assignment_rejected(self):
        valid = "known-pan,A,0,8,6\n"
        for raw, matches in [
            ("", ""), ("another,A,0,8,6", ""), (valid, "bad,A,2"), (valid, f"{self.run},B,2"),
            (valid*2, ""), ("known-pan,A,0,nan,6", ""), ("known-pan,A,99,8,6", ""),
            (valid+"known-pan,B,0,8,6", f"{self.run},A,2\n{self.run},B,2"),
        ]:
            with self.subTest(raw=raw, matches=matches), self.assertRaises(ValueError):
                self.score(raw,matches)
        with self.assertRaisesRegex(ValueError,"header"):
            self.score(valid,"",header=SURVEY.replace("x_m","x_cm"))
        with self.assertRaisesRegex(ValueError,"finished local"):
            score_local_stops(self.session.parent/"original",self.reference,self.links)
