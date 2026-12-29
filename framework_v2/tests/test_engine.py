"""Deterministic concurrency tests. No timing thresholds or neural weights."""
import tempfile
import threading
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uav_events import Bus, Engine, Store, Incomplete
from uav_events.engine import map_point


def source(n=12):
    return ((i, i/10, i) for i in range(n))


def pose(i, t):
    return ({"timestamp":t, "latitude":45., "longitude":10.+i/1e5},
            {"status":"interpolated"}) if t is not None else ({},{"status":"unavailable"})


def vision(i, x):
    assert x==i
    return [], [{"id":i}] if i!=3 else []


def project(i,t,uav,tracks):
    if not tracks:
        return []
    assert tracks[0]["id"]==i
    assert not uav or uav["timestamp"]==t
    return [dict(frame_id=i,timestamp=t,tracking_id=3,bbox=dict(x1=1,x2=3,y1=2,y2=4),
                 confidence=.92,**{"class":"car"},latitude=45. if uav else None,
                 longitude=10. if uav else None)]


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.seq = 0

    def db(self):
        self.seq += 1
        store=Store.create(Path(self.tmp.name)/str(self.seq),dict(run_id=str(self.seq),source_id="example"))
        self.addCleanup(store.close)
        return store

    def test_concurrent_lanes_are_real_and_order_is_stable(self):
        together = threading.Barrier(2,timeout=5)
        seen, commits, events = [],[],[]
        def tracker(i,x):
            if not i:
                together.wait()
            seen.append(i)
            return vision(i,x)
        def telemetry(i,t):
            if not i:
                together.wait()
            return pose(i,t)
        def check_projection(i,*args):
            commits.append(i)
            return project(i,*args)
        bus=Bus()
        bus.subscribe("*",events.append)
        # A consumer changing its local event must not alter downstream work.
        bus.subscribe("VisionReady",lambda e:e.data["tracks"].clear())
        db=self.db()
        graph=Engine(tracker,telemetry,check_projection,capacity=3,bus=bus)
        parallel=graph.run(source(),db,expected=12)
        self.assertEqual(seen,list(range(12)))
        self.assertEqual(commits,seen)
        self.assertEqual(Counter(e.topic for e in events),
                         dict.fromkeys(("FrameReady","VisionReady","PoseReady","PositionsReady","FrameStored"),12))
        self.assertTrue(all(e.key.source_id=="example" and e.key.run_id=="1" for e in events))
        self.assertEqual(parallel["stats"]["peak_inflight"],3)
        self.assertEqual(db.frame(3)["targets"],[])
        self.assertEqual(db.frame(11)["targets"][0]["map_east_m"],0)
        self.assertGreater(db.frame(11)["uav"]["map_east_m"],5)
        serial=Engine(vision,pose,project,parallel=False).run(source(),self.db(),expected=12)
        self.assertEqual(serial["stats"]["prediction_sha256"],parallel["stats"]["prediction_sha256"])
        self.assertEqual(serial["stats"]["observations"],11)
        with self.assertRaises(RuntimeError):
            graph.run(source(),self.db(),expected=12)

    def test_two_simultaneous_runs_share_observers_but_never_join_each_other(self):
        for parallel in (False, True):
            together = threading.Barrier(2, timeout=5)
            events = []
            bus = Bus()
            bus.subscribe("FrameStored", lambda e: events.append(e.key))

            def simultaneous():
                together.wait()
                yield from source(3)

            stores = [self.db(), self.db()]
            with ThreadPoolExecutor(2) as workers:
                futures = [workers.submit(Engine(vision, pose, project, parallel=parallel, bus=bus).run,
                                          simultaneous(), db, expected=3) for db in stores]
                for task in futures:
                    self.assertEqual(task.result()["status"], "finished")
            for db in stores:
                run_id = db.meta()["run_id"]
                self.assertEqual([k.frame_id for k in events if k.run_id == run_id], [0, 1, 2])
                self.assertTrue(all(row["run_id"] == run_id for row in db.frames()))

    def test_adapter_buffer_reuse_cannot_rewrite_earlier_frames(self):
        for parallel in (False, True):
            boxes, tracks, positions, telemetry = [], [], [], {}
            last = threading.Barrier(3, timeout=5) if parallel else None

            def read_ahead():
                yield from source(4)
                if last:
                    last.wait()

            def detect(i, image):
                boxes[:] = [{"value": i}]
                tracks[:] = [{"id": i}]
                if last and i == 3:
                    last.wait()
                return boxes, tracks

            def locate(i, t):
                telemetry.update(pose(i, t)[0])
                if last and i == 3:
                    last.wait()
                return telemetry, {}

            def projection(*args):
                positions[:] = project(*args)
                return positions

            db = self.db()
            Engine(detect, locate, projection, parallel=parallel, capacity=6).run(
                read_ahead(), db, expected=4)
            self.assertEqual([f["detector_boxes"][0]["value"] for f in db.frames()], [0, 1, 2, 3])
            self.assertEqual([f["uav"]["timestamp"] for f in db.frames()], [0., .1, .2, .3])
            self.assertEqual([f["targets"][0]["frame_id"] for f in db.frames()], [0, 1, 2, 3])

    def test_backpressure_no_read_ahead(self):
        bus=Bus()
        committed=[]
        bus.subscribe("FrameStored",lambda e:committed.append(e.key.frame_id))
        def stream():
            for row in source():
                self.assertLess(row[0]-len(committed),2)
                yield row
        Engine(vision,pose,project,capacity=2,bus=bus).run(stream(),self.db(),expected=12)
        self.assertEqual(committed,list(range(12)))

    def test_refuses_missing_reordered_or_bad_timestamps(self):
        for stream,n in [([],0),(source(3),4),(source(2),1),(source(1),None),
                         ([(1,.1,1)],1), ([(0,0,0),(1,0,1)],2),
                         ([(0,None,0)],1), ([(0,float("nan"),0)],1), ([(0,-2.,0)],1)]:
            with self.subTest(n=n):
                db=self.db()
                with self.assertRaises(Incomplete):
                    Engine(vision,pose,project).run(stream,db,expected=n)
                self.assertEqual(db.meta()["status"],"incomplete")

    def test_missing_time_does_not_make_a_position(self):
        db=self.db()
        Engine(vision,pose,project).run([(0,0,0),(1,0,1),(2,.2,2)],db,expected=3,strict=False)
        self.assertIsNone(db.frame(1)["timestamp"])
        self.assertIsNone(db.frame(1)["targets"][0]["latitude"])
        self.assertEqual(db.frame(2)["timestamp"],.2)

    def test_wrong_pose_time_and_subscriber_failure(self):
        db=self.db()
        with self.assertRaises(Incomplete):
            Engine(vision,lambda i,t:pose(i,t+.1),project).run(source(),db,expected=12)
        bus=Bus()
        def fail(e):
            raise RuntimeError("subscriber failed")
        bus.subscribe("FrameStored",fail)
        db=self.db()
        with self.assertRaisesRegex(RuntimeError,"subscriber"):
            Engine(vision,pose,project,bus=bus).run(source(),db,expected=12)
        self.assertEqual(db.meta()["status"],"error")

    def test_worker_error_and_cancellation(self):
        def bad(i,x):
            if i==2:
                raise ArithmeticError("bad model")
            return vision(i,x)
        db=self.db()
        with self.assertRaisesRegex(ArithmeticError,"bad model"):
            Engine(bad,pose,project).run(source(),db,expected=12)
        self.assertEqual(db.meta()["status"],"error")
        self.assertTrue(all(f["frame_id"]<2 for f in db.frames()))
        stop=threading.Event()
        bus=Bus()
        bus.subscribe("FrameReady",lambda e:stop.set())
        m=Engine(vision,pose,project,bus=bus).run(source(),self.db(),expected=12,stop=stop)
        self.assertEqual(m["status"],"stopped")
        self.assertEqual(m["stats"]["frames"],1)

    def test_dateline_and_relative(self):
        point={"latitude":0,"longitude":-179.99999}
        map_point(point,(0,179.99999))
        self.assertAlmostEqual(point["map_east_m"],2.22639,4)
        relative={"north_m":7,"east_m":9}
        map_point(relative,(0,0))
        self.assertNotIn("map_east_m",relative)
