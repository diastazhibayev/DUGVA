"""Recompute both shapes, including flight weighting and missing positions, without third-party code."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import hashlib
import json
import math
import unittest
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.shape_comparison import summary

REPORTS = ROOT/"docs/results"


def read(key):
    return json.loads((REPORTS/(key+".json")).read_bytes())


def digest(path, normalize=False):
    data = path.read_bytes()
    return hashlib.sha256(data.replace(b"\r\n",b"\n") if normalize else data).hexdigest()


class ShapeEvidence(unittest.TestCase):
    def test_post_hoc_split_bounds_and_counts(self):
        extra = read("shape_splits")
        self.assertEqual(extra["type"],"post_hoc_fixed_recordings")
        for name, checksum in extra["sha256"].items():
            self.assertEqual(checksum,digest(REPORTS/name))
        main = read("shapes_fit")["flights"]+[r for r in read("shapes_test")["flights"] if r["role"]=="test"]
        ids = set(range(9417,9421))
        groups = {}
        for r in main:
            groups.setdefault(r["condition"],[]).append(r["seed"])
        self.assertEqual(set(groups.pop("arc_tilt")),ids)
        area = {r["seed"]:sum(p[4] for p in r["points"])/len(r["points"]) for r in main}
        peaks = {r["seed"]:[max(p[k] for p in r["points"]) for k in (2,3)] for r in main}
        self.assertEqual({tuple(x["calibration"]) for x in extra["cases"]},set(combinations(sorted(ids),2)))
        tally = Counter()
        for case in extra["cases"]:
            pair = set(case["calibration"])
            held = ids-pair
            self.assertEqual(sorted(held),case["held"])
            hits = []
            for i,key in enumerate(("radius_m","d2")):
                q = max(peaks[s][i] for s in pair)
                self.assertEqual(q,case[key])
                self.assertGreater(q,max(p[i] for s,p in peaks.items() if s not in ids))
                hits.append(20-sum(peaks[s][i]>q for s in held))
            self.assertEqual(hits,[case["circle_whole"],case["ellipse_whole"]])
            tally["tie" if hits[0]==hits[1] else ("circle" if hits[0]>hits[1] else "ellipse")] += 6**9
            # The other nine conditions choose their two extremes independently.
            for suffix,take in (("min",slice(-2,None)),("max",slice(2))):
                values = [area[s] for s in held]
                for group in groups.values():
                    values.extend(sorted(area[s] for s in group)[take])
                saved = 100*(1-sum(values)*case["d2"]/(20*math.pi*case["radius_m"]**2))
                self.assertAlmostEqual(saved,case["saving_pct_"+suffix],places=10)
        self.assertEqual(extra["split_count"],6**10)
        self.assertEqual(extra["more_whole_flights"],tally)

    def test_post_hoc_scale_only_control(self):
        extra = read("shape_splits")["scaled_circle"]
        cal = read("shapes_fit")["flights"]
        bound = max(p[2]/math.sqrt(p[4]/math.pi) for r in cal for p in r["points"])
        self.assertAlmostEqual(bound**2,extra["q"],places=11)
        for kind in ("test","stress"):
            rows = [r for r in read("shapes_test")["flights"] if r["role"]==kind]
            count = whole = 0
            areas = []
            for row in rows:
                pts = row["points"]
                if not pts:
                    continue
                radius = [bound*math.sqrt(p[4]/math.pi) for p in pts]
                n = sum(p[2]<=x for p,x in zip(pts,radius,strict=True))
                count += n
                whole += n==len(pts)
                areas.append(sum(math.pi*x*x for x in radius)/len(pts))
            check = extra[kind]
            self.assertEqual((count,whole,len(rows)-len(areas)),(check["hits"],check["whole"],check["empty"]))
            self.assertAlmostEqual(sum(areas)/len(areas),check["area_per_flight_m2"],places=11)

    def verify_cutoffs(self, rows, thresholds):
        rank = (95*(len(rows)+1)+99)//100
        for key, index in (("radius_m", 2), ("d2", 3)):
            peaks = [max(p[index] for p in row["points"]) for row in rows if row["points"]]
            if len(peaks) != len(rows):
                q, status = None, "empty_calibration_flight"
            else:
                q, status = sorted(peaks)[rank-1], "finite"
            self.assertEqual(thresholds[key], dict(q=q, rank=rank, status=status))

    def verify_comparison(self, rows, cutoffs, report):
        n = sum(r["expected"] for r in rows)
        available = sum(len(r["points"]) for r in rows)
        self.assertEqual((len(rows), n, available), (report["planned"], report["expected"],report["usable"]))
        self.assertEqual(report["availability"], available/n)
        self.assertEqual(report["empty"], sum(not r["points"] for r in rows))
        passed = {}
        def close(value, ref):
            if ref is None:
                self.assertIsNone(value)
            else:
                self.assertAlmostEqual(value, ref, places=10)
        for label, q in (("ellipse", cutoffs["d2"]["q"]), ("circle", cutoffs["radius_m"]["q"]),
                         ("nominal", -2*math.log(.05))):
            part = report[label]
            if q is None:
                self.assertIsNone(part)
                continue
            hits, areas, avgs = 0, [], []
            passed[label] = set()
            for row, item in zip(rows,part["flights"],strict=True):
                pts = row["points"]
                integral = sum(p[2 if label == "circle" else 3] <= q for p in pts)
                values = [math.pi*q**2 if label == "circle" else q*p[4] for p in pts]
                whole = integral == len(pts) if pts else None
                self.assertEqual((row["seed"],len(pts),integral,whole),
                                 (item["seed"],item["usable"],item["hits"],item["whole"]))
                hits += integral
                if whole:
                    passed[label].add(row["seed"])
                if values:
                    areas.extend(values)
                    avgs.append(sum(values)/len(values))
                close(item["area_m2"], avgs[-1] if values else None)
            self.assertEqual((part["hits"],part["whole"]),(hits,len(passed[label])))
            close(part["hits_per_opportunity"],hits/n)
            close(part["hits_per_usable"],hits/available if available else None)
            close(part["area_per_flight_m2"],sum(avgs)/len(avgs) if avgs else None)
            close(part["area_pooled_m2"],sum(areas)/available if available else None)
        if len(passed)<3 or not available:
            self.assertIsNone(report["paired"])
            return
        c, e, joint = passed["circle"], passed["ellipse"], report["paired"]
        self.assertEqual((joint["circle_only"],joint["ellipse_only"],joint["both"],joint["neither"]),
                         (len(c-e),len(e-c),len(e&c),len(rows)-report["empty"]-len(c|e)))
        change = report["ellipse"]["area_per_flight_m2"]-report["circle"]["area_per_flight_m2"]
        close(joint["delta_area_per_flight_m2"], change)
        self.assertEqual(joint["delta_hits"], report["ellipse"]["hits"]-report["circle"]["hits"])
        self.assertEqual(joint["observed_advantage"],len(e)>=len(c) and change<0)

    def test_retrospective_reconstruction(self):
        history = read("shapes_history")
        self.assertEqual(history["role"], "retrospective")
        for study in ("coverage95","profile_d"):
            entry = history["studies"][study]
            for phase in ("fit","test"):
                name = study+"_"+phase
                self.assertEqual(digest(REPORTS/(name+".json")),entry["sources"][phase])
                rows = read(name)["flights"]
                for r in rows:
                    errors = entry["distance_m_in_published_order"][str(r["seed"])]
                    self.assertTrue(all(math.isfinite(x) and x>=0 for x in errors))
                    r["points"] = [[i,"car_01",x,d,a] for x,(i,d,a) in zip(errors,r["points"],strict=True)]
                if phase=="fit":
                    self.verify_cutoffs(rows,entry["thresholds"])
                else:
                    self.verify_comparison(rows,entry["thresholds"],entry["test"])
                    self.assertEqual(entry["test"]["ellipse"]["whole"],read(name)["calibrated"]["covered_whole"])

    def test_empty_flights_are_not_hits(self):
        rows = [dict(seed=1,expected=2,points=[]),dict(seed=2,expected=2,points=[[0,"car",1,2,3]])]
        q = dict(radius_m={"q":1},d2={"q":2})
        report = summary(rows,q)
        self.verify_comparison(rows,q,report)
        self.assertEqual(report["paired"]["both"],1)
        self.assertEqual(report["circle"]["hits_per_opportunity"],.25)
        self.assertEqual(report["circle"]["hits_per_usable"],1)
        self.verify_comparison(rows[:1],q,summary(rows[:1],q))
        missing = dict(radius_m={"q":None},d2={"q":None})
        self.verify_comparison(rows,missing,summary(rows,missing))

    def test_maneuver_split_and_inputs(self):
        fit, test = read("shapes_fit"), read("shapes_test")
        plan = fit["design"]
        self.assertEqual(test["fit_sha256"], digest(REPORTS/"shapes_fit.json"))
        self.assertEqual(fit["version"],test["version"])
        self.assertEqual(fit["version"]["plan"],hashlib.sha256(json.dumps(plan,indent=2).encode()).hexdigest())
        for key, module in (("scorer","maneuver_score"),("analysis","shape_comparison"),("ranking","flight_coverage")):
            self.assertEqual(digest(ROOT/f"scripts/{module}.py",True), fit["version"][key])
        for name, expected in plan["inputs_sha256_lf"].items():
            self.assertEqual(digest(ROOT/name,True),expected,name)
        def order(seeds, key):
            return sorted(seeds,key=lambda s:hashlib.sha256(f"hznu-maneuver-v1/{key}/{s}".encode()).digest())
        self.assertEqual(list(map(int,plan["jobs"])),order(range(9401,9445),"capture"))
        for i,(label,sid,alt,angle,v) in enumerate(plan["protocol"]["conditions"]):
            for j,seed in enumerate(order(range(9401+4*i,9405+4*i),"split")):
                role = "stress" if i==10 else "calibration" if j<2 else "test"
                self.assertEqual(plan["labels"][str(seed)],dict(role=role,condition=label))
                job = plan["jobs"][str(seed)]
                scene, = job["scenarios"]
                self.assertEqual((job["seed"],job["sitl_gps_delay_ms"]), (seed,110))
                self.assertEqual((scene["id"],scene["altitude_m"],scene["camera_tilt_deg"]),(sid,alt,angle))
                if v is not None:
                    self.assertEqual(scene["speed_m_s"],v)
        rows = fit["flights"]+test["flights"]
        self.assertEqual(Counter(r["role"] for r in rows),dict(calibration=20,test=20,stress=4))
        self.assertTrue(all(r["role"]=="calibration" for r in fit["flights"]))
        self.assertEqual(len(fit["flights"]),20)
        for k in ("seed","pixels","telemetry","ulog"):
            self.assertEqual(len({r[k] for r in rows}),44)
        for row in rows:
            self.assertEqual(plan["labels"][str(row["seed"])],dict(role=row["role"],condition=row["condition"]))
            self.assertEqual(row["expected"],240 if row["condition"]=="two_cars" else 120)
            self.assertEqual(row["counts"]["end_to_end"],len(row["points"]))
            self.assertEqual(len({(p[0],p[1]) for p in row["points"]}),len(row["points"]))
            for i,car,x,d,a in row["points"]:
                self.assertTrue(0<=i<120 and (car=="car_01" or car=="car_02" and row["expected"]==240))
                self.assertTrue(all(math.isfinite(t) and t>=0 for t in (x,d,a)) and a>0)
            for stage in ("detection","consistent_id","geolocation"):
                self.assertTrue(len(row["points"])<=row["counts"][stage]<=row["expected"])
            prior = row["previous_attempts"]
            self.assertIn(len(prior),(0,1))
            self.assertEqual(row["attempt"], f"attempt_{len(prior)+1:03d}")
            for rejected in prior:
                self.assertFalse(rejected["status"]=="complete" and rejected["frames"]==120)

    def test_maneuver_results(self):
        fit,test = read("shapes_fit"),read("shapes_test")
        self.verify_cutoffs(fit["flights"],fit["thresholds"])
        for role in ("test","stress"):
            rows = [r for r in test["flights"] if r["role"]==role]
            self.verify_comparison(rows,fit["thresholds"],test[role]["overall"])
            groups = {r["condition"] for r in rows}
            self.assertEqual(groups,set(test[role]["conditions"]))
            for key in groups:
                subset = [r for r in rows if r["condition"]==key]
                self.assertEqual(len(subset),2 if role=="test" else 4)
                self.verify_comparison(subset,fit["thresholds"],test[role]["conditions"][key])

    def test_source_timing_for_every_attempt(self):
        fit, test = read("shapes_fit"), read("shapes_test")
        timing = read("maneuver_timing")
        self.assertEqual(fit["version"]["plan"],timing["plan_sha256"])
        self.assertEqual(set(timing["attempts"]),set(fit["design"]["jobs"]))
        for row in fit["flights"]+test["flights"]:
            attempts = timing["attempts"][str(row["seed"])]
            *prior, accepted = attempts
            self.assertEqual(accepted["attempt"],row["attempt"])
            self.assertEqual(accepted["ulog"],row["ulog"])
            self.assertEqual(accepted["dropouts"],0)
            self.assertEqual(accepted["status"],"complete")
            self.assertEqual((accepted["frames"],accepted["matched"],accepted["paired"]),(120,120,120))
            self.assertEqual((accepted["unmatched"],accepted["invalid"]),(0,0))
            self.assertTrue(accepted["valid"])
            self.assertFalse(accepted["errors"])
            self.assertEqual(accepted["limits"],dict(max_bracket_sim_s=.04, max_pair_wait_wall_s=.5,
                                                     max_output_sample_age_sim_s=.012))
            self.assertLessEqual(accepted["gap_s"]["max"],.04+1e-10)
            self.assertLessEqual(accepted["wait_s"]["max"],.5)
            self.assertEqual(set(accepted["age_s"]),{"vehicle_attitude","vehicle_local_position","vehicle_odometry"})
            self.assertTrue(all(x["max"]<=.012+1e-10 for x in accepted["age_s"].values()))
            for bad,record in zip(prior,row["previous_attempts"],strict=True):
                self.assertFalse(bad["valid"])
                self.assertTrue(bad["errors"])
                self.assertTrue(any(x["max"]>.012+1e-10 for x in bad["age_s"].values()))
                for key in ("attempt","status","frames","manifest_sha256"):
                    self.assertEqual(bad[key],record[key])

    def test_transfer_and_regions_use_identical_observations(self):
        fit, test = read("shapes_fit"), read("shapes_test")
        transfer = read("transfer_extension")
        self.assertEqual(fit["version"]["plan"], transfer["plan_sha256"])
        for r in fit["flights"] + test["flights"]:
            other = transfer["flights"][str(r["seed"])]
            for key in ("condition","role","expected","attempt","counts","targets_sha256","score_sha256"):
                self.assertEqual(other[key],r[key])
            self.assertEqual(other["decoded_pixels_sha256"],r["pixels"])
            self.assertEqual(other["telemetry_sha256"],r["telemetry"])
            residuals = {(i,car):math.hypot(e,n) for i,car,_,e,n,*_ in other["points"]}
            self.assertEqual(len(residuals),len(r["points"]))
            for i,car,x,_,_ in r["points"]:
                self.assertAlmostEqual(residuals[i,car],x,places=10)
