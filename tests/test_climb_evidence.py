"""Reconstruct the 2x2 flight experiment using only the portable records."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median
import unittest
import sys

if __package__:
    from .test_flight_supplement import identity_and_hota
else:
    from test_flight_supplement import identity_and_hota

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.historical_geometry import historical_bytes


def rms(values):
    return math.sqrt(fmean(x*x for x in values))


class DepartureEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report=json.loads((ROOT/"docs/results/climb_study.json").read_text(encoding="utf-8"))
        cls.rows=cls.report["flights"]
        cls.plan=cls.report["plan"]
        cls.protocol=cls.plan["protocol"]

    def test_population_order_hashes_and_departures(self):
        p=self.plan
        self.assertEqual(self.report["domain"],"simulation")
        self.assertEqual(hashlib.sha256(json.dumps(p,indent=2).encode()).hexdigest(),self.report["plan_sha256"])
        for path,sha in p["inputs_sha256_lf"].items():
            self.assertEqual(hashlib.sha256(historical_bytes(path)).hexdigest(),sha,path)
        self.assertEqual(self.protocol["arms"],{"direct":[0,110],"direct_zero":[0,0],
                                               "vertical":[5,110],"vertical_zero":[5,0]})
        self.assertEqual(list(p["jobs"]),list(self.rows))
        self.assertEqual(len(self.rows),32)
        for field in ("decoded_pixels_sha256","telemetry_sha256","ulog_sha256","predictions_sha256"):
            self.assertEqual(len({row[field] for row in self.rows.values()}),32)
        order=[]
        for seed,direction,arms in self.protocol["blocks"]:
            for arm in arms:
                name=f"{seed}_{direction}_{arm}"
                order.append(name)
                row=self.rows[name]
                self.assertEqual(row["seed"],seed)
                scene=p["jobs"][name]["scenarios"][0]
                self.assertEqual(row["scenario"],scene["id"])
                self.assertEqual(row["gps_delay_ms"],self.protocol["arms"][arm][1])
                self.assertEqual(row["gps_delay_ms"],p["jobs"][name]["sitl_gps_delay_ms"])
                release=row["pose"]["lateral_release"]
                if arm.startswith("vertical"):
                    self.assertGreaterEqual(-release["ned_m"][2],5)
                    self.assertLess(release["sim_s"],row["pose"]["start_sim_s"])
                else:
                    self.assertIsNone(release)
                self.assertLessEqual(len(row["previous_attempts"]),1)
                for prior in row["previous_attempts"]:
                    self.assertFalse(prior["status"]=="complete" and prior["frames"]==120)
        self.assertEqual(order,list(self.rows))
        for slot in zip(*(block[2] for block in self.protocol["blocks"])):
            self.assertEqual(Counter(slot),Counter({a:2 for a in self.protocol["arms"]}))

    def test_original_points_and_tracking(self):
        for name,row in self.rows.items():
            with self.subTest(name=name):
                expected=240 if row["scenario"]=="06" else 120
                self.assertEqual(len(row["oracle"]),expected)
                self.assertEqual(len(row["overlap"]),120)
                self.assertEqual(row["tracking"]["gt_boxes"],expected)
                self.assertEqual(row["geo"]["expected"],expected)
                actual_ids={(f,car) for f,(names,_,_) in enumerate(row["overlap"]) for car in names}
                self.assertEqual(len(actual_ids),expected)
                self.assertEqual({(f,k) for f,k,*_ in row["oracle"]},actual_ids)
                self.assertAlmostEqual(row["oracle_rmse_m"],rms(math.hypot(e,n) for _,_,e,n in row["oracle"]))
                self.assertEqual(len({(f,k) for f,k,*_ in row["errors"]}),len(row["errors"]))
                self.assertTrue(all((f,k) in actual_ids for f,k,*_ in row["errors"]))
                distances=[math.hypot(e,n) for _,_,e,n in row["errors"]]
                if distances:
                    self.assertAlmostEqual(row["geo"]["rmse_m"],rms(distances))
                    for i in (0,1):
                        self.assertAlmostEqual(row["geo"]["mean_en_m"][i],fmean(r[2+i] for r in row["errors"]))
                else:
                    self.assertIsNone(row["geo"]["rmse_m"])
                self.assertEqual(row["geo"]["within_05_m"],sum(d<=.5 for d in distances))
                self.assertEqual(row["geo"]["within_1_m"],sum(d<=1 for d in distances))
                idf,hota=identity_and_hota(row["overlap"])
                self.assertAlmostEqual(row["tracking"]["IDF1"],idf)
                self.assertAlmostEqual(row["tracking"]["HOTA"],hota)

    def test_primary_contrasts_and_interactions(self):
        for group,start,end,axis in [("passes",9201,9207,0),("transfer",9207,9209,1)]:
            summary=self.report["summary"][group]
            self.assertEqual(summary["seeds"],list(range(start,end)))
            values={}
            for arm in self.protocol["arms"]:
                rows=[self.rows[f"{seed}_{d}_{arm}"] for seed,d,_ in self.protocol["blocks"] if start<=seed<end]
                data=[row["pose"]["samples_deg"] for row in rows]
                self.assertTrue(all(len(x)==120 for x in data))
                for row,samples in zip(rows,data,strict=True):
                    self.assertEqual(row["pose"]["first_roll_deg"],samples[0][0])
                    for k,col in enumerate(["roll","pitch","yaw","tilt","optical_axis"]):
                        self.assertAlmostEqual(row["pose"][f"mean_{col}_deg"],fmean(r[k] for r in samples))
                    if row["scenario"]=="02":
                        self.assertLess(max(abs(r[4]-r[3]) for r in samples),.0001)
                values[arm]=[abs(fmean(r[axis] for r in x)) for x in data]
                result=summary["outcomes"][arm]
                self.assertAlmostEqual(result["mean_optical_axis_deg"],fmean(r["pose"]["mean_optical_axis_deg"] for r in rows))
                self.assertAlmostEqual(fmean(values[arm]),result["mean_abs_roll_deg" if axis==0 else "mean_abs_pitch_deg"])
                self.assertAlmostEqual(result["oracle_rmse_m"],rms(row["oracle_rmse_m"] for row in rows))
                self.assertEqual(result["usable"],sum(len(r["errors"]) for r in rows))
                for key in ("expected","within_05_m","within_1_m"):
                    self.assertEqual(result[key],sum(r["geo"][key] for r in rows))
                if all(r["errors"] for r in rows):
                    self.assertAlmostEqual(result["equal_flight_rmse_m"],rms(r["geo"]["rmse_m"] for r in rows))
                else:
                    self.assertIsNone(result["equal_flight_rmse_m"])
                for key in ("IDF1","HOTA"):
                    self.assertAlmostEqual(result["mean_"+key.lower()],fmean(r["tracking"][key] for r in rows))
            contrasts={"vertical_at_110":("direct","vertical"), "vertical_at_0":("direct_zero","vertical_zero"),
                       "delay_on_direct":("direct","direct_zero"),"delay_on_vertical":("vertical","vertical_zero")}
            for label,(a,b) in contrasts.items():
                c=summary["contrasts"][label]
                diff=[y-x for x,y in zip(values[a],values[b],strict=True)]
                self.assertEqual(c["improved"],sum(v<0 for v in diff))
                self.assertAlmostEqual(c["mean_change_deg"],fmean(diff))
                if all(values[a]):
                    reduction=median(1-y/x for x,y in zip(values[a],values[b],strict=True))
                    self.assertAlmostEqual(c["median_reduction"],reduction)
                else:
                    reduction=None
                    self.assertIsNone(c["median_reduction"])
                if group=="passes" and a=="direct":
                    self.assertEqual(c["passed"],max(diff)<0 and reduction is not None and reduction>=.5)
                else:
                    self.assertNotIn("passed",c)
            interaction=fmean(values["vertical_zero"])-fmean(values["direct_zero"])-fmean(values["vertical"])+fmean(values["direct"])
            self.assertAlmostEqual(summary["mean_interaction_deg"],interaction)
