"""Reconstruct the reported flight coverage from exported observations using only the standard library."""
import hashlib
import json
import math
from pathlib import Path
import unittest
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.historical_geometry import historical_bytes
REPORTS = ROOT/"docs/results"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binomial_tail(n, k, p):
    return sum(math.comb(n,i) * p**i * (1-p)**(n-i) for i in range(k,n+1))


class CoverageChecks:
    report = "coverage95"
    analysis = "flight_coverage"
    seed_start = 9101
    salt = "hznu-pass-v1"
    comparisons = ("baseline", "calibrated")

    @classmethod
    def setUpClass(cls):
        cls.fit = read(REPORTS/f"{cls.report}_fit.json")
        cls.test = read(REPORTS/f"{cls.report}_test.json")

    def test_disjoint_predeclared_split(self):
        self.assertEqual(self.test["fit_sha256"], sha(REPORTS/f"{self.report}_fit.json"))
        self.assertEqual(self.test["version"], self.fit["version"])
        design = self.fit["design"]
        self.assertEqual(self.fit["version"]["plan"],
                         hashlib.sha256(json.dumps(design,indent=2).encode()).hexdigest())
        for path,expected in design["hashes"].items():
            self.assertEqual(sha(ROOT/path),expected)
        self.assertEqual(self.fit["version"]["analysis"],sha(ROOT/f"scripts/{self.analysis}.py"))
        self.assertEqual(design["spec"]["weights_sha256"], read(REPORTS/"bias_fit.json")["settings"]["weights_sha256"])
        self.assertEqual(design["suite"]["scenarios"][0]["id"], "02")
        self.assertEqual(design["suite"]["profiles"]["low"]["fps"]*design["suite"]["duration_s"],120)
        seed_range=range(self.seed_start,self.seed_start+39)
        def order(kind):
            return sorted(seed_range,key=lambda i: hashlib.sha256(f"{self.salt}/{kind}/{i}".encode()).hexdigest())
        split=set(order("split")[:19])
        self.assertEqual(design["jobs"],[dict(seed=s, role="calibration" if s in split else "test")
                                         for s in order("capture")])
        self.assertEqual([r["seed"] for r in self.fit["flights"]],[s for s in order("capture") if s in split])
        self.assertEqual([r["seed"] for r in self.test["flights"]],[s for s in order("capture") if s not in split])
        all_rows=self.fit["flights"]+self.test["flights"]
        prior=read(REPORTS/"bias_test.json")["sources"]
        for key,old in [("pixels","decoded_pixels_sha256"),("telemetry","telemetry_sha256")]:
            values={r[key] for r in all_rows}
            self.assertEqual(len(values),39)
            self.assertTrue(values.isdisjoint(r[old] for r in prior.values()))
        for r in all_rows:
            self.assertIn(r["attempt"],["attempt_001","attempt_002"])
            self.assertEqual(len(r["previous_attempts"]), int(r["attempt"][-1]) - 1)
            for old in r["previous_attempts"]:
                self.assertEqual(old["attempt"],"attempt_001")
                self.assertTrue(old["status"] != "complete" or old["frames"] != 120)
                self.assertEqual(len(old["manifest_sha256"]),64)
            self.assertEqual(r["expected"],120)
            self.assertEqual(len(r["points"]),r["counts"]["end_to_end"])
            self.assertLessEqual(len(r["points"]),r["counts"]["consistent_id"])
            self.assertLessEqual(len(r["points"]),r["counts"]["detection"])
            ids=[i for i,_,_ in r["points"]]
            self.assertEqual(sorted(set(ids)),ids)
            self.assertTrue(all(0<=i<120 and math.isfinite(d) and d>=0 and math.isfinite(a) and a>0
                                for i,d,a in r["points"]))
            self.assertEqual(r["maximum"],max((v[1] for v in r["points"]),default=None))

    def test_rank_and_area(self):
        self.assertEqual(self.fit["threshold"]["rank"],19)
        maxima=[r["maximum"] for r in self.fit["flights"]]
        if None in maxima:
            self.assertIsNone(self.fit["threshold"]["q"])
            self.assertIsNone(self.test["calibrated"])
            return
        q=max(maxima)
        self.assertEqual(self.fit["threshold"]["q"],q)
        self.assertEqual(self.test["calibrated"]["q"],q)
        self.assertAlmostEqual(self.test["baseline"]["q"],-2*math.log(.05))
        self.assertAlmostEqual(self.test["area_ratio"],q/self.test["baseline"]["q"])
        self.assertAlmostEqual(self.test["axis_ratio"]**2,self.test["area_ratio"])

    def test_coverage_counts_and_intervals(self):
        for key in self.comparisons:
            result=self.test[key]
            if result is None:
                self.assertIsNone(self.fit["threshold"]["q"])
                continue
            q=result["q"]
            rows=self.test["flights"]
            usable=[r for r in rows if r["points"]]
            points=[p for r in rows for p in r["points"]]
            hits=sum(d<=q for _,d,_ in points)
            whole=sum(r["maximum"]<=q for r in usable)
            n=len(usable)
            self.assertEqual((result["expected"],result["usable"],result["covered"]),(2400,len(points),hits))
            self.assertEqual((result["covered_whole"],result["nonempty"],result["empty"]),(whole,n,20-n))
            self.assertAlmostEqual(result["availability"],len(points)/2400)
            self.assertAlmostEqual(result["covered_per_opportunity"],hits/2400)
            if not n:
                self.assertIsNone(result["simultaneous"])
                continue
            self.assertAlmostEqual(result["simultaneous"],whole/n)
            self.assertAlmostEqual(result["pointwise"],hits/len(points))
            self.assertAlmostEqual(result["mean_area_m2"],q*sum(p[2] for p in points)/len(points))
            for flight,summary in zip(rows,result["per_flight"],strict=True):
                self.assertEqual(summary["seed"],flight["seed"])
                self.assertEqual(summary["usable"],len(flight["points"]))
                self.assertEqual(summary["covered"],sum(p[1]<=q for p in flight["points"]))
                self.assertEqual(summary["covered_whole"],None if not flight["points"] else flight["maximum"]<=q)
            low,high=result["iid_interval"]["two_sided_95"]
            if whole:
                self.assertAlmostEqual(binomial_tail(n,whole,low),.025)
                self.assertAlmostEqual(binomial_tail(n,whole,result["iid_interval"]["one_sided_lower_95"]),.05)
            else:
                self.assertEqual(low,0.)
            if whole<n:
                self.assertAlmostEqual(binomial_tail(n,whole+1,high),.975)
            else:
                self.assertEqual(high,1.)

    def test_batch_rank_distribution(self):
        maxima = [r["maximum"] for r in self.fit["flights"] + self.test["flights"]]
        self.assertNotIn(None, maxima)
        self.assertEqual(len(set(maxima)), 39)
        # With 19 calibration scores the order statistic is the largest. If
        # its rank in all 39 is 19+k, exactly k of the 20 test flights pass.
        k = self.test["calibrated"]["covered_whole"]
        self.assertEqual(sorted(maxima).index(self.fit["threshold"]["q"]) + 1, 19 + k)
        denominator = math.comb(39, 19)
        pmf = [math.comb(18+i, 18) for i in range(21)]
        self.assertEqual(sum(pmf), denominator)
        self.assertEqual(sum(pmf[:k+1]), math.comb(19+k,19))
        self.assertEqual(sum(i*w for i,w in enumerate(pmf)), 19*denominator)
        if self.report == "coverage95":
            self.assertAlmostEqual(sum(pmf[:k+1])/denominator, 0.00504000504)


class CoverageEvidence(CoverageChecks, unittest.TestCase):
    def test_published_whole_flight_comparison(self):
        self.assertEqual(sum(len(r["points"]) for r in self.fit["flights"]),1880)
        for key,hits,whole in (("baseline",2042,19),("calibrated",1577,13)):
            report = self.test[key]
            self.assertEqual((report["usable"],report["covered"],report["covered_whole"]),
                             (2062,hits,whole))
        failures = {f["seed"]:(f["covered"],f["usable"]) for f in self.test["calibrated"]["per_flight"]
                    if not f["covered_whole"]}
        self.assertEqual(failures,{9108:(106,107),9115:(100,103),9116:(0,106),9122:(0,101),
                                   9123:(0,116),9133:(16,102),9138:(15,87)})
        retries = [(r["seed"], r["previous_attempts"][0]["frames"])
                   for r in self.fit["flights"]+self.test["flights"] if r["previous_attempts"]]
        self.assertEqual(retries,[(9120,121)])


class ProfileDEvidence(CoverageChecks, unittest.TestCase):
    report = "profile_d"
    analysis = "profile_d_coverage"
    seed_start = 9301
    salt = "hznu-pass-d-v1"
    comparisons = ("baseline", "previous", "calibrated")

    def test_profile_d_control_counts_and_retry(self):
        rows = self.test["flights"]
        self.assertEqual(sum(len(r["points"]) for r in self.fit["flights"]), 1868)
        self.assertEqual(max(self.fit["flights"],key=lambda r:r["maximum"])["seed"], 9339)
        self.assertEqual(sum(r["counts"]["detection"] for r in rows), 1943)
        self.assertEqual(sum(r["counts"]["located_without_id"] for r in rows), 4)
        for key, hits, whole in (("baseline",1939,20), ("previous",1939,20), ("calibrated",1936,18)):
            result = self.test[key]
            self.assertEqual((result["usable"],result["covered"],result["covered_whole"]),
                             (1939,hits,whole))
        q = self.fit["threshold"]["q"]
        misses = sorted((r["seed"],frame) for r in rows for frame,d,_ in r["points"] if d > q)
        self.assertEqual(misses, [(9301,3), (9301,4), (9305,3)])
        retries = [(r["seed"],x["status"],x["frames"]) for r in rows+self.fit["flights"]
                   for x in r["previous_attempts"]]
        self.assertEqual(retries, [(9314,"incomplete",0)])

    def test_simulation_intervention_and_previous_cutoff(self):
        design = self.fit["design"]
        old = read(REPORTS/"coverage95_fit.json")
        old_rows = old["flights"] + read(REPORTS/"coverage95_test.json")["flights"]
        rows = self.fit["flights"] + self.test["flights"]
        for field in ("pixels", "telemetry", "seed"):
            self.assertTrue({r[field] for r in rows}.isdisjoint(r[field] for r in old_rows))
        for path, target in design["inputs_sha256_lf"].items():
            contents = historical_bytes(path)
            self.assertEqual(hashlib.sha256(contents).hexdigest(), target)
        self.assertEqual(self.test["previous"]["q"], old["threshold"]["q"])
        self.assertEqual(design["previous_q"], old["threshold"]["q"])
        self.assertEqual(design["sigmas"], old["design"]["sigmas"])
        self.assertEqual(design["spec"]["vision"], old["design"]["spec"]["vision"])
        suite = old["design"]["suite"]
        suite["sitl_gps_delay_ms"] = 0
        suite["scenarios"][0]["vertical_until_m"] = 5
        self.assertEqual(design["suite"], suite)
        self.assertEqual(len({r["simulation"]["ulog_sha256"] for r in rows}), 39)
        for row in rows:
            self.assertEqual(row["simulation"]["gps_delay_ms"], 0)
            self.assertGreaterEqual(row["simulation"]["release_m"], 5)
            self.assertRegex(row["simulation"]["ulog_sha256"], r"^[0-9a-f]{64}$")
