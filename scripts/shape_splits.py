"""Post hoc sensitivity across all 6**10 stratified splits of the fixed 40 flights."""
import argparse
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT/"docs/results"
FOCUS = "arc_tilt"


def scaled_circle(calibration, partitions):
    """An isotropic post hoc baseline with the same local area factor as the ellipse."""
    def score(point):
        return math.pi*point[2]**2/point[4]
    peak, seed = max((max(map(score,r["points"])),r["seed"]) for r in calibration)
    output = dict(q=peak, source_seed=seed)
    for key, rows in partitions.items():
        active = [r["points"] for r in rows if r["points"]]
        areas = [peak*math.fsum(p[4] for p in pts)/len(pts) for pts in active]
        output[key] = dict(expected=sum(r["expected"] for r in rows),
                           usable=sum(map(len,active)),empty=len(rows)-len(active),
                           whole=sum(max(map(score,pts))<=peak for pts in active),
                           hits=sum(score(p)<=peak for pts in active for p in pts),
                           area_per_flight_m2=math.fsum(areas)/len(areas))
    return output


def analyze(source=REPORTS):
    paths = [source/f"shapes_{k}.json" for k in ("fit","test")]
    digests = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    fit, test = [json.loads(p.read_bytes()) for p in paths]
    if digests["shapes_fit.json"] != test["fit_sha256"]:
        raise ValueError("Fit mismatch")
    rows = {r["seed"]:r for r in fit["flights"]+test["flights"] if r["role"]!="stress"}
    groups = {r["condition"] for r in rows.values()}
    if len(rows)!=40 or len(groups)!=10 or any(not r["points"] for r in rows.values()):
        raise ValueError("Requires 40 complete main flights")
    factors = {s:math.fsum(p[4] for p in r["points"])/len(r["points"]) for s,r in rows.items()}
    maxima = {s:tuple(max(p[k] for p in r["points"]) for k in (2,3)) for s,r in rows.items()}
    other = {}
    for group in sorted(groups):
        ids = sorted(s for s,r in rows.items() if r["condition"]==group)
        if len(ids)!=4:
            raise ValueError("Invalid stratum size")
        if group==FOCUS:
            arc = ids
        else:
            other[group] = [factors[a]+factors[b] for a,b in combinations(ids,2)]
    outside = sorted(set(rows)-set(arc))
    max_other = [max(maxima[s][k] for s in outside) for k in (0,1)]
    multiplicity = math.prod(map(len,other.values()))
    counts = dict(circle=0,ellipse=0,tie=0)
    cases = []
    for pair in combinations(arc,2):
        radius, q = [max(maxima[s][k] for s in pair) for k in (0,1)]
        # If this property fails the reduction below would be invalid.
        if radius <= max_other[0] or q <= max_other[1]:
            raise ValueError("Arc maxima do not dominate every possible complementary split")
        held = sorted(set(arc)-set(pair))
        c = 18+sum(maxima[s][0]<=radius for s in held)
        e = 18+sum(maxima[s][1]<=q for s in held)
        counts["circle" if c>e else "ellipse" if c<e else "tie"] += multiplicity
        def savings(extreme):
            total = math.fsum(factors[s] for s in held)+math.fsum(extreme(x) for x in other.values())
            return 100*(1-(q*total/20)/(math.pi*radius**2))
        original = all(rows[s]["role"]=="calibration" for s in pair)
        if original and (radius!=fit["thresholds"]["radius_m"]["q"] or q!=fit["thresholds"]["d2"]["q"]):
            raise ValueError("Published split mismatch")
        cases.append(dict(calibration=list(pair),held=held,original_arc_pair=original,
                          radius_m=radius,d2=q,circle_whole=c,ellipse_whole=e,
                          saving_pct_min=savings(max),saving_pct_max=savings(min)))
    control = scaled_circle(fit["flights"],{key:[r for r in test["flights"] if r["role"]==key]
                                             for key in ("test","stress")})
    return dict(type="post_hoc_fixed_recordings",sha256=digests,other_maxima=max_other,
                scaled_circle=control,
                splits_per_pair=multiplicity,split_count=sum(counts.values()),
                more_whole_flights=counts,cases=cases)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=REPORTS/"shape_splits.json")
    args = parser.parse_args()
    report = analyze()
    with args.output.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(report,f,allow_nan=False,indent=2)
        f.write("\n")
