"""Package offline replays of the measured 707/06 and 8301/04 experiments."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import shutil

ROOT = Path("runs/study_707")
LOSS_ROOT = Path("runs/paired/transfer_8301_standard")
DEFAULT = Path("deliverables/Defense_2027/Flight_707")
MODES = ("oracle_pixel_oracle_pose", "oracle_pixel_px4_pose",
         "detector_pixel_oracle_pose", "detector_pixel_px4_pose")


def load_flight(source, seed, scenario, length):
    report = json.loads((source / "report.json").read_text(encoding="utf-8"))
    row, = report["datasets"]
    capture = row["capture"]
    if (not report["complete"] or capture["seed"] != seed or capture["scenario"]["id"] != scenario
            or capture["frame_count"] != length or capture["profile"] != dict(width=640, height=360, fps=10)):
        raise ValueError(f"The demonstration requires a complete {seed}/{scenario} study at 640×360, 10 fps")
    ground = source / row["label"] / "ground"
    raw = json.loads((ground / "evaluation_raw.json").read_text(encoding="utf-8"))
    targets = [json.loads(line) for line in (ground / "targets.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(targets) != length or raw["stage_metrics"] != row["variants"]["ground"]["stages"]:
        raise ValueError(f"Inconsistent {seed} report")
    for i, (score, record) in enumerate(zip(raw["samples"], targets, strict=True)):
        if score["frame_id"] != i or record["frame_id"] != i or not math.isclose(record["timestamp"], i / 10, abs_tol=1e-5):
            raise ValueError("Invalid frame timing")
    return Path(row["dataset"]) / "frames", raw, targets


def crossing_data(raw, targets):
    canonical = raw["stage_metrics"]["canonical_ids"]
    rows, errors = [], []
    for score, record in zip(raw["samples"], targets, strict=True):
        frame = []
        for name in sorted(canonical):
            r = score["targets"][name]
            if r.get("tracking_id") == canonical[name] and r.get("raw_match") and r["status"] == "located":
                match, = [v for v in record["targets"] if v.get("tracking_id") == canonical[name]]
                values = [r[key + "_error_m"] for key in MODES]
                errors.append(values)
                frame.append(dict(id=canonical[name], box=[match["bbox"][k] for k in ("x1","y1","x2","y2")],
                                  d=values, en=r["detector_pixel_px4_pose_en_m"]))
            else:
                frame.append(dict(missing=r["status"]))
        rows.append(frame)
    if len(rows) != 300 or len(errors) != raw["stage_metrics"]["stages"]["end_to_end"]["count"]:
        raise ValueError("Unexpected population")
    rms = [math.sqrt(sum(x*x for x in col)/len(col)) for col in zip(*errors)]
    if not math.isclose(rms[-1], raw["stage_metrics"]["end_to_end_rmse_m"]):
        raise ValueError("RMSE check failed")
    return dict(frames=rows, rms=rms, n=len(errors))


def loss_data(raw, targets):
    """Check the one-car flight against both the pre-tracker and output logs."""
    metrics = raw["stage_metrics"]
    (name, canonical), = metrics["canonical_ids"].items()
    rows = []
    for score, record in zip(raw["samples"], targets, strict=True):
        r = score["targets"][name]
        boxes = [b for b in record["detector_boxes"] if b["category"] == "car"]
        outputs = [t for t in record["targets"] if t["class"] == "car"]
        # In this recorded flight every raw car box and output was uniquely
        # matched. Do not silently reuse this correspondence on other data.
        if (len(boxes) != int(r["raw_match"]) or len(outputs) != len(boxes)
                or r["status"] != ("located" if boxes else "no_car_prediction")):
            raise ValueError(f"Unexpected car matches in frame {score['frame_id']}")
        if not boxes:
            rows.append(dict(state="miss"))
            continue
        box, = boxes
        output, = outputs
        track = output["tracking_id"]
        if track != r["tracking_id"] or not all(math.isfinite(output[k]) for k in ("east_m", "north_m")):
            raise ValueError(f"Invalid output in frame {score['frame_id']}")
        state = "untracked" if track is None else "kept" if track == canonical else "other"
        rows.append(dict(state=state, rawBox=box["bbox"], confidence=box["confidence"],
                         trackBox=[output["bbox"][k] for k in ("x1", "y1", "x2", "y2")] if track is not None else None,
                         id=track, error=r["detector_pixel_px4_pose_error_m"]))

    counts = Counter(row["state"] for row in rows)
    located = len(rows) - counts["miss"]
    tracked = counts["kept"] + counts["other"]
    stages = dict(detection=located, matched_output=located, tracking=tracked,
                  consistent_id=counts["kept"], geolocation=located, located_without_id=counts["untracked"],
                  located_consistent_id=counts["kept"], end_to_end=counts["kept"])
    if (metrics["expected"] != len(rows) or len(counts) != 4
            or any(metrics["stages"][k]["count"] != n for k, n in stages.items())):
        raise ValueError("Inconsistent 8301 stage counts")
    return dict(frames=rows, counts=counts, located=located, tracked=tracked, canonical=canonical)


def embed(template, payload):
    data = json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
    if template.count("/*DATA*/null") != 1:
        raise ValueError("Missing or duplicate replay data placeholder")
    return template.replace("/*DATA*/null", data)


def package(source, dest, loss_source=LOSS_ROOT, *, refresh=False):
    frames, raw, targets = load_flight(source, 707, "06", 300)
    crossing = crossing_data(raw, targets)
    loss_frames, raw, targets = load_flight(loss_source, 8301, "04", 120)
    losses = loss_data(raw, targets)
    template = Path(__file__).with_name("defense_demo.html").read_text(encoding="utf-8")
    style = template.split("<style>", 1)[1].split("</style>", 1)[0]
    pages = {
        "index.html": embed(template.replace("</style>", SWITCH_STYLE + "</style>")
                            .replace("<main>", "<main>" + SWITCH.format(crossing="true", loss="false")), crossing),
        "8301.html": embed(LOSS_PAGE.replace("/*STYLE*/", style + SWITCH_STYLE)
                           .replace("<!--SWITCH-->", SWITCH.format(crossing="false", loss="true")), losses),
    }
    dest.mkdir(parents=True, exist_ok=refresh)
    for folder, origin, data in (("frames", frames, crossing), ("frames_8301", loss_frames, losses)):
        out = dest / folder
        out.mkdir(exist_ok=refresh)
        for i in range(len(data["frames"])):
            name = f"{i:06}.png"
            shutil.copyfile(origin / name, out / name)
    for name, page in pages.items():
        (dest / name).write_text(page, encoding="utf-8")


SWITCH = """
<nav class="flights" aria-label="Recorded flight">
  <a href="index.html" aria-current="{crossing}">707 · Crossing</a>
  <a href="8301.html" aria-current="{loss}">8301 · Stage losses</a>
</nav>
"""

SWITCH_STYLE = """
main{padding-top:16px}
.flights{margin:0 0 14px;gap:3px}
.flights a{border-radius:5px;padding:8px 14px;font-weight:600;color:#16485a;text-decoration:none;background:#e3ebea}
.flights a:hover{text-decoration:underline}
.flights a[aria-current=true],button[aria-pressed=true]{background:#16485a;color:#fff}
@media(min-width:881px) and (max-height:920px){
 main{padding:9px 22px;max-width:1160px}
 main header{padding-bottom:6px}main .flights{margin-bottom:6px}
 main h1{font-size:36px;margin:7px 0 12px}main h2{font-size:22px;margin-bottom:5px}
 main .metric{margin-top:12px}main section{margin-top:0}
 main td,main th{padding:4px}main p{margin:6px 0 10px}
 main nav{margin-top:6px;gap:6px}main button,.flights a{padding:5px 9px}
 main #timeline{margin-top:7px;max-height:32px}main input{margin-bottom:5px}
 main #reason{margin-top:7px}main #success{font-size:22px}
}
"""

LOSS_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Flight 8301 · Stage losses</title>
<style>/*STYLE*/
header{padding-bottom:10px}section{margin-top:0}
#layers{margin:0 0 10px;gap:6px}button{padding:6px 10px}
#layers span{margin-left:auto;font-size:14px}
#timeline{height:22px;cursor:pointer}#seek{margin-bottom:5px}
#jumps{gap:6px}#jumps button{border-bottom:4px solid var(--tone);font-size:15px}
#jumps .selected{background:#e3ebea;box-shadow:inset 0 0 0 1px var(--tone)}
#jumps strong{margin-right:6px}#reason{min-height:44px}
.number{font-weight:700;font-variant-numeric:tabular-nums;font-size:20px;color:#075d65}
td,th{padding:7px 4px;font-size:15px}td:nth-child(2),th:nth-child(2){text-align:right}
aside p{font-size:15px}footer{margin-top:10px}
@media(max-width:650px){main{padding:12px}.flights a{padding:7px}#layers span{margin-left:0}}
</style></head><body>
<main><!--SWITCH-->
<header><small>Gazebo / PX4 · Replay of flight 8301</small><span>65 m altitude · 12 s · 120 frames · 1 vehicle</span></header>
<h1>Where do we lose the car?</h1>
<div id="grid"><section>
<nav id="layers" aria-label="Box overlay">
  <button id="raw" aria-pressed="true">Raw detector</button>
  <button id="tracker" aria-pressed="false">Tracker</button>
  <span id="overlay"></span>
</nav>
<div id="image"><img id="photo" alt="Recorded simulation frame">
<svg id="boxes" viewBox="0 0 640 360" aria-hidden="true"></svg></div>
<nav><button id="play">Play</button><button id="prev" aria-label="Previous frame">←</button>
<button id="next" aria-label="Next frame">→</button><span id="status"></span></nav>
<svg id="timeline" viewBox="0 0 600 22" preserveAspectRatio="none" aria-label="Frame outcomes by colour"></svg>
<input id="seek" type="range" min="0" value="0" aria-label="Frame number">
<nav id="jumps" aria-label="Jump to the first example of each outcome"></nav>
<p id="reason" aria-live="polite"></p>
</section><aside>
<h2>Current frame</h2>
<table><tbody>
<tr><th>Raw car detection</th><td id="detection"></td></tr>
<tr><th>Tracker ID</th><td id="identity"></td></tr>
<tr><th>Position error · PX4</th><td id="error"></td></tr>
</tbody></table>
<h2 class="metric">Losses over the flight</h2>
<table><thead><tr><th>Stage</th><th>Remaining</th><th>Lost here</th></tr></thead><tbody id="stages"></tbody></table>
<p id="rule"></p>
<h2 class="metric">Position coverage</h2>
<table><tbody><tr><th>ID check disabled</th><td id="any" class="number"></td></tr>
<tr class="focus"><th>Consistent ID required</th><td id="strict" class="number"></td></tr></tbody></table>
<p id="summary"></p>
</aside></div>
<footer>Recorded YOLO11n detections before tracking and BoT-SORT boxes with assigned IDs.
Positions use the unfiltered output and PX4 pose. Matches use Gazebo ground truth for scoring only.</footer>
</main><script>
'use strict';
const data=/*DATA*/null;
const el=id=>document.getElementById(id), frames=data.frames, total=frames.length;
const outcomes={
  miss:['No detection','#bd5029','No raw car box. Tracking and geolocation have no input.'],
  untracked:['No ID','#cb8910','The detector found the car. A position is available, but the tracker assigned no ID.'],
  other:['Other ID','#7254a8','The tracker assigned a different ID. The position counts only when the ID check is relaxed.'],
  kept:['Consistent ID','#09716e','The detection, track ID and position all pass the end-to-end check.']
};
const stages=[['Opportunities',total],['Matched raw detection',data.located],
  ['Tracker ID assigned',data.tracked],['Consistent ID',data.counts.kept],['End-to-end position',data.counts.kept]];
el('stages').innerHTML=stages.map(([label,n],i)=>{
  const lost=i?stages[i-1][1]-n:0;
  return '<tr><td>'+label+'</td><td>'+n+'</td><td class="'+(lost?'mark':'')+'">'+(i?lost:'—')+'</td></tr>';
}).join('');
el('rule').textContent='For this single car, ID '+data.canonical+' was the most frequent matched ID over the full flight. This check is retrospective.';
el('any').textContent=data.located+' / '+total;
el('strict').textContent=data.counts.kept+' / '+total;
el('summary').textContent='All '+data.located+' matched detections yielded positions, including '+data.counts.untracked+' without an ID and '+data.counts.other+' with another ID.';
el('seek').max=total-1;
el('timeline').innerHTML=frames.map((f,i)=>'<rect x="'+(i*5)+'" width="5.1" height="22" fill="'+outcomes[f.state][1]+'"/>').join('')+
  '<rect id="cursor" width="5" y="1" height="20" fill="#102735" stroke="white" stroke-width="1.5"/>';
for(const [key,[label,color]] of Object.entries(outcomes)){
  const button=document.createElement('button');
  button.dataset.state=key;
  button.style.setProperty('--tone',color);
  button.innerHTML='<strong>'+data.counts[key]+'</strong>'+label;
  const first=frames.findIndex(f=>f.state===key);
  button.title='Jump to frame '+first;
  button.onclick=()=>jump(first);
  el('jumps').append(button);
}
let idx=0,timer=null,tracker=false;
function overlay(){
  const f=frames[idx],box=tracker?f.trackBox:f.rawBox;
  el('raw').setAttribute('aria-pressed',!tracker);
  el('tracker').setAttribute('aria-pressed',tracker);
  el('boxes').innerHTML='';
  el('overlay').textContent=tracker?(box?'Track ID '+f.id:'No track ID'):(box?'Raw car box':'No raw car box');
  if(!box)return;
  const [x,y,u,v]=box,color=tracker?'#ffe572':'#59f5e2';
  const label=tracker?'ID '+f.id:'Car '+f.confidence.toFixed(2);
  el('boxes').innerHTML='<rect fill="none" stroke="'+color+'" stroke-width="1.8" x="'+x+'" y="'+y+'" width="'+(u-x)+'" height="'+(v-y)+'"/>'+
    '<rect x="'+x+'" y="'+(y-22)+'" width="75" height="21" fill="#102735"/>'+
    '<text x="'+(x+5)+'" y="'+(y-7)+'" font-weight="bold" font-size="14" fill="'+color+'">'+label+'</text>';
}
function show(i){
  idx=Math.min(total-1,Math.max(0,i));
  const f=frames[idx];
  el('photo').src='frames_8301/'+String(idx).padStart(6,'0')+'.png';
  el('status').textContent='Frame '+idx+' / '+(idx/10).toFixed(1)+' s';
  el('seek').value=idx;
  el('cursor').setAttribute('x',5*idx);
  for(const b of el('jumps').children)b.classList.toggle('selected',b.dataset.state===f.state);
  el('detection').textContent=f.rawBox?'Confidence '+f.confidence.toFixed(3):'None';
  el('identity').textContent=f.id==null?'None':f.id+(f.state==='kept'?' · consistent':' · other');
  el('error').textContent=f.error==null?'No position':f.error.toFixed(3)+' m';
  el('reason').textContent=outcomes[f.state][2];
  overlay();
}
function stop(){clearInterval(timer);timer=null;el('play').textContent='Play'}
function jump(i){stop();show(i)}
el('play').onclick=()=>{
  if(timer)return stop();
  if(idx===total-1)show(0);
  el('play').textContent='Pause';
  timer=setInterval(()=>{show(idx+1);if(idx===total-1)stop()},100);
};
el('prev').onclick=()=>jump(idx-1);
el('next').onclick=()=>jump(idx+1);
el('seek').oninput=e=>jump(+e.target.value);
el('timeline').onclick=e=>{
  const r=el('timeline').getBoundingClientRect();
  jump(Math.floor((e.clientX-r.left)/r.width*total));
};
el('raw').onclick=()=>{tracker=false;overlay()};
el('tracker').onclick=()=>{tracker=true;overlay()};
show(0);
</script></body></html>
"""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--loss-source", type=Path, default=LOSS_ROOT)
    p.add_argument("--output", type=Path, default=DEFAULT)
    p.add_argument("--refresh", action="store_true", help="Overwrite replay files in an existing output directory")
    args = p.parse_args()
    package(args.source, args.output, args.loss_source, refresh=args.refresh)
