"""Score saved AGI-Coop predictions and export the Flight review manifest.

python -m scripts.agi_score --imgsz 960 1280
The vision step is run separately. No model parameters are learned here.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts.agi_geometry import AGICamera
from scripts.agi_run import CLIPS, DATA, OUT, save, sha
from scripts.evaluate_tracking import metrics as trackeval_metrics
from scripts.evaluate_detection import ignored, iou


def describe(errors):
    arr=np.asarray(errors, dtype=float)
    if not len(arr):
        return dict(n_pairs=0,mean_m=None,rmse_m=None,median_m=None,p95_m=None,within_2m=0)
    assert np.isfinite(arr).all()
    return dict(n_pairs=len(arr),mean_m=float(arr.mean()),rmse_m=float(np.sqrt(np.mean(arr**2))),
                median_m=float(np.median(arr)),p95_m=float(np.percentile(arr,95)),
                within_2m=int((arr<=2.).sum()))


def project(camera, fid, objects, tracks):
    result=[]
    for obj in objects:
        a,b,c,d=obj['bbox']
        u,v=(a+c)*.5,(b+d)*.5
        x,y=camera.project(fid,u,v)
        rec=dict(obj,x=x,y=y,in_area=camera.in_area(x,y))
        if tracks:
            rec['upper']=camera.project(fid,u,v,height=.75)
        result.append(rec)
    return result


def select(objects, refs, border):
    return [p for p in objects if p['in_area'] and (
        not ignored(p['bbox'],border) or
        any(iou(p['bbox'],r['bbox'])>=.5 for r in refs))]


def detect_pairs(predicted, refs):
    remaining=set(range(len(refs)))
    found={}
    for index in sorted(range(len(predicted)),key=lambda i:-predicted[i]['confidence']):
        overlap,j=max(((iou(predicted[index]['bbox'],refs[k]['bbox']),k)
                       for k in remaining),default=(-1,None))
        if overlap>=.5:
            remaining.remove(j)
            found[refs[j]['id']]=index
    return found


def track_pairs(predicted,refs,previous):
    # Same continuity rule and order of assignment as evaluate_tracking.continuity.
    similarities=np.array([[iou(r['bbox'],p['bbox']) for p in predicted]
                           for r in refs],float).reshape(len(refs),len(predicted))
    scores=similarities.copy()
    for i,r in enumerate(refs):
        for j,p in enumerate(predicted):
            if previous.get(r['id'])==p['id']:
                scores[i,j]+=1000.
    scores[similarities<.5]=0.
    rows,cols=linear_sum_assignment(-scores)
    return {int(j):(refs[i],float(similarities[i,j]))
            for i,j in zip(rows,cols,strict=True) if scores[i,j]>0}


def identity_map(counts):
    if not counts: return {}
    refs=sorted({k[0] for k in counts})
    tracks=sorted({k[1] for k in counts})
    matrix=np.array([[counts[r,t] for t in tracks] for r in refs])
    rows,cols=linear_sum_assignment(-matrix)
    return {refs[i]:tracks[j] for i,j in zip(rows,cols,strict=True) if matrix[i,j]}


def add_motion(frames):
    # Endpoint displacement over a centred window, in seconds of the 10 Hz vehicle clock.
    by_id=defaultdict(dict)
    for i,f in enumerate(frames):
        for ref in f['ref_boxes']:
            by_id[ref['id']][i]=ref
    for series in by_id.values():
        for i,ref in series.items():
            start=end=i
            while start>i-5 and start-1 in series: start-=1
            while end<i+5 and end+1 in series: end+=1
            speed=None
            if end-start>=5:
                first,last=series[start],series[end]
                speed=10*math.hypot(last['x']-first['x'],last['y']-first['y'])/(end-start)
            ref['speed_mps']=speed
            ref['moving']=speed is not None and speed>=2.


def score_clip(name, frames, camera, preview, size):
    truth={}
    tracked=[]
    cooccurrence=Counter()
    previous={}
    clip=[]
    n_det=tp_det=0
    for i,rec in enumerate(frames):
        fid=rec['source_id']
        projected=camera.references(fid,full_only=False)
        refs=[r for r in projected if r['full'] and r['in_area']]
        border=[r['bbox'] for r in projected if not r['full']]
        det=select(rec['detector'],refs,border)
        tracks=select(rec['tracks'],refs,border)
        raw=detect_pairs(det,refs)
        pairs=track_pairs(tracks,refs,previous)
        previous={r['id']:tracks[j]['id'] for j,(r,_) in pairs.items()}
        cooccurrence.update(previous.items())
        truth[i+1]={r['id']:r['bbox'] for r in refs}
        tracked.append({p['id']:p['bbox'] for p in tracks})
        assert len(tracked[-1])==len(tracks) and len(truth[i+1])==len(refs)
        n_det+=len(det)
        tp_det+=len(raw)
        for r in refs:
            r['detected']=r['id'] in raw
        points=[]
        for j,p in enumerate(tracks):
            q={k:p[k] for k in ('id','bbox','cls','confidence','x','y')}
            q.update(ref_id=None,error=None,ref_x=None,ref_y=None,strict=False)
            if j in pairs:
                ref,overlap=pairs[j]
                err=math.hypot(p['x']-ref['x'],p['y']-ref['y'])
                upper=math.dist(p['upper'],[ref['x'],ref['y']])
                q.update(ref_id=ref['id'],error=err,ref_x=ref['x'],ref_y=ref['y'],
                         error_h075=upper,iou=overlap,raw_match=ref['id'] in raw)
            points.append(q)
        image=preview/name/f'{i}.jpg'
        if not image.is_file(): raise FileNotFoundError(image)
        clip.append(dict(id=i,source_id=fid,image=image.as_posix(),points=points,ref_boxes=refs,
                         n_detector=len(det),tp_detector=len(raw)))
    add_motion(clip)
    mapping=identity_map(cooccurrence)
    for frame in clip:
        byid={r['id']:r for r in frame['ref_boxes']}
        for p in frame['points']:
            if p['ref_id'] is None: continue
            p['consistent']=mapping.get(p['ref_id'])==p['id']
            p['moving']=byid[p['ref_id']]['moving']
            p['valid']=bool(p['raw_match'] and p['consistent'])
            p['strict']=p['valid'] and p['error']<=2
    track=trackeval_metrics(truth,{},tracked)
    summary=summarise(clip)
    assert summary['n_pairs']==track.get('CLR_TP',0)
    assert summary['n_ref']==track['gt_boxes']
    assert summary['n_pred']-summary['n_pairs']==track['CLR_FP']
    assert n_det==summary['n_det'] and tp_det==summary['tp_det']
    assert summary['n_strict']<=tp_det and summary['n_strict']<=summary['within_2m']
    label='Hover' if name.startswith('cam3') else 'Escort'
    return dict(id=name,title=f'{label} · Clip {name[-1]} · {size} px',fps=10,
                width=camera.width,height=camera.height,frames=clip,summary=summary,tracking=track)


def summarise(frames):
    refs=[r for f in frames for r in f['ref_boxes']]
    pred=[p for f in frames for p in f['points']]
    matched=[p for p in pred if p['ref_id'] is not None]
    valid=[p for p in matched if p['valid']]
    moving=[p for p in matched if p['moving']]
    return dict(n_frames=len(frames),n_ref=len(refs),n_pred=len(pred),
                n_det=sum(f['n_detector'] for f in frames),tp_det=sum(f['tp_detector'] for f in frames),
                n_valid=len(valid),n_strict=sum(p['strict'] for p in matched),
                **describe([p['error'] for p in matched]),
                moving=dict(n_ref=sum(r['moving'] for r in refs),n_strict=sum(p['strict'] for p in moving),
                            **describe([p['error'] for p in moving])),
                h075=describe([p['error_h075'] for p in matched]),
                h075_better=sum(p['error_h075']<p['error'] for p in matched),
                valid=describe([p['error'] for p in valid]))


def camera_summary(clips):
    report=summarise([f for c in clips for f in c['frames']])
    for key in ('HOTA','IDF1','DetA','AssA'):
        scores=[c['tracking'][key] for c in clips if c['tracking'].get(key) is not None]
        report[key]=float(np.mean(scores)) if scores else None
    report['IDSW']=sum(c['tracking'].get('IDSW',0) for c in clips)
    report['Frag']=sum(c['tracking'].get('Frag',0) for c in clips)
    return report


def index_pairs(clips):
    return {(c['id'],f['source_id'],p['ref_id']):p for c in clips for f in c['frames']
            for p in f['points'] if p['ref_id'] is not None}


def compare_views(pairs):
    shifts=[]
    for (label,fid,ref),p in pairs.items():
        if not label.startswith('cam3'):continue
        q=pairs.get((label.replace('cam3','cam4'),fid,ref))
        if q:
            shifts.append(math.hypot(p['x']-q['x'],p['y']-q['y']))
    return describe(shifts)


def export_pairs(clips, path):
    with path.open('w',encoding='utf8',newline='') as handle:
        writer=csv.writer(handle)
        writer.writerow(['clip','frame','source_id','ref_id','ref_class','ref_x','ref_y','speed_mps',
                         'detected','track_id','track_class','x','y','iou','consistent','error_m','error_h075_m','strict'])
        for clip in clips:
            for f in clip['frames']:
                byref={p['ref_id']:p for p in f['points'] if p['ref_id'] is not None}
                for r in f['ref_boxes']:
                    o=byref.get(r['id'],{})
                    writer.writerow([clip['id'],f['id'],f['source_id'],r['id'],r['cls'],
                        r['x'],r['y'],r['speed_mps'],int(r['detected']),
                        *[o.get(k) for k in ('id','cls','x','y','iou','consistent','error','error_h075')],
                        int(o.get('strict',False))])


def evaluate(out,names,size,pilot,wait=0):
    cameras={i:AGICamera(DATA/f'camera_{i}.json') for i in (3,4)}
    clips=[]
    seals={}
    pending=list(names)
    waited=0
    while pending:
        name=next((k for k in pending if (out/f'vision_{size}'/(k+'.json')).is_file()
                   and (out/'frames'/k/f'{(pilot or len(CLIPS[k][1]))-1}.jpg').exists()),None)
        if name is None:
            if waited>=wait: raise FileNotFoundError(f'Missing runs {pending}')
            time.sleep(5)
            waited+=5
            continue
        pending.remove(name)
        cam,ids=CLIPS[name]
        if pilot:ids=ids[:pilot]
        path=out/f'vision_{size}'/(name+'.json')
        vision=json.loads(path.read_text(encoding='utf8'))
        assert vision['clip']==name and vision['config']['imgsz']==size
        assert [int(r['source_id']) for r in vision['frames']]==list(ids)
        frames=[]
        for i,r in enumerate(vision['frames']):
            assert r['id']==i
            fid=r['source_id']
            frames.append(dict(id=i,source_id=fid,
                          tracks=project(cameras[cam],fid,r['tracks'],True),
                          detector=project(cameras[cam],fid,r['detector'],False)))
        # Store both projected estimates before looking at evaluation labels.
        estimates=out/f'projected_{size}'/(name+'.json')
        save(estimates,dict(vision_sha256=sha(path),camera_sha256=sha(DATA/f'camera_{cam}.json'),frames=frames))
        seals[name]=dict(vision=sha(path),projection=sha(estimates))
        clip=score_clip(name,frames,cameras[cam],out/'frames',size)
        save(out/f'evaluated_{size}'/(name+'.json'),clip)
        clips.append(clip)
        s=clip['summary']
        print(size,name,{k:s[k] for k in ('n_ref','n_det','tp_det','n_pred','n_pairs','n_strict','mean_m')},flush=True)
    clips.sort(key=lambda c:names.index(c['id']))
    per_camera={label:camera_summary([c for c in clips if c['id'].startswith(prefix)])
                for label,prefix in [('hover','cam3'),('escort','cam4')]
                if any(c['id'].startswith(prefix) for c in clips)}
    pairs=index_pairs(clips)
    report=dict(settings=vision['config'],cameras=per_camera,
                clips={c['id']:{**c['summary'],'tracking':c['tracking']} for c in clips},
                cross_view=compare_views(pairs),sha256=seals)
    save(out/f'summary_{size}.json',report)
    export_pairs(clips,out/f'observations_{size}.csv')
    save(out/('viewer.json' if size==960 else f'viewer_{size}.json'),dict(clips=clips))
    return pairs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--imgsz',type=int,nargs='+',default=[960,1280])
    parser.add_argument('--agnostic-nms', action='store_true',
                        help='Score the separate post-hoc suppression diagnostic')
    parser.add_argument('--pilot',type=int)
    parser.add_argument('--wait',type=int,default=0,help='Wait up to N seconds for saved vision outputs')
    parser.add_argument('--clips',nargs='+',choices=CLIPS,default=list(CLIPS))
    args=parser.parse_args()
    out = OUT
    if args.agnostic_nms:
        if len(args.imgsz) != 1:
            parser.error('Supply one --imgsz for the separate suppression experiment')
        out = out / f'nms_{args.imgsz[0]}'
    if args.pilot:
        out = out / f'pilot_{args.pilot}'
    if not args.pilot and set(args.clips)!=set(CLIPS):
        raise ValueError('A partial run needs --pilot for separate output')
    if len(args.imgsz)!=len(set(args.imgsz)):
        raise ValueError('Duplicate input size')
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={size:pool.submit(evaluate,out,args.clips,size,args.pilot,args.wait) for size in args.imgsz}
        runs={size:job.result() for size,job in jobs.items()}
    if len(runs)==2:
        a,b=args.imgsz
        comparison={}
        for prefix in ('cam3','cam4'):
            keys=[k for k in runs[a].keys() & runs[b].keys() if k[0].startswith(prefix)]
            comparison[prefix]={str(size):describe([runs[size][k]['error'] for k in sorted(keys)]) for size in args.imgsz}
        save(out/'matched_both.json',comparison)


if __name__=='__main__':
    main()
