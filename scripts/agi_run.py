"""Run the project's video adapter on the AGI-Coop sample, before reading any labels.

From repository root: python -m scripts.agi_run --imgsz 960
Run scripts.agi_score separately. Track state is never carried across gaps.
"""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time

DATA = Path('datasets/agi_coop/AGI_Coop_Demo/04062026_2')
OUT = Path('runs/agi_coop')
MODEL = Path('runs/detection_lab/weights/visdrone_yolo11n/7207f1d976e1e88a3806e8aadc438424d6375237/best.pt')
WEIGHTS = '97d78d933f46d693f68817fca253c728444aafcec92be42c86ad703ed67d40d5'
PROFILE = '4ccdc7e9e74f46bb0f629940dce2871664524f476040639ed4842675f25a6d0d'
RANGES = ((32,123), (3404,3568), (5419,5581), (6616,6747))
CLIPS = {f'cam{cam}_{i}': (cam, range(a,b+1)) for cam in (3,4)
         for i,(a,b) in enumerate(RANGES,1) if not (cam==4 and i==1)}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(path.suffix + '.tmp')
    staged.write_text(json.dumps(body, allow_nan=False, ensure_ascii=False, separators=(',',':')),encoding='utf8')
    staged.replace(path)


def ordered_images(cam, ids, *, prefetch=False):
    """Keep a single next JPEG in flight. Tracking stays on the calling thread."""
    import numpy as np
    import cv2

    def decode(source):
        data=(DATA/str(cam)/f'{source:06}.jpg').read_bytes()
        frame=cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_COLOR)
        if frame is None or frame.shape!=(2160,3840,3):
            raise ValueError(f'Wrong frame size for camera {cam}, frame {source}')
        return source, hashlib.sha256(data).hexdigest(), frame

    if not prefetch:
        yield from map(decode, ids)
        return
    from concurrent.futures import ThreadPoolExecutor
    it=iter(ids)
    with ThreadPoolExecutor(1, thread_name_prefix="jpeg") as pool:
        current=next(it,None)
        if current is None:
            return
        future=pool.submit(decode,current)
        for source in it:
            item=future.result()
            future=pool.submit(decode,source)
            yield item
        yield future.result()


def run_clip(name, cfg, out, previews, threads, *, prefetch=False):
    import cv2
    import torch
    from uav_monitoring.vision import UltralyticsBotSort
    cam, ids = CLIPS[name]
    torch.manual_seed(42)
    cv2.setRNGSeed(42)
    adapter = UltralyticsBotSort(str(MODEL), tracker='botsort_motion.yaml',
                     confidence=cfg['confidence'], imgsz=cfg['imgsz'], iou=cfg['iou'],
                     classes=cfg['classes'], annotate=False, record_detector=True,
                     cpu_threads=threads, device='cpu')
    if cfg.get('agnostic_nms'):
        # Experimental override scoped to this model instance. The shared adapter
        # and primary runs retain Ultralytics' class-aware NMS.
        adapter._model.overrides['agnostic_nms'] = True
    rows = []
    frames = OUT/'frames'/name
    if previews:
        frames.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    for index,(source,checksum,frame) in enumerate(ordered_images(cam,ids,prefetch=prefetch)):
        t=time.monotonic()
        tracks,_=adapter.track(frame)
        elapsed=time.monotonic()-t
        if bool(adapter._model.predictor.args.agnostic_nms) != cfg.get('agnostic_nms', False):
            raise RuntimeError('Model ignored the requested suppression mode')
        if adapter.detector_boxes is None:
            raise RuntimeError('Detector hook failed')
        objects=[]
        for t in tracks:
            if t.tracking_id is None:
                continue
            b=t.bbox
            objects.append(dict(id=t.tracking_id,bbox=[b.x1,b.y1,b.x2,b.y2],
                                cls=t.class_name,confidence=t.confidence))
        assert len({x['id'] for x in objects})==len(objects)
        if previews:
            thumb=cv2.resize(frame,(1536,864),interpolation=cv2.INTER_AREA)
            ok, jpg=cv2.imencode('.jpg',thumb,[cv2.IMWRITE_JPEG_QUALITY,91])
            if not ok: raise RuntimeError('Preview encode failed')
            (frames/f'{index}.jpg').write_bytes(jpg.tobytes())
        rows.append(dict(id=index,source_id=f'{source:06d}',sha256=checksum,
                         detector=adapter.detector_boxes,tracks=objects,vision_ms=elapsed*1000))
        if index%40==0 or index==len(ids)-1:
            print(name,cfg['imgsz'],index+1,'/',len(ids),'raw',len(adapter.detector_boxes),'tracked',len(objects),
                  'elapsed',round(time.monotonic()-start,1),flush=True)
    save(out,dict(clip=name,config=cfg,frames=rows))
    print('SAVED',out,sha(out),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--imgsz',type=int,default=960)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--no-previews',action='store_true')
    parser.add_argument('--prefetch',action='store_true',help='Decode one JPEG ahead of inference')
    parser.add_argument('--agnostic-nms',action='store_true',
                        help='Post-hoc diagnostic in a separate output directory')
    parser.add_argument('--pilot',type=int,help='Only the first N frames per clip, in a separate pilot folder')
    parser.add_argument('--wait',type=int,default=0,help='Seconds to await any remaining clips')
    parser.add_argument('--clips',nargs='+',choices=CLIPS,default=list(CLIPS))
    args=parser.parse_args()
    global OUT
    if args.agnostic_nms:
        OUT = OUT / f'nms_{args.imgsz}'
    if args.pilot:
        if args.pilot < 1:
            raise ValueError('Expected positive pilot size')
        OUT=OUT/f'pilot_{args.pilot}'
        for name in args.clips:
            cam,ids=CLIPS[name]
            CLIPS[name]=(cam,ids[:args.pilot])
    print('Loading vision dependencies',flush=True)
    import torch
    import cv2
    from ultralytics.utils import torch_utils
    from uav_monitoring.vision import resolve_tracker_config
    torch_utils.NUM_THREADS=args.threads
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(2)
    if sha(MODEL)!=WEIGHTS or sha(Path(resolve_tracker_config('botsort_motion.yaml')))!=PROFILE:
        raise RuntimeError('Model or tracker profile differs from the simulation setup')
    cfg=dict(weights_sha256=WEIGHTS,tracker_sha256=PROFILE,confidence=.30,iou=.70,
             classes=[3,4,5,8],imgsz=args.imgsz,fps=10,seed=42,threads=args.threads,
             versions={n:version(n) for n in ['torch','ultralytics','numpy','trackeval']},cv2=cv2.__version__)
    if args.agnostic_nms:
        cfg['agnostic_nms'] = True
    print(cfg,flush=True)
    pending=list(args.clips)
    waited=0
    while pending:
        for name in list(pending):
            cam,ids=CLIPS[name]
            dest=OUT/f'vision_{args.imgsz}'/(name+'.json')
            if dest.exists():
                old=json.loads(dest.read_text(encoding='utf8'))
                if old['config']!=cfg or len(old['frames'])!=len(ids):
                    raise ValueError(f'Existing file differs: {dest}')
                print('Already complete',name,flush=True)
                pending.remove(name)
                break
            if not all((DATA/str(cam)/f'{source:06}.jpg').exists() for source in ids):
                continue
            print('START',name,flush=True)
            run_clip(name,cfg,dest,not args.no_previews,args.threads,prefetch=args.prefetch)
            pending.remove(name)
            break
        else:
            if waited>=args.wait:
                raise FileNotFoundError(f'Missing source frames: {pending}')
            if waited%60==0: print('Waiting on images',pending,flush=True)
            time.sleep(3)
            waited+=3


if __name__=='__main__':
    main()
