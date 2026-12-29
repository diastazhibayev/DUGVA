"""CPU throughput on real 4K frames. Compare exactly the same tracker sequence."""
import sys, os, json, hashlib, time, statistics
from pathlib import Path

HOME=Path(__file__).resolve().parent
ROOT=HOME.parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]


def main():
    os.chdir(ROOT)
    (HOME/'.work/vision_benchmark').mkdir(exist_ok=True,parents=True)
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false',
                      YOLO_CONFIG_DIR=str(HOME/'.work/vision_benchmark'))
    from scripts.agi_run import CLIPS, MODEL, PROFILE, WEIGHTS, ordered_images, sha
    import torch, cv2
    from ultralytics.utils import torch_utils
    from uav_monitoring.vision import UltralyticsBotSort, resolve_tracker_config
    if sha(MODEL)!=WEIGHTS or sha(Path(resolve_tracker_config('botsort_motion.yaml')))!=PROFILE:
        raise ValueError('Wrong weights or tracker profile')
    torch_utils.NUM_THREADS=4
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    result={}
    for key in ('cam3_3','cam4_4'):
        cam,ids=CLIPS[key]
        ref=json.loads((ROOT/f'runs/agi_coop/vision_960/{key}.json').read_bytes())['frames']
        trials=[]
        for fast in [False,True,True,False,False,True]:
            torch.manual_seed(42)
            cv2.setRNGSeed(42)
            model=UltralyticsBotSort(str(MODEL), tracker='botsort_motion.yaml', confidence=.3,
                   imgsz=960,iou=.7,classes=[3,4,5,8],annotate=False,record_detector=True,
                   cpu_threads=4,device='cpu')
            # Warm up on frame 0 in every run. Time the next 24, including drain.
            s0,h0,first=next(ordered_images(cam,ids[:1]))
            if int(ref[0]['source_id'])!=s0 or ref[0]['sha256']!=h0:
                raise ValueError('Warm-up frame changed')
            model.track(first)
            del first
            boxes=[]
            start=time.perf_counter()
            for source,h,frame in ordered_images(cam,ids[1:25],prefetch=fast):
                tracks,_=model.track(frame)
                boxes.append((source,h,model.detector_boxes,[
                    dict(id=t.tracking_id,cls=t.class_name,confidence=t.confidence,
                         bbox=[t.bbox.x1,t.bbox.y1,t.bbox.x2,t.bbox.y2])
                    for t in tracks if t.tracking_id is not None]))
            sec=time.perf_counter()-start
            if any(int(b['source_id'])!=s or b['sha256']!=h for (s,h,_,_),b in zip(boxes,ref[1:25],strict=True)):
                raise ValueError('Input frames changed')
            n=sum(raw==b['detector'] and tr==b['tracks'] for (_,_,raw,tr),b in zip(boxes,ref[1:25]))
            digest=hashlib.sha256(json.dumps(boxes,sort_keys=True,allow_nan=False).encode()).hexdigest()
            if trials and digest!=trials[0]['predictions']: raise ValueError('Inference drift')
            trials.append(dict(prefetch=fast,seconds=sec,predictions=digest,exact_archive_frames=n))
            print(key,fast,round(24/sec,2),n,flush=True)
        result[key]=dict(frames=24, trials=trials, **{label:statistics.median(24/x['seconds']
            for x in trials if x['prefetch']==fast) for fast,label in [(False,'baseline_fps'),(True,'prefetch_fps')]})
    print(json.dumps(result,indent=2))
    (HOME/'results/quality_vision.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
