"""Strict prepared input, real YOLO/BoT-SORT and paired projection/filter ablations."""
import argparse
import copy
import hashlib
import json
import time
import numpy as np
from pathlib import Path
import cv2
from dataset_generator.common import write_json
from dataset_generator.prepare_framework import prepare
from dataset_generator.framework_benchmark import score
from dataset_generator.validation import read_jsonl
from uav_monitoring.replay import ReplayTracker
from uav_monitoring.config import PipelineConfig
from uav_monitoring.pipeline import VideoPipeline


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--captures',type=Path)
    inputs.add_argument('--dataset', type=Path, action='append', help='Explicit Gazebo attempt directory')
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--uncertainty', type=Path)
    parser.add_argument('--study', action='store_true',
                        help='Also evaluate TrackEval identities, latency and bottom-centre replay')
    parser.add_argument('--tracker', choices=['botsort_reid.yaml', 'botsort_motion.yaml'],
                        default='botsort_reid.yaml')
    args=parser.parse_args()
    import torch
    from ultralytics.utils import torch_utils
    torch_utils.NUM_THREADS = 2
    torch.set_num_threads(2); torch.manual_seed(42); cv2.setNumThreads(2); cv2.setRNGSeed(42)
    args.output.mkdir(parents=True,exist_ok=False)
    datasets = args.dataset or [args.captures / 'px4_wmm_physical_202/06/attempt_001']
    results=[]
    for dataset in datasets:
        label = '_'.join((dataset.parent.parent.name, dataset.parent.name, dataset.name))
        work=args.output/label; work.mkdir()
        manifest=json.loads((dataset/'manifest.json').read_text())
        prepared=work/'prepared'; preparation=prepare(dataset,prepared)
        cal=json.loads((dataset/'calibration.json').read_text())
        camera=work/'camera.json'; write_json(camera,dict(width=cal['width'],height=cal['height'],K=cal['K']))
        variants={}; pipelines={}
        profiles = [('ground', 0., 'center'), ('roof_1_5m', 1.5, 'center')]
        if args.study:
            profiles.append(('bottom', 0., 'bottom_center'))
        for variant, surface, anchor in profiles:
            folder=work/variant; folder.mkdir()
            config=PipelineConfig(video_path=prepared/'video.avi',telemetry_path=prepared/'telemetry.csv',strict=True,
                 model=str(args.model),classes=(3,4,5,8),device='cpu',camera_calibration_path=camera,
                 imgsz=args.imgsz, tracker=args.tracker, record_detector=True,
                 uncertainty_path=args.uncertainty, geolocation_anchor=anchor,
                 surface_height_m=surface,filter_geolocation=True,max_sync_gap_s=preparation['max_sync_gap_s'],
                 output_jsonl=folder/'targets.jsonl',output_video=folder/'annotated.mp4' if variant=='ground' else None)
            replay=ReplayTracker(work/'ground/targets.jsonl') if variant!='ground' else None
            print('START '+label+' '+variant,flush=True)
            started = time.perf_counter()
            try: summary=VideoPipeline(config,tracker=replay).run()
            finally:
                if replay: replay.close()
            summary.require_complete()
            pipelines[variant]=summary.as_dict()
            pipelines[variant]['wall_s'] = time.perf_counter() - started
        # All predictions exist before scoring reads target/camera truth.
        for variant, _, _ in profiles:
            folder=work/variant
            tracks = [] if args.study and variant == 'ground' else None
            raw=score(dataset,prepared,folder/'targets.jsonl',tracking_inputs=tracks)
            write_json(folder/'evaluation_raw.json',raw)
            records=read_jsonl(folder/'targets.jsonl')
            if tracks is not None:
                from scripts.evaluate_tracking import metrics
                from scripts.evaluate_detection import peak_rss_mib
                truth = {i: gt for i, (gt, _) in enumerate(tracks, 1)}
                raw['tracking'] = metrics(truth, {}, [pred for _, pred in tracks])
                warm = [1000 / r['processing_fps'] for r in records[1:] if r['processing_fps']]
                pipelines[variant].update(
                    wall_fps=len(records)/pipelines[variant]['wall_s'],
                    peak_process_rss_mib=peak_rss_mib(),
                    warm_frames=len(warm),
                    compute_ms_p50_p95=np.percentile(warm, [50,95]).tolist() if warm else None)
            with (folder/'filtered_scoring.jsonl').open('w') as handle:
                for record in records:
                    item=copy.deepcopy(record)
                    for target in item['targets']:
                        target.pop('uncertainty', None)
                        loc=target.get('filtered_geolocation',{})
                        target['latitude']=loc.get('latitude'); target['longitude']=loc.get('longitude')
                    handle.write(json.dumps(item)+'\n')
            filtered=score(dataset,prepared,folder/'filtered_scoring.jsonl')
            write_json(folder/'evaluation_filtered.json',filtered)
            variants[variant]=dict(raw=raw['aggregate']['detector_pixel_px4_pose'],
                                  stages=raw['stage_metrics'], filtered_stages=filtered['stage_metrics'],
                                  uncertainty_check=raw['uncertainty_check'],
                                  filtered=filtered['aggregate']['detector_pixel_px4_pose'],
                                  per_target_raw=raw['per_target'],detected_cars=raw['detected_cars'],
                                  matched_cars=raw['matched_cars'],id_changes=raw['id_changes_between_unambiguous_matches'],
                                  unavailable_telemetry_frames=raw['unavailable_telemetry_frames'])
            if tracks is not None:
                variants[variant]['tracking'] = raw['tracking']
        results.append(dict(dataset=str(dataset),label=label,variants=variants,pipelines=pipelines,
                            capture={k:manifest[k] for k in ('scenario','seed','profile','frame_count')}))
        write_json(args.output/'report.json',dict(datasets=results,model=str(args.model),
             weights_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
             scoring='Unique image-space full mesh IoU>=0.25; all variants share detections. Filtered scoring is explicit coordinate substitution after inference.',
             domain='simulation', complete=len(results)==len(datasets),
             uncertainty_sigmas=json.loads(args.uncertainty.read_text()) if args.uncertainty else None,
             vision=dict(imgsz=args.imgsz, tracker=args.tracker, confidence=config.confidence,
                         nms_iou=config.iou, classes=config.classes)))
        print(label+' RESULTS '+json.dumps(variants['ground']['raw']),flush=True)


if __name__=='__main__': main()
