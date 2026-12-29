import json
from pathlib import Path
from .models import BoundingBox, TrackedDetection


class ReplayTracker:
    def __init__(self,path):
        self.input_paths = (Path(path),)
        self.handle=self.input_paths[0].open(); self.index=0
    def track(self,frame):
        record=json.loads(next(self.handle))
        self.detector_boxes = record.get('detector_boxes')
        if record['frame_id']!=self.index: raise ValueError('Replay frame order mismatch')
        self.index+=1
        return [TrackedDetection(t['tracking_id'],t['class_id'],t['class'],t['confidence'],
                 BoundingBox(**t['bbox'])) for t in record['targets']],frame.copy()
    def close(self): self.handle.close()
