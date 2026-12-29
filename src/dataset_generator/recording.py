"""Loss-accounted camera and independent Gazebo/PX4 source streams."""
from __future__ import annotations
import csv
import json
import threading
import time
import zlib
from queue import Queue, Full, Empty
import cv2
import numpy as np
from .common import write_json
from .live_sync import LivePairer


def in_capture_window(timestamp, start, end):
    """Gazebo stamps are nanoseconds. Use one half-open interval per recording."""
    return (start is not None and end is not None
            and round(start * 1e9) <= round(timestamp * 1e9) < round(end * 1e9))


class Recorder:
    def __init__(self, folder, profile, max_gap_s=.04, max_wait_s=.5):
        from gz.transport13 import Node
        self.node=Node(); self.folder=folder; self.profile=profile
        self.frames=[]; self.truth=[]; self.telemetry=[]; self.errors=[]
        self.sim_time=None; self.start=None; self.end=None; self.motion_start=None; self.dropped=0
        self.queue=Queue(maxsize=256); self.lock=threading.RLock()
        self.stop=threading.Event(); self.topics={}; self.last_clock=None
        (folder/'frames').mkdir()
        self.worker=threading.Thread(target=self._writer,daemon=True); self.worker.start()
        self.handles={name:(folder/f'{name}.jsonl').open('w') for name in ('ground_truth','telemetry_raw','clock_samples','camera_timing','synchronized_frames')}
        self.next_frame_id=0
        self.pairer=LivePairer(self._paired,max_gap_s,max_wait_s)

    def _paired(self,row):
        self.handles['synchronized_frames'].write(json.dumps(row)+'\n')
        self.handles['synchronized_frames'].flush()

    def poll_sync(self):
        with self.lock: self.pairer.poll()

    def _timing(self,msg):
        received=time.monotonic()
        row=json.loads(msg.data); row['received_monotonic_s']=received
        with self.lock: self.handles['camera_timing'].write(json.dumps(row)+'\n')

    def subscribe(self, timeout=90):
        from gz.msgs10.image_pb2 import Image
        from gz.msgs10.pose_v_pb2 import Pose_V
        from gz.msgs10.clock_pb2 import Clock
        from gz.msgs10.stringmsg_pb2 import StringMsg
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            topics=list(self.node.topic_list())
            images=[t for t in topics if '/dataset_uav/' in t and t.endswith('/image')]
            clocks=[t for t in topics if t=='/world/dataset/clock']
            if len(images)==1 and clocks and '/dataset/truth' in topics:
                self.topics={'image':images[0],'clock':clocks[0],'truth':'/dataset/truth','timing':'/dataset/camera_timing','discovered':topics}
                self.topics['services']=list(self.node.service_list())
                for cls,key,callback in ((StringMsg,'timing',self._timing),(Image,'image',self._image),(Pose_V,'truth',self._truth),(Clock,'clock',self._clock)):
                    if not self.node.subscribe(cls,self.topics[key],callback): raise RuntimeError(f'Subscription failed: {key}')
                return
            time.sleep(.2)
        raise TimeoutError(f'Camera/clock/truth discovery timed out; discovered {topics}')

    @staticmethod
    def stamp(stamp): return stamp.sec+stamp.nsec*1e-9

    def _clock(self,msg):
        t=self.stamp(msg.sim)
        with self.lock:
            if self.last_clock is not None and t<self.last_clock:
                self.errors.append('Simulation clock reset; new run required')
            self.last_clock=t; self.sim_time=t
            row={'simulation_s':t,'received_monotonic_s':time.monotonic()}
            self.handles['clock_samples'].write(json.dumps(row)+'\n')

    def _truth(self,msg):
        row={'timestamp':self.stamp(msg.header.stamp),'received_monotonic_s':time.monotonic(),'poses':[]}
        for data in msg.header.data:
            if data.key=='motion_start_sim_s':
                self.motion_start=float(data.value[0]); row['motion_start_sim_s']=self.motion_start
        for p in msg.pose:
            row['poses'].append({'entity_id':p.id,'name':p.name,
                'target_id':p.name if p.name.startswith('car_') else None,
                'position':[p.position.x,p.position.y,p.position.z],
                'quaternion':[p.orientation.w,p.orientation.x,p.orientation.y,p.orientation.z]})
        with self.lock:
            self.truth.append(row); self.handles['ground_truth'].write(json.dumps(row)+'\n')

    def add_telemetry(self,msg,received=None):
        received=time.monotonic() if received is None else received
        source=getattr(msg,'time_boot_ms',None)
        row={'type':msg.get_type(),'source_timestamp_s':source*.001 if source is not None else None,
             'source_clock':'PX4 boot / GZBridge synchronized simulation',
             'received_monotonic_s':received,'message':msg.to_dict(),
             'units':'MAVLink common message specification; local position metres NED, attitude quaternion wxyz FRD to NED'}
        if msg.get_type()=='ODOMETRY':
            row.update(source_timestamp_s=msg.time_usec*1e-6,source_clock='PX4 timestamp_sample / shared simulation clock')
        with self.lock:
            self.telemetry.append(row); self.handles['telemetry_raw'].write(json.dumps(row)+'\n')
            self.pairer.pose(row)

    def _image(self,msg):
        received=time.monotonic()  # Callback entry, before pixel conversion or disk work.
        try:
            t=self.stamp(msg.header.stamp)
            if not in_capture_window(t, self.start, self.end): return
            from gz.msgs10.image_pb2 import PixelFormatType
            fmt=PixelFormatType.Name(msg.pixel_format_type)
            channels={'RGB_INT8':3,'BGR_INT8':3,'RGBA_INT8':4,'BGRA_INT8':4,'L_INT8':1}.get(fmt)
            if channels is None: raise ValueError(f'Unsupported image format {fmt}')
            step=msg.step or msg.width*channels
            if step<msg.width*channels or len(msg.data)<step*msg.height: raise ValueError('Invalid image stride')
            raw=np.frombuffer(msg.data,np.uint8,count=step*msg.height).reshape(msg.height,step)
            # Keep conversion, OpenCV initialization and PNG compression off
            # the receive path; raw bytes remain owned by this queued array.
            image=raw[:,:msg.width*channels].reshape(msg.height,msg.width,channels)
            with self.lock:
                i=self.next_frame_id
                row=dict(frame_id=i,filename=f'frames/{i:06d}.png',capture_sim_s=t,
                         received_monotonic_s=received,width=msg.width,height=msg.height,
                         pixel_format=fmt,pixel_crc32=zlib.crc32(raw[:,:msg.width*channels].tobytes()))
                try: self.queue.put_nowait((row,image))
                except Full: self.dropped+=1; return
                self.next_frame_id+=1
                self.pairer.frame(row)
        except Exception as exc: self.errors.append(str(exc))

    def _writer(self):
        with (self.folder/'frame_index.csv').open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=['frame_id','filename','capture_sim_s','received_monotonic_s','width','height','pixel_format','pixel_crc32'])
            writer.writeheader()
            while not self.stop.is_set() or not self.queue.empty():
                try: row,image=self.queue.get(timeout=.1)
                except Empty: continue
                try:
                    fmt=row['pixel_format']
                    conversions={'RGB_INT8':cv2.COLOR_RGB2BGR,'RGBA_INT8':cv2.COLOR_RGBA2BGR,
                                 'BGRA_INT8':cv2.COLOR_BGRA2BGR,'L_INT8':cv2.COLOR_GRAY2BGR}
                    if fmt in conversions: image=cv2.cvtColor(image,conversions[fmt])
                    if not cv2.imwrite(str(self.folder/row['filename']),image): raise OSError('PNG write failed')
                    writer.writerow(row); handle.flush(); self.frames.append(row)
                except Exception as exc: self.errors.append(str(exc))
                finally: self.queue.task_done()

    def close(self):
        for key in ('image','truth','clock','timing'):
            if key in self.topics: self.node.unsubscribe(self.topics[key])
        self.stop.set(); self.worker.join(timeout=60)
        if self.worker.is_alive(): self.errors.append('Frame writer did not finish within 60s')
        with self.lock:
            self.pairer.poll(closing=True)
            for handle in self.handles.values(): handle.close()
        write_json(self.folder/'recording_report.json',{'dropped_queue':self.dropped,'errors':self.errors,'topics':self.topics})


def encode(folder,frames,profile):
    if not frames: raise ValueError('No frames to encode')
    path=folder/'video.mp4'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),profile['fps'],(profile['width'],profile['height']))
    if not writer.isOpened(): raise RuntimeError('OpenCV MP4 encoder unavailable')
    try:
        for row in frames:
            image=cv2.imread(str(folder/row['filename']))
            if image is None: raise ValueError(f"Cannot read {row['filename']}")
            writer.write(image)
    finally: writer.release()
    previews=[cv2.imread(str(folder/frames[i]['filename'])) for i in (0,len(frames)//2,len(frames)-1)]
    cv2.imwrite(str(folder/'preview.jpg'),np.concatenate(previews,axis=1))
