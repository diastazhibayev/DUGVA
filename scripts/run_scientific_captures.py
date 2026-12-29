"""Record scenario 06 with the physical magnetic model and seed 202."""
import json
from pathlib import Path
import types
import yaml
from dataset_generator import runner
from scripts.diagnose_gazebo_orientation import analyze


class MagneticRecorder(runner.Recorder):
    def subscribe(self, timeout=90):
        super().subscribe(timeout)
        from gz.msgs10.magnetometer_pb2 import Magnetometer
        topics = [t for t in self.topics['discovered'] if t.endswith('/magnetometer')]
        if len(topics) != 1: raise RuntimeError('Expected exactly one magnetometer topic')
        self.mag_topic = topics[0]
        self.mag_handle = (self.folder/'magnetometer_raw.jsonl').open('w')
        def callback(msg):
            with self.lock:
                if not self.mag_handle.closed:
                    self.mag_handle.write(json.dumps(dict(timestamp=self.stamp(msg.header.stamp),
                         field_tesla_named_values=[msg.field_tesla.x,msg.field_tesla.y,msg.field_tesla.z]))+'\n')
        self.mag_callback = callback
        if not self.node.subscribe(Magnetometer, self.mag_topic, callback):
            raise RuntimeError('Magnetometer subscription failed')

    def close(self):
        if hasattr(self, 'mag_topic'):
            self.node.unsubscribe(self.mag_topic)
            with self.lock: self.mag_handle.close()
        super().close()


def main(root):
    root.mkdir(parents=True,exist_ok=False)
    (root/'capture_script.py').write_bytes(Path(__file__).read_bytes())
    runner.Recorder=MagneticRecorder
    results=[]
    seed, mode = 202, 'px4_wmm_physical'
    label=f'{mode}_{seed}'
    suite=yaml.safe_load(Path('configs/dataset_suite.yaml').read_text())
    suite.update(seed=seed,duration_s=20,wall_timeout_s=600,magnetic_model=mode)
    suite['scenarios']=[s for s in suite['scenarios'] if s['id']=='06']
    path=root/(label+'.yaml'); path.write_text(yaml.safe_dump(suite))
    print('START '+label,flush=True)
    result=runner.run(types.SimpleNamespace(suite=path,seed=None,smoke=False,
         wall_timeout=None,px4_root=None,profile='low',scenario=None,output=root/label,resume=False))
    entry=dict(seed=seed,magnetic_model=mode,result=result)
    if result==0:
        entry['orientation']=analyze(root/label/'06/attempt_001',root/(label+'_analysis'))
    results.append(entry); (root/'capture_results.json').write_text(json.dumps(results,indent=2))
    if result: raise RuntimeError('Invalid capture retained; inspect before continuing')


if __name__=='__main__':
    import sys
    main(Path(sys.argv[1]))
