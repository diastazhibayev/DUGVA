"""Synthetic ENU street trajectories. Run with Blender 4.5 in background mode."""
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from replay import ROOT, DATA, intrinsic, digest, write_json, project
from uav_monitoring.geolocation import FlatGroundGeolocator

OUT = ROOT / 'runs/blender_motion'
CLIPS = ROOT / 'deliverables/Simulation_V2_Motion'
FPS = 10
# Constant speeds in km/h, east positive. Separate northward passes below.
SPEEDS = {7:(60,0), 8:(80,0), 11:(20,10), 12:(20,20), 16:(60,30),
          17:(20,-10), 18:(40,-20), 19:(60,-30), 20:(20,0), 21:(40,0),
          22:(20,30), 27:(40,40), 28:(30,0), 29:(20,0), 30:(40,0),
          31:(25,0), 32:(40,0), 33:(0,0), 34:(30,15), 39:(40,0), 40:(40,20)}
IDS = [8,7,12,11,*range(16,41)]
CAL = json.loads((DATA/'calibration.json').read_text(encoding='utf8'))
K = intrinsic(CAL, 1920, 1080)


def trajectory(n, repeat):
    duration = 20 if n in (23,24,25,26) else 12
    t = np.arange(duration*FPS)/FPS
    mid = len(t)//2
    offset = -3 if repeat == 1 else 3
    z = {35:25, 36:65, 37:100}.get(n,40)
    angle = math.radians(45 if n == 38 else 0)
    c, s = math.cos(angle), math.sin(angle)
    R = [[0,-1,0],[s,0,c],[-c,0,s]]

    def speed(value):
        return np.full_like(t,value/3.6)

    def integrate(v):
        return np.r_[0,np.cumsum((v[1:]+v[:-1])/(2*FPS))]

    car, drone = map(speed,SPEEDS.get(n,(30,0)))
    north = speed({20:10,21:20}.get(n,0))
    profiles = {23:([0,4,12],[0,0,40]), 24:([0,8,16],[40,40,0]),
                25:([0,5,9,12,18],[0,36,0,0,36]), 27:([0,5,7],[40,40,0])}
    if n in profiles or n == 26:
        car = np.interp(t,*profiles[23 if n == 26 else n])/3.6
    if n == 26:
        drone = car.copy()
    if n == 28:
        drone = np.interp(t,[0,6,12],[0,60,0])/3.6
    dx, dy = integrate(drone), integrate(north)
    dx -= dx[mid] + (9 if n == 26 else 0)
    dy -= dy[mid] + z*math.tan(angle)
    actors = {}

    def add(v, lane, shift=0):
        y = np.broadcast_to(lane,t.shape)
        vy = np.gradient(y,1/FPS)
        dist = integrate(v)
        actors[f'car_{len(actors)+1:02}'] = (dist-dist[mid]+offset+shift, y,
            np.arctan2(vy,v), integrate(np.hypot(v,vy)), v, vy)

    lane = -1.4
    if n == 32:
        # Change lanes before passing and return after clearing the slower car.
        u = np.clip(np.minimum(t-1,11-t)/2.5,0,1)
        lane = -1.4 + 2.8*u*u*(3-2*u)
    add(car,lane)
    if n in (29,30):
        add(-car,1.4)
    elif n == 31:
        add(speed(35),-1.4,25)
    elif n == 32:
        add(speed(20),-1.4)
    elif n == 33:
        add(speed(-30),1.4)
    elif n == 34:
        add(speed(20),-1.4,-26)
        add(speed(-40),1.4)

    poses, telemetry = [], []
    origin = CAL['origin']
    for i,time in enumerate(t):
        cars, velocities = {}, {}
        for name,(x,y,a,d,v,w) in actors.items():
            ca, sa = math.cos(a[i]), math.sin(a[i])
            cars[name] = [[x[i],y[i],0],[[ca,-sa,0],[sa,ca,0],[0,0,1]],d[i]]
            velocities[name] = [v[i],w[i],0]
        poses.append(dict(frame_id=i,capture_sim_s=time,camera=[dx[i],dy[i],z],R=R,
                          cars=cars,velocity_enu_m_s=dict(camera=[drone[i],north[i],0],**velocities)))
        lat,lon = FlatGroundGeolocator._offset_wgs84(origin['latitude'],origin['longitude'],dy[i],dx[i])
        telemetry.append([time,lat,lon,z,0,math.degrees(angle),0])
    return poses, telemetry


def prepare():
    CLIPS.mkdir(parents=True,exist_ok=True)
    runs = []
    for n in IDS:
        for rep in (1,2):
            key = f's{n:02}_{rep}'
            folder = OUT/key
            folder.mkdir(parents=True,exist_ok=True)
            poses, telemetry = trajectory(n,rep)
            light = {39:'low_sun',40:'overcast'}.get(n,'day')
            with (folder/'telemetry.csv').open('w',newline='') as f:
                writer = csv.writer(f)
                writer.writerow('timestamp latitude longitude altitude roll pitch yaw'.split())
                writer.writerows(telemetry)
            (folder/'poses.jsonl').write_text(''.join(json.dumps(p,allow_nan=False)+'\n' for p in poses))
            run = dict(id=key,scenario=n,repeat=rep,frames=len(poses),fps=FPS,light=light,
                       source='synthetic ideal camera',K=K.tolist(),origin=CAL['origin'],
                       poses_sha256=digest(folder/'poses.jsonl'),telemetry_sha256=digest(folder/'telemetry.csv'))
            write_json(folder/'input.json',run)
            runs.append(run)
    write_json(CLIPS/'plan.json',runs)
    return runs


def assets(scene):
    import render
    from vehicles import make_vehicle
    cars, wheels = render.create_assets('new')
    third = cars['car_03'] = make_vehicle('car_03',0)
    for part in [third,*third.children_recursive]:
        part.pass_index = 3
    # Tile the 180 m street block, keeping the original lane widths.
    for obj in list(scene.objects):
        if obj.type != 'MESH' or obj.pass_index:
            continue
        if obj.name == 'Grass and verges':
            obj.scale = (3,3,1)
            continue
        if obj.name == 'Main carriageway':
            obj.scale.x = .9
        for x in (-180,180):
            tile = obj.copy()
            tile.location.x += x
            scene.collection.objects.link(tile)
    return cars,wheels


def inspect_mask(path, names, pose, cars):
    import bpy
    import render
    im = bpy.data.images.load(str(path),check_existing=False)
    try:
        buf = np.empty(1080*1920*4,np.float32)
        im.pixels.foreach_get(buf)
        ids = buf.reshape(1080,1920,4)[::-1,:,0]
        if not np.isin(ids,range(len(names)+1)).all():
            raise ValueError(f'Invalid object indices {path}')
        instances, boxes = {}, {}
        for j,name in enumerate(names,1):
            y,x = np.where(ids==j)
            if not x.size:
                continue
            px = project(render.evaluated_vertices(cars[name]),pose['camera'],pose['R'],K)
            lo, hi = px.min(0),px.max(0)
            box = [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]
            if np.any(lo > np.array(box[:2])+2) or np.any(hi < np.array(box[2:])-2):
                raise ValueError(f'Projection mismatch {path} {name}')
            boxes[name] = np.clip([*lo,*hi],0,[1920,1080,1920,1080]).tolist()
            instances[name] = dict(visible_pixels=int(x.size),visible_box=box)
        return dict(instances=instances,boxes=boxes)
    finally:
        bpy.data.images.remove(im)


def encode(folder, count):
    exe = next((ROOT/'.tmp/blender_tools/encoder').rglob('ffmpeg*.exe'))
    target = CLIPS/(folder.name+'.mp4')
    tmp = folder/'encoding.mp4'
    command = [str(exe),'-v','error','-nostdin','-y','-xerror']
    subprocess.run(command+['-framerate',str(FPS),'-i',str(folder/'frames/%06d.png'),
                   '-frames:v',str(count),'-c:v','libx264','-preset','fast','-crf','15',
                   '-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],check=True)
    check = subprocess.check_output(command+['-i',str(tmp),'-progress','pipe:1','-f','null','-'])
    if f'frame={count}' not in check.decode().splitlines():
        raise ValueError('Incomplete MP4')
    tmp.replace(target)
    return digest(target)


def main():
    import bpy
    import render
    import sweep
    runs = prepare()
    lights = sweep.read(sweep.PLAN)['lights']
    scene,camera = render.setup(SimpleNamespace(device='OPTIX',samples=10,out=OUT))
    camera.data.lens = K[0,0]*camera.data.sensor_width/1920
    cars,wheels = assets(scene)
    output, = [n for n in scene.node_tree.nodes if n.type=='OUTPUT_FILE']
    for run in runs:
        folder = OUT/run['id']
        for sub in ('frames','checks','masks'):
            (folder/sub).mkdir(exist_ok=True)
        poses = [json.loads(s) for s in (folder/'poses.jsonl').read_text().splitlines()]
        names = list(poses[0]['cars'])
        active = {k:cars[k] for k in names}
        for name,car in cars.items():
            for part in [car,*car.children_recursive]:
                part.hide_render = name not in names
        sweep.lighting(scene,lights[run['light']])
        output.base_path = str(folder/'masks')
        rows = []
        for i,pose in enumerate(poses):
            png = folder/'frames'/f'{i:06}.png'
            mask = folder/'masks'/f'id_{i:06}.exr'
            check = folder/'checks'/f'{i:06}.json'
            if check.exists():
                row = sweep.read(check)
                if (row['poses_sha256'] != run['poses_sha256'] or row['rgb_sha256'] != digest(png)
                        or row['mask_sha256'] != digest(mask)):
                    raise ValueError(f'Changed inputs or outputs {check}')
            else:
                scene.frame_set(i)
                pose['R'],pose['camera'] = np.array(pose['R']),np.array(pose['camera'])
                render.place(pose,camera,active,wheels)
                scene.render.filepath = str(png)
                bpy.ops.render.render(write_still=True)
                row = dict(frame_id=i,capture_sim_s=i/FPS,poses_sha256=run['poses_sha256'],
                           rgb_sha256=digest(png),mask_sha256=digest(mask),
                           **inspect_mask(mask,names,pose,cars))
                write_json(check.with_suffix('.tmp'),row)
                check.with_suffix('.tmp').replace(check)
            rows.append(row)
        visible = {k:sum(k in r['instances'] for r in rows) for k in names}
        if min(visible.values()) == 0:
            raise ValueError(f'Missing actor {visible}')
        (folder/'truth.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        video = CLIPS/(folder.name+'.mp4')
        done = folder/'complete.json'
        if not (done.exists() and video.exists() and sweep.read(done)['sha256']==digest(video)):
            write_json(done,dict(visible_frames=visible,sha256=encode(folder,len(rows))))
        print('Completed',folder.name,visible,flush=True)


if __name__ == '__main__':
    import msvcrt
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'render.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        main()
