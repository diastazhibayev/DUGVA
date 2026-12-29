"""Owned process groups, immutable attempts, and sequential suite execution."""
from __future__ import annotations
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import tarfile
import time
import tempfile
import uuid
import yaml
from .common import command,write_json
from .doctor import inspect
from .scene import build,preflight
from .recording import Recorder,encode
from .flight import Flight
from .validation import save_alignment,validate


def verify_clock_source(root):
    bridge=root/'src/modules/simulation/gz_bridge/GZBridge.cpp'
    source=bridge.read_text()
    verified=all(s in source for s in ('ts.tv_sec = msg.sim().sec()', 'px4_clock_settime(CLOCK_MONOTONIC, &ts)'))
    odometry=root/'src/modules/mavlink/streams/ODOMETRY.hpp'
    ekf=root/'src/modules/ekf2/EKF2.cpp'
    sample_verified='msg.time_usec = odom.timestamp_sample;' in odometry.read_text()
    sample_verified=sample_verified and 'const hrt_abstime now = imu_sample_new.time_us;' in ekf.read_text()
    return {'source_verified':verified,'mapping_scale':1,'mapping_offset_s':0,
        'odometry_sample_time_verified':sample_verified,
        'odometry_source_sha256':hashlib.sha256(odometry.read_bytes()).hexdigest(),
        'ekf_source_sha256':hashlib.sha256(ekf.read_bytes()).hexdigest(),
        'source_sha256':hashlib.sha256(bridge.read_bytes()).hexdigest(),
        'source_file':str(bridge),'timestamp_quantization_s':.000001,
        'legacy_timestamp_quantization_s':.001,
        'exposure_clock_uncertainty_s':None,
        'uncertainty_note':'Shared simulation clock verified from installed source; per-run camera and estimator measurements are in timing_report.json'}


def stop_process(p):
    if p is None: return
    # Kill only the session created for this owned process, even if leader exited.
    try: os.killpg(p.pid,signal.SIGTERM)
    except ProcessLookupError: return
    try: p.wait(timeout=8)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid,signal.SIGKILL); p.wait(timeout=5)


def save_px4_work(source, dest, *, archive_etc=False):
    """Keep ULogs directly readable, optionally store the many small startup files together."""
    ignore = None
    if archive_etc:
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(dest/'etc.tar', 'w') as out:
            out.add(source/'etc', arcname='etc')
        ignore = lambda path, names: {'etc'} if Path(path) == source else set()
    shutil.copytree(source,dest,symlinks=True,dirs_exist_ok=True,ignore=ignore)


def sitl_environment(env, suite):
    """Set only the explicitly controlled GNSS delay in the owned PX4 child."""
    if 'sitl_gps_delay_ms' not in suite:
        return env
    delay = suite['sitl_gps_delay_ms']
    if type(delay) is not int or not 0 <= delay <= 300:
        raise ValueError('Invalid SITL GNSS delay in milliseconds')
    child = {k:v for k,v in env.items() if not k.startswith('PX4_PARAM_')}
    child['PX4_PARAM_EKF2_GPS_DELAY'] = str(delay)
    return child


def run_one(folder,scenario,suite,profile,plugin,environment):
    folder.mkdir(parents=True,exist_ok=False); (folder/'logs').mkdir()
    manifest={'status':'incomplete','scenario':scenario,'seed':suite['seed'],'profile':profile,
        'duration_requested_s':suite['duration_s'],'max_gap_s':suite['max_gap_s'],
        'project':environment['project_commit'],'px4':environment['px4_version'],
        'gazebo':environment['gazebo'],'frame_count':0,'timing_required':True,
        'max_pair_wait_wall_s':suite.get('max_pair_wait_wall_s',.5),
        'paths':{'frames':'frames','video':'video.mp4','truth':'ground_truth.jsonl','telemetry':'telemetry_raw.jsonl'}}
    write_json(folder/'manifest.json',manifest); write_json(folder/'environment.json',environment)
    (folder/'scenario.yaml').write_text(yaml.safe_dump({'scenario':scenario,'suite':suite,'profile':profile}))
    recorder=flight=None; processes=[]; handles=[]; px4_work=None; px4_copied=False
    try:
        manifest['preflight']=preflight(scenario,profile,suite['hfov_deg'],suite['duration_s'])
        world=build(folder,scenario,profile,suite,plugin)
        root=Path(suite['px4_root']); manifest['clock_verification']=verify_clock_source(root)
        if not manifest['clock_verification']['source_verified']: raise RuntimeError('Installed PX4 clock mapping differs from verified source')
        if not manifest['clock_verification']['odometry_sample_time_verified']: raise RuntimeError('Installed PX4 odometry sample-time semantics differ from verified source')
        env=os.environ.copy(); env['GZ_PARTITION']='dataset_'+uuid.uuid4().hex
        allowed_render={'GALLIUM_DRIVER','MESA_D3D12_DEFAULT_ADAPTER_NAME','LIBGL_ALWAYS_SOFTWARE'}
        for key,value in suite.get('render_environment',{}).items():
            if key not in allowed_render: raise ValueError(f'Unsupported render environment setting: {key}')
            env[key]=str(value)
        if suite.get('render_environment',{}).get('GALLIUM_DRIVER')=='d3d12':
            env['LD_LIBRARY_PATH']='/usr/lib/wsl/lib:'+env.get('LD_LIBRARY_PATH','')
        env['GZ_SIM_RESOURCE_PATH']=str(root/'Tools/simulation/gz/models')
        # This process and children share the unique partition; no foreign world control.
        os.environ['GZ_PARTITION']=env['GZ_PARTITION']
        env.update(PX4_SYS_AUTOSTART='4001',PX4_GZ_STANDALONE='1',PX4_GZ_WORLD='dataset',PX4_GZ_MODEL_NAME='dataset_uav',PX4_SIM_MODEL='gz_x500',HEADLESS='1')
        # PX4 rcS splits paths containing spaces. Keep only its transient rootfs
        # in an owned, space-free directory; copy diagnostics back on exit.
        px4_work=Path(tempfile.mkdtemp(prefix='uav-dataset-px4-'))
        # Own the etc tree: PX4 otherwise symlinks it to its installed build.
        # Never write timing configuration through that shared symlink.
        shutil.copytree(root/'build/px4_sitl_default/etc',px4_work/'etc',symlinks=False)
        logging_dir=px4_work/'etc/logging'; logging_dir.mkdir(exist_ok=True)
        logger_config=Path(__file__).resolve().parents[2]/'simulation/dataset/logger_topics.txt'
        shutil.copyfile(logger_config,logging_dir/'logger_topics.txt')
        manifest['logger_topics_sha256']=hashlib.sha256(logger_config.read_bytes()).hexdigest()
        for name,args,cwd in [
            ('gazebo',['gz','sim','-r','-s','--seed',str(suite['seed']),str(world)],folder),
            ('px4',[str(root/'build/px4_sitl_default/bin/px4'),'-d',str(root/'build/px4_sitl_default/etc'),'-s',str(root/'build/px4_sitl_default/etc/init.d-posix/rcS'),'-w',str(px4_work)],px4_work),
        ]:
            handle=(folder/'logs'/f'{name}.log').open('w'); handles.append(handle)
            child_env = sitl_environment(env,suite) if name=='px4' else env
            if name=='px4' and 'sitl_gps_delay_ms' in suite:
                manifest['sitl_gps_delay_ms'] = suite['sitl_gps_delay_ms']
            processes.append(subprocess.Popen(args,cwd=cwd,env=child_env,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True))
            manifest.setdefault('launch_commands',{})[name]=args
            if name=='gazebo': time.sleep(2)
        recorder=Recorder(folder,profile,suite['max_gap_s'],suite.get('max_pair_wait_wall_s',.5)); flight=Flight(recorder)
        flight.processes=processes
        recorder.subscribe(timeout=min(120,suite['wall_timeout_s']))
        deadline=time.monotonic()+suite['wall_timeout_s']
        print(f"{scenario['id']}: waiting for takeoff and observation position",flush=True)
        transition = flight.prepare(scenario,suite['duration_s'],deadline)
        if transition is not None:
            manifest['lateral_release'] = transition
        print(f"{scenario['id']}: recording {suite['duration_s']} simulation seconds",flush=True)
        flight.record_route(scenario,suite['duration_s'],deadline)
        flight.close(); flight=None; recorder.close()
        for p in reversed(processes): stop_process(p)
        processes=[]
        save_px4_work(px4_work,folder/'px4',archive_etc=suite.get('archive_px4_etc',False))
        px4_copied=True
        manifest['frame_count']=len(recorder.frames)
        write_json(folder/'manifest.json',manifest)
        save_alignment(folder,recorder.frames,recorder.telemetry,suite['max_gap_s'])
        encode(folder,recorder.frames,profile)
        report=validate(folder)
        manifest['status']='complete' if report['valid'] else 'incomplete'
        manifest['duration_sim_s']=report.get('duration_sim_s')
        manifest['validation_errors']=report['errors']
    except BaseException as exc:
        manifest.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        if flight:
            flight.close(); flight=None
        if recorder:
            if not recorder.stop.is_set(): recorder.close()
            manifest['frame_count']=len(recorder.frames)
        if isinstance(exc,KeyboardInterrupt): raise
    finally:
        if flight: flight.close()
        for p in reversed(processes): stop_process(p)
        for h in handles: h.close()
        environment=copy.deepcopy(environment)
        if recorder: environment['discovered_run_topics_and_services']=recorder.topics
        renderer=suite.get('renderer','ogre')
        render_log=Path.home()/f'.gz/rendering/{renderer}.log'
        if render_log.exists():
            shutil.copyfile(render_log,folder/'logs'/f'{renderer}.log')
            evidence=[line for line in render_log.read_text(errors='replace').splitlines() if 'GL_RENDERER' in line or 'GL_VENDOR' in line]
            environment['run_renderer_evidence']=evidence
            environment['render_acceleration']='software llvmpipe' if any('llvmpipe' in s for s in evidence) else ('hardware D3D12 NVIDIA' if any('D3D12 (NVIDIA' in s for s in evidence) else 'inspect run renderer evidence')
        write_json(folder/'environment.json',environment)
        if px4_work is not None:
            if not px4_copied: shutil.copytree(px4_work,folder/'px4',symlinks=True,dirs_exist_ok=True)
            shutil.rmtree(px4_work)
        write_json(folder/'manifest.json',manifest)
    print(f"{scenario['id']}: {manifest['status']} — {manifest.get('error',manifest.get('validation_errors',[]))}",flush=True)
    return manifest


def valid_attempt(folder, required_frames=None):
    """A fixed-length study may impose a stricter frame count than generic capture."""
    report = validate(folder, write=False)
    return report['valid'] and (required_frames is None or report['frame_count'] == required_frames)


def run(args, *, plugin_build_dir=None, required_frames=None):
    suite=yaml.safe_load(args.suite.read_text()); suite=copy.deepcopy(suite)
    if args.seed is not None: suite['seed']=args.seed
    if args.smoke: suite['duration_s']=5
    if args.wall_timeout: suite['wall_timeout_s']=args.wall_timeout
    suite['px4_root']=str(Path(args.px4_root or suite['px4_root']).expanduser().resolve())
    profile=suite['profiles'][args.profile]
    if any(not isinstance(profile[k],int) or profile[k]<=0 for k in ('width','height','fps')):
        raise ValueError('Profile dimensions and FPS must be positive integers')
    if not 1<=suite['duration_s']<=600 or not 1<suite['hfov_deg']<179:
        raise ValueError('Invalid duration/FOV')
    if suite['wall_timeout_s']<=0 or suite['max_gap_s']<=0:
        raise ValueError('Timeout and synchronization interval must be positive')
    if len({s['id'] for s in suite['scenarios']})!=len(suite['scenarios']): raise ValueError('Duplicate scenario IDs')
    if any(s['id'] not in ('01','02','03','04','05','06') for s in suite['scenarios']): raise ValueError('Scenario IDs must be 01–06')
    selected=[s for s in suite['scenarios'] if not args.scenario or s['id']==args.scenario]
    if args.smoke: selected=selected[:1]
    if not selected: raise ValueError('Unknown scenario')
    for scenario in selected: preflight(scenario,profile,suite['hfov_deg'],suite['duration_s'])
    out=args.output.resolve()
    if out.exists() and not args.resume: raise FileExistsError(f'{out} already exists; use --resume (preserves prior attempts)')
    out.mkdir(parents=True,exist_ok=True)
    suite_manifest={'status':'incomplete','selected_scenarios':[s['id'] for s in selected],
                    'seed':suite['seed'],'profile':profile,'duration_s':suite['duration_s'],'attempts':{}}
    if args.resume and (out/'suite_manifest.json').exists():
        previous=json.loads((out/'suite_manifest.json').read_text())
        if any(previous[k]!=suite_manifest[k] for k in ('seed','profile','duration_s')):
            raise ValueError('Resume settings differ from the saved suite; use a new output directory')
        suite_manifest['selected_scenarios']=sorted(set(previous['selected_scenarios']+suite_manifest['selected_scenarios']))
        suite_manifest['attempts']=previous['attempts']
    write_json(out/'suite_manifest.json',suite_manifest)
    environment=inspect(suite['px4_root']); write_json(out/'environment.json',environment)
    if environment['blockers']: raise RuntimeError('; '.join(environment['blockers']))
    # Refuse port contention rather than stealing another simulator's telemetry.
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as probe: probe.bind(('127.0.0.1',14540))
    estimate=int(len(selected)*suite['duration_s']*profile['fps']*profile['width']*profile['height']*4*1.25)
    write_json(out/'disk_budget.json',{'conservative_bytes':estimate,'free_bytes':shutil.disk_usage(out).free})
    if shutil.disk_usage(out).free<estimate: raise RuntimeError('Insufficient disk space for conservative raw-frame budget')
    source=Path(__file__).resolve().parents[2]/'simulation/dataset'
    build_dir=out/'plugin_build' if plugin_build_dir is None else Path(plugin_build_dir).resolve()
    binary=build_dir/'libDatasetSystem.so'
    current=binary.is_file() and binary.stat().st_mtime>=max(p.stat().st_mtime for p in source.iterdir() if p.is_file())
    if suite.get('magnetic_model')=='px4_wmm_physical':
        magnetic_binary=build_dir/'libPhysicalMagnetometerSystem.so'
        current=current and magnetic_binary.is_file() and magnetic_binary.stat().st_mtime>=(source/'PhysicalMagnetometerSystem.cc').stat().st_mtime
    commands=[] if current else (['cmake','-S',source,'-B',build_dir],['cmake','--build',build_dir,'-j','2'])
    for cmd in commands:
        result=command(cmd,timeout=180)
        write_json(out/('configure.json' if '-S' in cmd else 'build.json'),result)
        if result['returncode']: raise RuntimeError(f"Plugin build failed: {result}")
    all_results=[]
    for scenario in selected:
        base=out/scenario['id']; base.mkdir(exist_ok=True)
        prior=sorted(base.glob('attempt_*'))
        complete=[]
        for p in prior:
            if not (p/'manifest.json').exists(): continue
            m=json.loads((p/'manifest.json').read_text())
            if m.get('status')=='complete':
                if any((m['seed']!=suite['seed'],m['profile']!=profile,m['scenario']!=scenario,m['duration_requested_s']!=suite['duration_s'],
                        m.get('sitl_gps_delay_ms')!=suite.get('sitl_gps_delay_ms'))):
                    raise ValueError(f'Completed {p} uses different settings; choose a new output directory')
                if valid_attempt(p, required_frames): complete.append(p)
        if complete:
            suite_manifest['attempts'][scenario['id']]=str(complete[-1].relative_to(out))
            print(f"{scenario['id']}: preserving validated {complete[-1]}",flush=True); continue
        folder=base/f'attempt_{len(prior)+1:03d}'
        result=run_one(folder,scenario,suite,profile,build_dir/'libDatasetSystem.so',environment)
        all_results.append(result)
        suite_manifest['attempts'][scenario['id']]=str(folder.relative_to(out))
        write_json(out/'suite_manifest.json',suite_manifest)
        if result['status']!='complete': break  # Stop expensive suite on first failure.
    suite_manifest['status']='complete' if (set(suite_manifest['attempts'])==set(suite_manifest['selected_scenarios']) and all(valid_attempt(out/p, required_frames) for p in suite_manifest['attempts'].values())) else 'incomplete'
    write_json(out/'suite_manifest.json',suite_manifest)
    return 0 if (all(r['status']=='complete' for r in all_results)
                 and (required_frames is None or suite_manifest['status']=='complete')) else 1
