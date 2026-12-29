"""Bounded diagnostics; no installation or global environment changes."""
from pathlib import Path
import importlib
import platform
import shutil
import sys
from .common import command


def inspect(px4_root):
    root = Path(px4_root).expanduser().resolve()
    report = {'python': sys.version, 'platform': platform.platform(),
              'px4_root': str(root), 'dependencies': {}, 'blockers': []}
    for name in ('numpy', 'cv2', 'yaml', 'pymavlink', 'gz.transport13', 'gz.msgs10.image_pb2'):
        try:
            module = importlib.import_module(name)
            report['dependencies'][name] = getattr(module, '__version__', 'imported')
        except ImportError as exc:
            report['dependencies'][name] = str(exc)
            report['blockers'].append(f'{name}: {exc}')
    for name, args in {
        'gazebo': ['gz', 'sim', '--versions'],
        'px4_version': ['git', '-C', root, 'describe', '--tags', '--always'],
        'project_commit': ['git', 'rev-parse', 'HEAD'],
        'project_changes': ['git', 'status', '--short'],
        'topics': ['gz', 'topic', '-l'],
        'services': ['gz', 'service', '-l'],
        'opengl': ['glxinfo', '-B'],
    }.items():
        report[name] = command(args, timeout=8)
    if report['gazebo']['returncode']:
        report['blockers'].append('Gazebo executable unavailable')
    if not (root/'build/px4_sitl_default/bin/px4').is_file():
        report['blockers'].append('PX4 SITL binary missing')
    report['ffmpeg'] = shutil.which('ffmpeg')
    report['mp4_encoder'] = 'OpenCV mp4v fallback' if not report['ffmpeg'] else 'ffmpeg'
    log = Path.home()/'.gz/rendering/ogre2.log'
    report['previous_renderer_log'] = ([line for line in log.read_text(errors='replace').splitlines()
        if 'GL_RENDERER' in line or 'GL_VENDOR' in line] if log.exists() else [])
    report['render_acceleration'] = 'unverified for this run; prior log is historical evidence only'
    report['clock_mapping'] = {
        'camera': 'gz.msgs.Image.header.stamp, simulation seconds',
        'truth': 'PostUpdate simulation time, same world epoch',
        'px4': 'ATTITUDE_QUATERNION / LOCAL_POSITION_NED.time_boot_ms',
        'mapping': 'identity only for verified PX4 GZBridge clock synchronization; validated during recording',
        'arrival_time': 'host monotonic seconds, never substituted for measurement time',
    }
    return report
