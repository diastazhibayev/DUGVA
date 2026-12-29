"""Build five synchronized six-second comparisons from the first repeat of the street study."""
import argparse
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from scripts.blender_sweep_clips import DEFAULT, FF, PLAN, digest


OUTPUT = Path('deliverables/Simulation_V2_Sweep/Comparison.mp4')
W, H, FPS, FRAMES = 1920, 1080, 10, 60
WHITE, MUTED, TEAL, INK = 'f1f6fa', 'b1c3d1', '68e2c4', '101c29'
SECTIONS = {
    'altitude': ('Flight altitude', 'Hovering UAV     •     Nadir view     •     One car at 3 m/s'),
    'uav_speed': ('UAV speed setting', '40 m altitude     •     Nadir view     •     One stationary car'),
    'tilt': ('Camera tilt from nadir', '40 m altitude     •     Two oncoming cars at 0.65 m/s each'),
    'light': ('Lighting', '40 m altitude     •     25° tilt     •     Two oncoming cars at 0.65 m/s each'),
    'car_speed': ('Vehicle speed', '40 m altitude     •     25° tilt     •     Two oncoming cars'),
}


def heading(section, condition):
    if section == 'light':
        return {'day': 'Daylight', 'overcast': 'Overcast', 'low_sun': 'Low sun'}[condition['light']]
    key, unit = {'altitude': ('altitude_m', ' m AGL'), 'uav_speed': ('uav_speed_m_s', ' m/s'),
                 'tilt': ('mount_deg', '°'), 'car_speed': ('car_speed_m_s', ' m/s per car')}[section]
    return f'{condition[key]:g}{unit}'


def source(folder, condition, first_frame):
    """Bind the headline numbers and the static detail window to the actual rendered frames."""
    report = json.loads((folder/'report.json').read_text())
    truth = folder/'truth.jsonl'
    if (report['condition'] != condition or report['profile']['fps'] != FPS or report['frames'] != FRAMES
            or (report['camera']['width'], report['camera']['height']) != (W, H)
            or report['truth_sha256'] != digest(truth) or report['predictions_sha256'] != digest(folder/'targets.jsonl')
            or report['opportunities'] != report['geo']['expected'] or report['usable'] != len(report['errors'])):
        raise ValueError(f'Inconsistent render or scores in {folder}')
    boxes = []
    for i, line in zip(range(FRAMES), truth.read_text().splitlines(), strict=True):
        row = json.loads(line)
        if (row['frame_id'] != i or row['source_frame_id'] != first_frame+i
                or row['rgb_sha256'] != digest(folder/'frames'/f'{i:06}.png')):
            raise ValueError(f'Source frame mismatch in {folder} at {i}')
        boxes.extend(row['boxes'].values())
    bounds = tuple(stat(b[k] for b in boxes) for k, stat in enumerate((min, min, max, max)))
    return report, bounds


def windows(bounds, aspect, tilt):
    """Shared scale across columns, no per-frame pan. Only camera tilt needs separate vertical centres."""
    ar_x, ar_y = aspect
    left, right = min(b[0] for b in bounds), max(b[2] for b in bounds)
    if not tilt:
        top, bottom = min(b[1] for b in bounds), max(b[3] for b in bounds)
        bounds = [(left, top, right, bottom)]*len(bounds)
    margin = 40
    unit = 2*math.ceil(max((right-left+2*margin)/ar_x,
                           (max(b[3]-b[1] for b in bounds)+2*margin)/ar_y)/2)
    width, height = ar_x*unit, ar_y*unit
    x = max(0, min(W-width, 2*round((left+right-width)/4)))
    result = []
    for _, top, _, bottom in bounds:
        y = max(0, min(H-height, 2*round((top+bottom-height)/4)))
        if not (0 <= x <= left < right <= x+width <= W and 0 <= y <= top < bottom <= y+height <= H):
            raise ValueError('Cannot fit every vehicle into a common fixed crop')
        result.append((x, y, width, height))
    return result


def comparison(section, panels, fonts):
    index = list(SECTIONS).index(section)+1
    title, description = SECTIONS[section]
    if len(panels) == 2:
        xs, width, height, detail, aspect = [48, 976], 896, 504, 224, (4, 1)
    elif len(panels) == 3:
        xs, width, height, detail, aspect = [60, 672, 1284], 576, 324, 384, (3, 2)
    else:
        raise ValueError('Expected two or three comparison columns')
    crops = windows([bounds for _, bounds in panels], aspect, section == 'tilt')
    margin, full_y, detail_y = xs[0], 144, 928-detail
    graph = [f'color=c=0x{INK}:s={W}x{H}:r={FPS}:d={FRAMES/FPS}[bg0]']
    labels = []

    def text(value, x, centre_y, size, color=WHITE, bold=True):
        font = fonts[int(bold)].resolve().as_posix().replace(':', r'\:')
        labels.append(f"drawtext=fontfile='{font}':text='{value}':expansion=none:x={x}:y={centre_y}-th/2:"
                      f"fontsize={size}:fontcolor=0x{color}")

    text(f'{index:02}   /   {len(SECTIONS):02}', margin, 50, 26, TEAL)
    text(title, margin+148, 48, 46)
    text('SIMULATION V2     /     RUN 1     /     10 Hz', f'{W-margin}-tw', 50, 22, MUTED)
    labels.append(f'drawbox=x={margin}:y=84:w={W-2*margin}:h=2:color=0x324457:t=fill')
    middle = (full_y+height+detail_y)//2
    text('Road detail', margin, middle, 25)
    text(f'{W/crops[0][2]:.1f}×', margin+159, middle, 25, TEAL)
    text(description, f'{W-margin}-tw', middle, 23, MUTED, False)
    text('Each column covers 6 seconds. Horizontal RMSE uses accepted positions only.',
         '(w-tw)/2', 1043, 22, MUTED, False)
    for j, (x, (report, _), crop) in enumerate(zip(xs, panels, crops, strict=True)):
        cx, cy, cw, ch = crop
        scale = 'flags=lanczos:out_color_matrix=bt709,format=yuv420p'
        graph.extend([f'[{j}:v]split[full{j}][detail{j}]',
                      f'[full{j}]scale={width}:{height}:{scale}[f{j}]',
                      f'[detail{j}]crop={cw}:{ch}:{cx}:{cy},scale={width}:{detail}:{scale}[d{j}]',
                      f'[bg{j}][f{j}]overlay={x}:{full_y}[row{j}]',
                      f'[row{j}][d{j}]overlay={x}:{detail_y}[bg{j+1}]'])
        # Thin border only on the overview. Both image rows use unannotated source PNGs.
        border = (f'x={x+round(cx*width/W)}:y={full_y+round(cy*height/H)}:'
                  f'w={round(cw*width/W)}:h={round(ch*height/H)}')
        labels.extend([f'drawbox={border}:t=4:color=0x{INK}@0.75', f'drawbox={border}:t=2:color=0x{TEAL}'])
        text(heading(section, report['condition']), x, 114, 32)
        precision, rmse = report['detection']['precision'], report['geo']['rmse_m']
        metrics = [('Car precision', f'{precision:.1%}' if precision is not None else 'N/A'),
                   ('Accepted pairs', f"{report['usable']} / {report['opportunities']}"),
                   ('Horizontal RMSE', f'{rmse:.3f} m' if rmse is not None else 'N/A')]
        for k, (label, value) in enumerate(metrics):
            centre = x+round((k+.5)*width/3)
            text(label, f'{centre}-tw/2', 956, 21, MUTED, False)
            text(value, f'{centre}-tw/2', 992, 31, TEAL if k == 2 else WHITE)
    graph.append(f'[bg{len(panels)}]'+','.join(labels)+'[out]')
    return ';'.join(graph)


def encode(args, plan, sections):
    by_id = {row['id']: row for row in plan['runs']}
    if (plan['width'], plan['height'], plan['fps'], plan['frames']) != (W, H, FPS, FRAMES):
        raise ValueError('The comparison requires the 1080p, 10 Hz, six-second study')
    fonts = args.font, args.bold
    if not all(f.is_file() for f in fonts):
        raise FileNotFoundError('Pass installed TrueType fonts with --font and --bold')
    cmd = [args.ffmpeg, '-hide_banner', '-nostdin', '-v', 'error', '-xerror']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        work = Path(tmp)
        clips = []
        for section in sections:
            inputs, panels = [], []
            for group in plan['contrasts'][section]:
                key = group+'_1'
                folder = args.root/key
                panels.append(source(folder, by_id[key], plan['first_frame']))
                inputs.extend(['-threads', '2', '-framerate', str(FPS), '-start_number', '0',
                               '-i', str(folder/'frames/%06d.png')])
            graph = comparison(section, panels, fonts)
            clip = work/f'{section}.mp4'
            subprocess.run(cmd+inputs+['-filter_complex_threads', '3', '-filter_complex', graph, '-map', '[out]',
                           '-frames:v', str(FRAMES), '-an', '-c:v', 'libx264', '-threads', '4', '-preset', 'medium',
                           '-pix_fmt', 'yuv420p', '-crf', '15', '-colorspace', 'bt709', '-color_primaries', 'bt709',
                           '-color_trc', 'bt709', str(clip)], check=True)
            clips.append(f"file '{clip.name}'\n")
            print(section, flush=True)
        listing, output = work/'chapters.txt', work/'movie.mp4'
        listing.write_text(''.join(clips), encoding='utf8')
        subprocess.run(cmd+['-f', 'concat', '-i', str(listing), '-c', 'copy', '-movflags', '+faststart',
                            '-metadata', 'title=Simulation V2 | Street comparisons', str(output)], check=True)
        decoded = subprocess.check_output(cmd+['-i', str(output), '-fps_mode', 'passthrough',
                                               '-f', 'framemd5', '-'], text=True)
        pts = [int(line.split(',')[2]) for line in decoded.splitlines() if not line.startswith('#')]
        if (pts != list(range(len(sections)*FRAMES)) or f'#tb 0: 1/{FPS}' not in decoded
                or f'#dimensions 0: {W}x{H}' not in decoded):
            raise ValueError('Encoded size, frame count or timestamps differ from source')
        output.replace(args.output)
    print(args.output, len(pts), 'frames')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--section', choices=list(SECTIONS), help='Preview a single section in a separate file')
    parser.add_argument('--ffmpeg', default=str(FF) if FF.is_file() else 'ffmpeg')
    parser.add_argument('--font', type=Path, default=Path('C:/Windows/Fonts/segoeui.ttf'))
    parser.add_argument('--bold', type=Path, default=Path('C:/Windows/Fonts/segoeuib.ttf'))
    args = parser.parse_args()
    if args.section and not args.output:
        parser.error('Provide --output for a single section')
    args.output = args.output or OUTPUT
    encode(args, json.loads(PLAN.read_text()), [args.section] if args.section else list(SECTIONS))


if __name__ == '__main__':
    main()
