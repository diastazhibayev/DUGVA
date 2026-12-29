"""Exercise the read-only live dashboard without a physical camera or weights."""
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]

from uav_events.live_preview import LivePreview


def main():
    # A synthetic BGR fixture with separate geographic, relative and unavailable positions.
    pixels = np.full((720, 1280, 3), (100, 116, 116), dtype=np.uint8)
    pixels[110:612] = (70, 70, 68)
    pixels[118:123] = pixels[598:603] = (230, 230, 220)
    for x in range(20, 1280, 135):
        pixels[360:364, x:x+60] = (220, 220, 215)
    targets = []
    for i, (x, y) in enumerate(((490, 250), (820, 470), (245, 430))):
        pixels[y:y+78, x:x+160] = (225, 215, 210)
        pixels[y+8:y+70, x+29:x+130] = (60, 57, 53)
        pixels[y+3:y+75, x+52:x+112] = (220, 205, 210)
        targets.append({"tracking_id": i+4, "class": "car", "confidence": .93-i*.12,
                        "bbox": dict(x1=x, y1=y, x2=x+160, y2=y+78)})
    targets[0].update(latitude=40.1, longitude=10.199)
    targets[1].update(east_m=-3.21, north_m=4.67)
    with LivePreview() as preview:
        preview.update(pixels, dict(frame_id=250, timestamp=25.5, source_frame=255, skipped=5,
                                    capture_to_result_ms=43.2, fps=10.2, targets=targets))
        script = Path(__file__).with_name("browser_live.cjs")
        subprocess.run(["node", str(script), preview.url, *sys.argv[1:]], check=True, timeout=40)


if __name__ == "__main__":
    main()
