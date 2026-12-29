"""Download the UAV subset of Purdue's AGI-Coop demo, version 1.0.

Tianheng Zhu, Yiheng Feng, Yumeng Bai, https://doi.org/10.4231/FDXD-GR37.
The images and annotation data are CC BY-NC-SA 4.0. Keep both README files.
Only agent 0's copy of the shared annotations is needed. No point clouds
are saved. Repeating the command resumes from previously verified files.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import struct
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo


URL = "https://purr.purdue.edu/publications/5248/serve/1?render=archive"
SIZE = 4_125_184_564
TAIL_START = SIZE - 2_000_000
TAIL_SHA256 = "2320311fab4fa6688ab6cb0deed2fe7dc54ea517908c832913532acfe09228d0"
CREDIT_SHA256 = "d50363884f97e0e4a4b1e5e01dbb2e6666529582328c5b4a1d91cce7432e70c4"
# Computed locally after validating each selected file against Purdue's ZIP directory.
MANIFEST_SHA256 = "60203fdd53c722385135c6dd1741a05af2cb623c7f88be9b8f6c9ad74b50c591"
DEMO = "AGI_Coop_Demo"
SESSION = f"{DEMO}/04062026_2"
CLIPS = ((32, 123), (3404, 3568), (5419, 5581), (6616, 6747))
DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "datasets" / "agi_coop"


def selected_names() -> list[str]:
    names = [f"{DEMO}/README.md", f"{SESSION}/annotation_area.json"]
    names.extend(f"{SESSION}/camera_{agent}.json" for agent in (3, 4))
    for agent in (0, 3, 4):
        suffix = "yaml" if agent == 0 else "jpg"
        # Camera 4 was off for the first clip.
        for lo, hi in CLIPS[1:] if agent == 4 else CLIPS:
            names.extend(f"{SESSION}/{agent}/{i:06d}.{suffix}" for i in range(lo, hi + 1))
    return names


def fetch(start: int, stop: int) -> bytes:
    """Read an exclusive byte range. Resume partial responses at the next byte."""
    buf = bytearray()
    for attempt in range(6):
        first = start + len(buf)
        headers = {"Range": f"bytes={first}-{stop - 1}", "Accept-Encoding": "identity"}
        try:
            with urlopen(Request(URL, headers=headers), timeout=90) as response:
                expected = f"bytes {first}-{stop - 1}/{SIZE}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError("Unexpected archive version or unsupported range request")
                while len(buf) < stop - start:
                    part = response.read(min(65_536, stop - start - len(buf)))
                    if not part:
                        raise EOFError("Interrupted archive response")
                    buf.extend(part)
            return bytes(buf)
        except (OSError, HTTPException, EOFError) as exc:
            network = getattr(exc, "reason", exc)
            if (
                attempt == 5
                or getattr(network, "errno", None) in (10013, 11001)
                or getattr(network, "winerror", None) in (10013, 11001)
                or getattr(exc, "code", None) in (401, 403, 404, 416)
            ):
                raise
            time.sleep(attempt + 1)
    raise RuntimeError("Unreachable")


def catalogue(tail: bytes) -> tuple[bytes, dict[str, ZipInfo]]:
    """Both ZIP central directories fit in the final two megabytes."""
    if hashlib.sha256(tail).hexdigest() != TAIL_SHA256:
        raise ValueError("Purdue archive differs from the verified release")
    with ZipFile(io.BytesIO(tail)) as outer:
        nested = outer.getinfo("10_4231_FDXD-GR37/AGI_Coop_Demo.zip")
        if nested.compress_type != ZIP_STORED:
            raise ValueError("Nested ZIP no longer supports random access")
        credit = outer.getinfo("10_4231_FDXD-GR37/hubREADME.txt")
        attribution = outer.read(credit)
        # The stored ZIP ends immediately before hubREADME.txt.
        with ZipFile(io.BytesIO(tail[:credit.header_offset])) as inner:
            selected = {name: inner.getinfo(name) for name in selected_names()}
    for info in selected.values():
        # zipfile reports offsets relative to the partial buffer it was given.
        info.header_offset += TAIL_START
    return attribution, selected


def extract(buf: bytes, start: int, info: ZipInfo) -> bytes:
    offset = info.header_offset - start
    signature, name_len, extra_len = struct.unpack_from("<4s22xHH", buf, offset)
    name = buf[offset + 30:offset + 30 + name_len]
    if (
        signature != b"PK\x03\x04"
        or name != info.filename.encode()
        or info.compress_type != ZIP_DEFLATED
    ):
        raise ValueError(f"Wrong ZIP member for {info.filename}")
    body = offset + 30 + name_len + extra_len
    data = zlib.decompress(buf[body:body + info.compress_size], -15)
    if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
        raise ValueError(f"Size or CRC mismatch for {info.filename}")
    return data


def save(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_bytes(data)
    temp.replace(path)


def batches(root: Path, selected: dict[str, ZipInfo]) -> list[list[ZipInfo]]:
    jobs: list[list[ZipInfo]] = []
    for info in sorted(selected.values(), key=lambda x: x.header_offset):
        path = root / info.filename
        if (
            path.is_file()
            and path.stat().st_size == info.file_size
            and zlib.crc32(path.read_bytes()) == info.CRC
        ):
            continue
        # Group adjacent records, including the YAML files interleaved with LiDAR.
        if (
            not jobs
            or jobs[-1][0].header_offset < TAIL_START <= info.header_offset
            or info.header_offset + info.compress_size - jobs[-1][0].header_offset > 10_000_000
        ):
            jobs.append([])
        jobs[-1].append(info)

    # Bring down the calibration and annotations before the paired images.
    def priority(job: list[ZipInfo]) -> tuple[int, str]:
        first = Path(job[0].filename)
        return ({".jpg": 2, ".yaml": 1}.get(first.suffix, 0), first.stem)

    return sorted(jobs, key=priority)


def download(root: Path, workers: int) -> None:
    tail = fetch(TAIL_START, SIZE)
    attribution, selected = catalogue(tail)
    save(root / "hubREADME.txt", attribution)
    jobs = batches(root, selected)

    def get_batch(job: list[ZipInfo]) -> None:
        start = job[0].header_offset
        last = job[-1]
        stop = last.header_offset + last.compress_size + 256
        buf = tail[start - TAIL_START:] if start >= TAIL_START else fetch(start, stop)
        for info in job:
            save(root / info.filename, extract(buf, start, info))

    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(get_batch, job): job for job in jobs}
        for done, future in enumerate(as_completed(futures), 1):
            if future.exception():
                failed.append(f"{futures[future][0].filename} ({future.exception()})")
            if done % 10 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} batches processed, {len(failed)} failed", flush=True)
    if failed:
        raise RuntimeError("Rerun to resume missing batches.\n" + "\n".join(failed))


def verify(root: Path) -> bytes:
    from PIL import Image

    if hashlib.sha256((root / "hubREADME.txt").read_bytes()).hexdigest() != CREDIT_SHA256:
        raise ValueError("The dataset attribution differs from the Purdue archive")
    names = sorted(selected_names())
    for cam in (3, 4):
        camera = json.loads((root / SESSION / f"camera_{cam}.json").read_text(encoding="utf8"))
        ids = {Path(p).stem for p in names if p.startswith(f"{SESSION}/{cam}/")}
        if set(camera["frames"]) != ids or camera["image_size"] != [3840, 2160]:
            raise ValueError(f"Inconsistent camera metadata for {cam}")

    def check(name: str) -> str:
        content = (root / name).read_bytes()
        if name.endswith(".jpg"):
            with Image.open(io.BytesIO(content)) as im:
                if im.format != "JPEG" or im.size != (3840, 2160):
                    raise ValueError(f"Invalid camera image {name}")
                im.load()
        return f"{hashlib.sha256(content).hexdigest()}  {name}\n"

    with ThreadPoolExecutor(max_workers=3) as pool:
        return "".join(pool.map(check, names)).encode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=DEFAULT_ROOT, type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=6)
    parser.add_argument(
        "--verify-only", action="store_true", help="Check all files offline against SHA256SUMS"
    )
    args = parser.parse_args()
    if not args.verify_only:
        download(args.root, args.workers)
    manifest = verify(args.root)
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("The dataset differs from the verified AGI-Coop subset")
    output = args.root / "SHA256SUMS"
    if args.verify_only:
        if output.read_bytes() != manifest:
            raise ValueError("Files differ from the recorded checksums")
    else:
        save(output, manifest)
    print(f"Verified 552 YAML frames, 1,012 JPEG images and metadata in {args.root}")


if __name__ == "__main__":
    main()
