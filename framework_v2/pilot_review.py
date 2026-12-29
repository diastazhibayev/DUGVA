"""Prepare or score a counterbalanced Review track pilot. No network or labels."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median, quantiles


DEFAULT_RUN = Path(__file__).resolve().parents[1] / "runs/agi_coop"
CLIPS = {"cam3_2": (40, 50), "cam3_3": (54, 56)}
MODES = ("baseline", "review")
CAUSES = ("gap", "filter")
IDS = ("participant", "block", "trial", "mode", "clip", "track_id")
ANSWERS = ("status", "elapsed_s", "first", "last", "cause")
LIMIT = 120


def first_interval(frames, track):
    """First interior absence after filtering the raw track by vehicle class."""
    labels = []
    for i, frame in enumerate(frames):
        if frame["id"] != i:
            raise ValueError("Frames must be ordered and contiguous")
        found = [t["cls"] for t in frame["tracks"] if t["id"] == track]
        if len(found) > 1:
            raise ValueError("Duplicate track ID")
        labels.append(found[0] if found else None)
    if not labels or labels[0] != "car":
        raise ValueError("The selected car must be visible at frame zero")
    shown = [i for i, c in enumerate(labels) if c == "car"]
    for a, b in zip(shown, shown[1:]):
        if b > a+1:
            missing = labels[a+1:b]
            if None in missing and any(c is not None for c in missing):
                raise ValueError("Two different causes in the same interval")
            return [a+1, b-1, "gap" if None in missing else "filter"]
    raise ValueError("No bounded interval for this track")


def observer_key(root):
    key = {}
    for clip, ids in CLIPS.items():
        data = (Path(root)/"projected_960"/(clip+".json")).read_bytes()
        frames = json.loads(data)["frames"]
        answers = {str(t): first_interval(frames, t) for t in ids}
        if [v[-1] for v in answers.values()] != list(CAUSES):
            raise ValueError("Expected one gap and one filter interval per clip")
        key[clip] = dict(sha256=hashlib.sha256(data).hexdigest(), answers=answers)
    return key


def schedule():
    # Cross order of modes, order of clips and order of tasks within a block.
    for i in range(8):
        for b in range(2):
            mode = MODES[(i//4) ^ b]
            clip = tuple(CLIPS)[((i//2) % 2) ^ b]
            for trial in range(2):
                track = CLIPS[clip][(i % 2) ^ b ^ trial]
                yield (f"P{i+1:02}", str(b+1), str(trial+1), mode, clip, str(track))


def prepare(folder, root, port):
    """Write separate facilitator key, cards and a blank response sheet."""
    key = observer_key(root)
    if not 1 <= port <= 65535:
        raise ValueError("Specify a fixed local port")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    (folder/"observer.json").write_text(json.dumps(key, indent=2)+"\n", encoding="utf8")
    with (folder/"responses.csv").open("x", encoding="utf8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(IDS + ANSWERS)
        for row in schedule():
            person, block, trial, mode, clip, track = row
            writer.writerow(row + ("",)*len(ANSWERS))
            link = f"http://127.0.0.1:{port}/clips/{clip}/?pilot={mode}&track={track}&frame=0"
            with (folder/f"{person}.md").open("a", encoding="utf8") as card:
                if block == trial == "1":
                    card.write(f"# {person}\n\nНайдите первый промежуток, в котором выбранная машина "
                               "исчезла при фильтре Car и после которого снова появилась. "
                               "Укажите первый и последний пропущенные кадры включительно. "
                               "Объясните, отсутствовал ли сам ID или наблюдения скрыл фильтр. "
                               "Используйте номера Frame с нуля. Лимит на попытку — 120 секунд.\n\n")
                card.write(f"## Блок {block} · Задание {trial}\n\n[Трек {track}]({link})\n\n"
                           "Первый кадр ______   Последний кадр ______   Причина ______\n\n")


def classify(row, key):
    """Reject incomplete rows. An incorrect complete answer is a valid observation."""
    status, elapsed, first, last, cause = (row[k].strip() for k in ANSWERS)
    if status == "technical" and not any((elapsed, first, last, cause)):
        return status, None
    time = float(elapsed)
    if status == "timeout" and time == LIMIT and not any((first, last, cause)):
        return status, None
    if (status != "answer" or not math.isfinite(time) or not 0 < time < LIMIT
            or cause not in CAUSES or min(int(first), int(last)) < 0):
        raise ValueError("Invalid or incomplete answer")
    return ("correct" if [int(first), int(last), cause] == key else "wrong"), time


def score(folder, root):
    folder = Path(folder)
    keys = observer_key(root)
    if keys != json.loads((folder/"observer.json").read_text(encoding="utf8")):
        raise ValueError("Predictions or facilitator key changed since preparation")
    remaining = set(schedule())
    counts = {m: {c: dict(correct=0, wrong=0, timeout=0, technical=0)
                  for c in CAUSES} for m in MODES}
    timed = {c: {} for c in CAUSES}
    with (folder/"responses.csv").open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != list(IDS + ANSWERS):
            raise ValueError("Unexpected response sheet header")
        for row in reader:
            item = tuple(row[k] for k in IDS)
            if item not in remaining or None in row or None in row.values():
                raise ValueError(f"Missing, duplicate or unexpected fields on row {reader.line_num}")
            remaining.remove(item)
            person, _, _, mode, clip, track = item
            expected = keys[clip]["answers"][track]
            try:
                status, elapsed = classify(row, expected)
            except ValueError as exc:
                raise ValueError(f"Missing or invalid response on row {reader.line_num}") from exc
            counts[mode][expected[-1]][status] += 1
            if status == "correct":
                timed[expected[-1]].setdefault(person, {})[mode] = elapsed
    if remaining:
        raise ValueError(f"Missing {len(remaining)} planned attempts")
    pairs = {}
    for cause, people in timed.items():
        diffs = [d["baseline"] - d["review"] for d in people.values() if len(d) == 2]
        quartiles = quantiles(diffs, method="inclusive") if len(diffs) >= 2 else None
        pairs[cause] = dict(pairs=len(diffs), median_saved_s=median(diffs) if diffs else None,
                            iqr_s=quartiles[2]-quartiles[0] if quartiles else None)
    return dict(counts=counts, matched_correct=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "score"))
    parser.add_argument("folder", type=Path, help="New directory for prepare, existing one for score")
    parser.add_argument("--root", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--port", type=int, default=8792, help="Local review server port for card links")
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            prepare(args.folder, args.root, args.port)
            print(f"Prepared 8 cards and 32 blank attempts in {args.folder}")
        else:
            print(json.dumps(score(args.folder, args.root), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
