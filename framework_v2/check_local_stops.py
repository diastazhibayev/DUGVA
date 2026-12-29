"""Report horizontal error and coverage for measured stops without changing the run."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

from uav_events.local_stops import MATCHES, SURVEY, score_local_stops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, help="Finished local run directory")
    parser.add_argument("survey_csv", type=Path, help=SURVEY)
    parser.add_argument("matches_csv", type=Path, help=MATCHES)
    args = parser.parse_args()
    try:
        report = score_local_stops(args.session, args.survey_csv, args.matches_csv)
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
