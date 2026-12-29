"""Verify the published sweep from portable data without Blender or the capture archives."""
import csv
import hashlib
import json
from math import hypot, sqrt
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'docs/results'


class PublishedSweepTest(unittest.TestCase):
    def test_raw_positions_and_counts(self):
        obj = json.loads((DATA/'blender_sweep.json').read_text(encoding='utf8'))
        plan = ROOT/'configs/blender_sweep.json'
        self.assertEqual(obj['plan'], json.loads(plan.read_text(encoding='utf8')))
        self.assertEqual(obj['validation']['plan_sha256'], hashlib.sha256(plan.read_bytes()).hexdigest())
        self.assertTrue(obj['validation']['complete'])
        self.assertEqual(obj['validation']['unchecked_renders'], [])
        self.assertEqual(obj['counts'], dict(runs=22, flights=10, frames=1320, opportunities=2160))
        raw = DATA/'blender_sweep_positions.csv'
        self.assertEqual(obj['csv_sha256']['positions.csv'], hashlib.sha256(raw.read_bytes()).hexdigest())
        with raw.open(encoding='utf8', newline='') as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 2160)
        seen = set()
        for row in rows:
            run, frame, car = row['id'], int(row['frame_id']), row['car']
            self.assertNotIn((run, frame, car), seen)
            seen.add((run, frame, car))
            self.assertIn(frame, range(60))
            self.assertEqual(int(row['source_frame_id']), frame+30)
            info = obj['runs'][run]['condition']
            self.assertEqual(int(row['seed']), info['seed'])
            self.assertIn(car, ('car_01', 'car_02') if info['scenario'] == '06' else ('car_01',))
            if row['accepted'] == '1':
                e, n = (float(row['estimate_'+axis+'_m'])-float(row['truth_'+axis+'_m'])
                        for axis in ('east', 'north'))
                self.assertAlmostEqual(float(row['error_m']), hypot(e,n), places=9)
            else:
                self.assertEqual((row['accepted'], row['track_id'], row['error_m']), ('0', '', ''))
        for name, summary in obj['groups'].items():
            errors = [float(r['error_m']) for r in rows if r['id'].rsplit('_', 1)[0] == name and r['error_m']]
            self.assertEqual(len(errors), summary['accepted'])
            self.assertEqual(sum(x <= 1 for x in errors), summary['within_1_m'])
            self.assertEqual(sum(x <= 2 for x in errors), summary['within_2_m'])
            self.assertAlmostEqual(sqrt(sum(x*x for x in errors)/len(errors)), summary['rmse_m'], places=10)
            for repeat in ('1', '2'):
                key = name+'_'+repeat
                raw_run = obj['runs'][key]
                render = obj['validation']['runs'][key]['render']
                self.assertEqual(raw_run['pixels_sha256'], render['pixels_sha256'])
                self.assertEqual(raw_run['truth_sha256'], render['truth_sha256'])
                self.assertAlmostEqual(raw_run['geo']['rmse_m'], obj['decomposition'][key]['botsort_px4_m'])
