"""Recompute the published table without the exporter, runs directory or dependencies."""
import json
import math
import unittest
from pathlib import Path


DOCS = Path(__file__).resolve().parents[1] / 'docs'
SOURCES = {
    (505, '02'): 'control', (505, '03'): 'control',
    (606, '02'): 'control', (606, '03'): 'control',
    (202, '06'): 'reference', (707, '06'): 'transfer',
}


def load(name):
    return json.loads((DOCS / 'results' / f'{name}.json').read_text(encoding='utf-8'))


class AnchorEvidenceTests(unittest.TestCase):
    def distances(self, rows, reference):
        ids = reference['stages']['canonical_ids']
        frames = reference['tracking']['frames']
        seen = set()
        errors = {}
        for frame, target, track, vector in rows:
            key = frame, target
            self.assertNotIn(key, seen)
            seen.add(key)
            if vector is None:
                self.assertIsNone(track)
                continue
            self.assertEqual(track, ids[target])
            east, north = vector
            errors[key] = math.hypot(east, north)
            self.assertTrue(math.isfinite(errors[key]))
        self.assertSetEqual(seen, {(i, name) for i in range(frames) for name in ids})
        self.assertEqual(len(errors), reference['n'])
        return errors

    def test_published_table(self):
        data = load('anchor_study')
        self.assertEqual(data['columns'], ['frame_id', 'target', 'tracking_id', 'error_en_m'])
        self.assertCountEqual([(f['seed'], f['scenario']) for f in data['flights']], SOURCES.keys())
        document = (DOCS / 'ANCHOR_STUDY_RU.md').read_text(encoding='utf-8')
        table = [line for line in document.splitlines() if line.startswith('| ') and line[2].isdigit()]
        expected = []
        for flight in data['flights']:
            key = flight['seed'], flight['scenario']
            with self.subTest(flight=key):
                source = load('flight_' + SOURCES[key])
                ref, = [r for r in source['test'] if (r['seed'], r['scenario']) == key]
                for field in ('pixels', 'telemetry', 'n'):
                    self.assertEqual(flight[field], ref[field])
                variants = flight['variants']
                self.assertSetEqual(set(variants), {'ground', 'filter', 'roof', 'bottom'})
                base = self.distances(variants['ground']['samples'], ref)
                row = [f'{key[0]} / {key[1]}', str(len(base))]
                for name in ('ground', 'filter', 'roof', 'bottom'):
                    variant = variants[name]
                    errors = base if name == 'ground' else self.distances(variant['samples'], ref)
                    self.assertSetEqual(set(errors), set(base))
                    rmse = math.sqrt(sum(d ** 2 for d in errors.values()) / len(errors))
                    self.assertAlmostEqual(rmse, variant['rmse_m'], delta=1e-12)
                    row.append(f'{rmse:.4f}'.replace('.', ','))
                    if name == 'ground':
                        self.assertAlmostEqual(rmse, ref['stages']['end_to_end_rmse_m'], delta=1e-12)
                        continue
                    pair = ref['paired'][name]
                    self.assertEqual((pair['common_count'], pair['lost'], pair['gained']), (len(base), 0, 0))
                    self.assertAlmostEqual(pair['candidate_rmse_m'], rmse, delta=1e-12)
                    self.assertAlmostEqual(pair['baseline_rmse_m'], variants['ground']['rmse_m'], delta=1e-12)
                    better = sum(errors[k] < base[k] for k in base)
                    ties = sum(errors[k] == base[k] for k in base)
                    self.assertEqual((better, ties), (variant['improved'], variant['tied']))
                    if name != 'filter':
                        self.assertEqual(ties, 0)
                    row.append(str(better))
                expected.append('| ' + ' | '.join(row) + ' |')
        self.assertCountEqual(table, expected)


if __name__ == '__main__':
    unittest.main()
