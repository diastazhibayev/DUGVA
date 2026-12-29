import json
import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
from detection_lab.core import match, run, frames


class FakeDetector:
    def __init__(self, results):
        self.results = iter(results)

    def predict(self, image):
        return next(self.results)


class DetectionLabTests(unittest.TestCase):
    def test_matching_duplicate_and_wrong_class(self):
        truth = [{'bbox': [0, 0, 10, 10], 'class_id': 2}]
        predictions = [{'bbox': [0, 0, 10, 10], 'class_id': c, 'score': .9} for c in (7, 2, 2)]
        self.assertEqual(match(predictions, truth, .5), {0})
        self.assertEqual(match(predictions[:1], truth, .5), set())

    def test_labelled_misses_and_negative_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root / 'images'; source.mkdir()
            for i in range(4):
                cv2.imwrite(str(source / f'{i}.png'), np.zeros((20, 20, 3), np.uint8))
            obj = {'bbox': [1, 1, 10, 10], 'class_id': 2, 'target_id': 'car'}
            labels = root / 'labels.json'
            labels.write_text(json.dumps({f'{i}.png': [obj] if i < 3 else [] for i in range(4)}))
            pred = {'bbox': [1, 1, 10, 10], 'class_id': 2, 'score': .9}
            cfg = {'source': str(source), 'annotations': str(labels), 'confidence': .3,
                   'sequence': True, 'max_miss_frames': 1}
            result = run(cfg, root / 'result', FakeDetector([[pred], [], [], [pred]]))
            self.assertEqual((result['tp'], result['fp'], result['fn']), (1, 1, 2))
            self.assertEqual(result['precision'], .5)
            self.assertEqual(result['recall'], 1 / 3)
            self.assertEqual(result['target_longest_miss_frames'], {'car': 2})
            self.assertEqual(result['continuity_gate'], 'fail')
            with self.assertRaises(FileExistsError):
                run(cfg, root / 'result', FakeDetector([]))

    def test_unlabelled_is_not_accuracy_and_natural_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root / 'images'; source.mkdir()
            for name in ('10.png', '2.png'):
                cv2.imwrite(str(source / name), np.zeros((20, 20, 3), np.uint8))
            self.assertEqual([key for key, _ in frames(source)], ['2.png', '10.png'])
            result = run({'source': str(source), 'confidence': .3}, root / 'result', FakeDetector([[], []]))
            self.assertIsNone(result['recall'])
            self.assertEqual(result['quality_gate'], 'not_evaluated')

    def test_partial_labels_do_not_pass_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root / 'images'; source.mkdir()
            for i in range(2):
                cv2.imwrite(str(source / f'{i}.png'), np.zeros((20, 20, 3), np.uint8))
            pred = {'bbox': [1, 1, 10, 10], 'class_id': 2, 'score': .9}
            labels = root / 'labels.json'; labels.write_text(json.dumps({'0.png': [pred]}))
            result = run({'source': str(source), 'annotations': str(labels), 'confidence': .3},
                         root / 'result', FakeDetector([[pred], []]))
            self.assertEqual(result['recall'], 1)
            self.assertEqual(result['quality_gate'], 'not_evaluated')
