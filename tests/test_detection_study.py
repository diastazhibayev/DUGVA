import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from scripts.compare_detection import SIZES, band, breakdown, compare, matched
from scripts.evaluate_detection import CLASSES, latency


class DetectionStudyTest(unittest.TestCase):
    def test_warmup_and_throughput(self):
        result = latency([10., .2, .3])
        self.assertEqual(result['timed_images'], 2)
        self.assertEqual(result['images_per_s'], 4.)
        self.assertEqual(result['p50_ms'], 250.)
        self.assertIsNone(latency([10.])['p95_ms'])

    def test_match_ids_and_area_boundaries(self):
        box = [1, 2, 31, 32]
        self.assertEqual(matched([(box, 3), (box, 4)],
                                 [box+[.3, 3], box+[.29, 4], box+[.4, 3]], .30), {0})
        self.assertEqual(band(box), 'small')
        self.assertEqual(band([0, 0, 32, 32]), 'medium')
        self.assertEqual(band([0, 0, 96, 96]), 'large')

    def test_refuse_changed_model(self):
        base = dict(images=2, data_sha256='a', weights_sha256='b', nms_iou=.7, max_det=500,
                    confidence=.30, ap_floor=.001, imgsz=640, map50=.5, map50_95=.4, per_class={})
        reports = {s: dict(base, runtime={}, imgsz=s) for s in SIZES}
        self.assertEqual(compare(reports, base),
                         dict(identical_counts=True, difference=dict(map50=0., map50_95=0.)))
        reports[960]['weights_sha256'] = 'bad'
        with self.assertRaises(ValueError):
            compare(reports, base)

    def test_same_count_can_hide_gains_and_losses(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ('images', 'annotations'):
                (root/name).mkdir()
            ann = b'0,0,10,10,1,4,0,0\n0,0,50,50,1,4,0,0\n'
            (root/'images/a.jpg').write_bytes(b'image')
            (root/'annotations/a.txt').write_bytes(ann)
            digest = hashlib.sha256(b'a.jpg'+ann+b'image').hexdigest()
            classes = {k: dict(tp=0, fn=0) for k in CLASSES.values()}
            classes['car'] = dict(tp=1, fn=1)
            reports = {s: dict(images=1, confidence=.30, data_sha256=digest, per_class=classes)
                       for s in SIZES}
            logs = {s: io.StringIO(json.dumps(['a.jpg', [[0, 0, w, w, .9, 3]]]))
                    for s, w in zip(SIZES, (50, 10, 10))}
            result = breakdown(root, logs, reports)
            self.assertEqual(result['all']['paired']['640_to_960'], dict(gained=1, lost=1))
            self.assertEqual(result['small']['tp'][960], 1)
            self.assertIsNone(result['large']['recall'][640])
