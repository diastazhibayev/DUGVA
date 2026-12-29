"""Prefetch must preserve decode order, checksums and failures without loading YOLO."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, current_thread
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np


def _load_agi_run():
    source = Path(__file__).resolve().parents[2] / "scripts" / "agi_run.py"
    spec = spec_from_file_location("_test_agi_source", source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class OrderedImagesTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.agi = _load_agi_run()
        self.agi.DATA = Path(temp.name)
        self.folder = self.agi.DATA / "4"
        self.folder.mkdir()
        self.payloads = {k: bytes([255, k, 0]) for k in (9, 2, 11)}
        for source, data in self.payloads.items():
            (self.folder / f"{source:06d}.jpg").write_bytes(data)
        self.cv = SimpleNamespace(imdecode=self.decode, IMREAD_COLOR=19)
        fake_modules = patch.dict("sys.modules", cv2=self.cv)
        fake_modules.start()
        self.addCleanup(fake_modules.stop)

    def decode(self, buffer, mode):
        self.assertEqual(mode, self.cv.IMREAD_COLOR)
        self.assertEqual(buffer.dtype, np.uint8)
        return SimpleNamespace(shape=(2160, 3840, 3), data=buffer.tobytes())

    def test_sequential_and_prefetched_inputs_agree_even_for_one_shot_iterators(self):
        for ids in ([], [11], [9, 2, 11]):
            for prefetch in (False, True):
                with self.subTest(ids=ids, prefetch=prefetch):
                    frames = self.agi.ordered_images(4, iter(ids), prefetch=prefetch)
                    self.assertEqual(
                        [(source, digest, image.data) for source, digest, image in frames],
                        [(i, sha256(self.payloads[i]).hexdigest(), self.payloads[i]) for i in ids])

    def test_worker_decodes_only_one_ahead_and_stops_when_consumer_closes(self):
        calls, ready = [], Event()

        def record(buf, mode):
            calls.append((int(buf[1]), current_thread()))
            if len(calls) == 2:
                ready.set()
            return self.decode(buf, mode)

        self.cv.imdecode = record
        images = self.agi.ordered_images(4, [9, 2, 11], prefetch=True)
        try:
            self.assertEqual(next(images)[0], 9)
            self.assertTrue(ready.wait(5), "second image had not started in the background")
        finally:
            images.close()
        self.assertEqual([n for n, _ in calls], [9, 2])
        self.assertIsNot(calls[0][1], current_thread())
        self.assertFalse(calls[-1][1].is_alive())

    def test_reader_error_after_last_good_frame(self):
        for fast in (False, True):
            images = self.agi.ordered_images(4, [9, 3, 11], prefetch=fast)
            self.assertEqual(next(images)[0], 9)
            with self.assertRaises(FileNotFoundError):
                next(images)
            self.assertEqual(list(images), [])

    def test_decode_rejects_empty_or_wrong_shape_and_propagates_codec_failures(self):
        for fast in (False, True):
            for bad in (None, SimpleNamespace(shape=(2160, 3840)), SimpleNamespace(shape=(1, 1, 3))):
                self.cv.imdecode = lambda *args: bad
                with self.assertRaisesRegex(ValueError, "camera 4, frame 11"):
                    list(self.agi.ordered_images(4, [11], prefetch=fast))

            def decode_error(*args):
                raise RuntimeError("codec failed")

            self.cv.imdecode = decode_error
            with self.assertRaisesRegex(RuntimeError, "codec failed"):
                list(self.agi.ordered_images(4, [2, 9], prefetch=fast))
