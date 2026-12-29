import unittest

from scripts.evaluate_detection import windows


class SliceTests(unittest.TestCase):
    def test_rectangles_cover_the_frame_and_overlap(self):
        for width, height in [(1920, 1080), (1365, 767)]:
            full, tl, tr, bl, br = windows(width, height)
            self.assertEqual(full, (0, 0, width, height))
            self.assertEqual(tl[:2], (0, 0))
            self.assertEqual(br[2:], (width, height))
            self.assertEqual(tr[2], width)
            self.assertEqual(bl[3], height)
            self.assertGreaterEqual((tl[2] - tr[0]) / tl[2], .20)
            self.assertGreaterEqual((tl[3] - bl[1]) / tl[3], .20)
            for x, y, right, bottom in [tr, bl, br]:
                self.assertEqual((right - x, bottom - y), tl[2:])
