"""Joint scoring and cross-run comparisons use references, never predicted ID equality."""
from types import SimpleNamespace
import unittest

from experiment_quality import Match, Scores, compare, paired, summarize


def sample():
    frames, truth = [], []
    for fid, moving in enumerate((False, True, True)):
        key = f"{fid+5:06d}"
        target = dict(tracking_id=55, bbox=dict(x1=1, x2=4, y1=3, y2=7),
                      confidence=.8, local_x_m=float(fid), local_y_m=0.,
                      alternative=dict(local_x_m=1., local_y_m=0.),
                      limited=dict(local_x_m=.25, local_y_m=0.),
                      refined=dict(local_x_m=1., local_y_m=0.))
        target['class'] = 'car'
        targets = [target]
        if fid == 0:
            targets.append(dict(target, tracking_id=7, review_flag='duplicate'))
        frames.append(dict(frame_id=fid, source_id=key, targets=targets))
        point = dict(id=55, ref_id="R", ref_x=0., ref_y=0., x=float(fid), y=0.,
                     bbox=[1, 3, 4, 7], cls='car', confidence=.8, raw_match=True,
                     consistent=True, strict=True, moving=moving)
        refs = [dict(id="R", moving=moving, x=0., y=0.), dict(id="S", moving=True, x=3., y=2.)]
        truth.append(dict(id=fid, source_id=key, points=[point], ref_boxes=refs))
    meta = dict(source_id='cam4_4', summary=dict(observations=4), quality=dict(flagged=1))
    return SimpleNamespace(meta=meta, frames=frames), dict(
        id='cam4_4', frames=truth, summary=dict(n_ref=6, n_pred=3, n_pairs=3, n_strict=3,
                                              moving=dict(n_ref=5)))


class CombinedTests(unittest.TestCase):
    def test_step_requires_both_endpoints_moving(self):
        stats = summarize([compare(*sample())])
        self.assertEqual(stats['eligible'], 6)
        self.assertEqual(stats['moving_eligible'], 5)
        self.assertEqual(stats['flagged_all'], 1)
        self.assertEqual(stats['hidden_unscored'], 1)
        self.assertEqual(stats['raw']['all']['steps'], 2)
        self.assertEqual(stats['raw']['moving']['steps'], 1)
        self.assertEqual(stats['raw']['moving']['pass_2m'], 2)
        self.assertEqual(stats['raw']['moving']['pass_1m'], 1)

    def test_different_ground_truth_raises(self):
        a = compare(*sample())
        clip, truth = sample()
        truth['frames'][0]['ref_boxes'][1]['x'] += 1
        with self.assertRaises(ValueError):
            paired([a], [compare(clip, truth)])

    def test_paired_success_is_not_a_match(self):
        keys = [('cam3_1', f, str(f), '5') for f in range(5)]
        refs = dict.fromkeys(keys, (0., 0., True))

        def build(offset):
            matches = [Match(keys[i+offset], i != 2,
                             {'raw': (i+offset, None), 'refined': (1., None)},
                             True, False, 'duplicate' if i == 0 else None)
                       for i in range(3)]
            return Scores(refs, 3, 1, matches, [])

        result = paired([build(0)], [build(1)])
        self.assertEqual(result['matched'], dict(both=2, only_base=1, only_shared=1, neither=1))
        self.assertEqual(result['common_valid'], 1)
        self.assertAlmostEqual(result['raw']['common_matched']['base_rmse_m'], (2.5)**.5)
        self.assertEqual(result['refined']['pass_2m']['only_shared'], 1)
        self.assertEqual(result['refined']['visible_pass_2m']['both'], 0)
