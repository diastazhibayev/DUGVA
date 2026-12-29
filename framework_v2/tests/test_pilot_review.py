"""Synthetic pilot records. These fixtures contain no participant data."""
import csv
import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from pilot_review import CLIPS, MODES, classify, first_interval, prepare, schedule, score


class ReviewPilot(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "pilot"
        folder = self.root / "projected_960"
        folder.mkdir()
        for clip, (g, f) in CLIPS.items():
            frames = []
            for i in range(5):
                tracks = [{"id":f, "cls":"van" if i in (2,3) else "car"}]
                if i != 1:
                    tracks.append({"id":g, "cls":"car"})
                frames.append(dict(id=i, tracks=tracks))
            (folder/f"{clip}.json").write_text(json.dumps(dict(frames=frames)), encoding="utf8")
        prepare(self.out, self.root, 8991)
        self.sheet = self.out/"responses.csv"
        with self.sheet.open(encoding="utf8", newline="") as f:
            self.rows = list(csv.reader(f))

    def write(self, rows):
        with self.sheet.open("w", encoding="utf8", newline="") as f:
            csv.writer(f).writerows(rows)

    def fill(self):
        for row in self.rows[1:]:
            gap = int(row[5]) == CLIPS[row[4]][0]
            elapsed = "8.5" if row[3] == "baseline" else "10"
            row[6:] = ["answer", elapsed, "1", "1", "gap"] if gap else ["answer", elapsed, "2", "3", "filter"]

    def test_balanced_blank_cards_and_create_only(self):
        self.assertEqual(len(list(self.out.glob("P*.md"))), 8)
        self.assertEqual(len(self.rows), 33)
        self.assertTrue(all(row[6:]==[""]*5 for row in self.rows[1:]))
        self.assertEqual(Counter((clip, mode, track) for _, _, _, mode, clip, track in schedule()),
                         Counter({(clip,mode,str(t)):4 for clip,ids in CLIPS.items() for mode in MODES for t in ids}))
        for person in {row[0] for row in schedule()}:
            card=(self.out/f"{person}.md").read_text(encoding="utf8")
            self.assertEqual(card.count("http://127.0.0.1:8991/clips/"),4)
            self.assertEqual(card.count("?pilot=review"),2)
            self.assertEqual(card.count("?pilot=baseline"),2)
            self.assertNotIn("observer.json",card)
            self.assertEqual(len({r[-1] for r in schedule() if r[0]==person}),4)
        with self.assertRaises(FileExistsError):
            prepare(self.out, self.root, 8991)
        with self.assertRaisesRegex(ValueError, "row 2"):
            score(self.out,self.root)

    def test_wrong_answers_timeout_and_issues_remove_only_their_pairs(self):
        self.fill()
        self.rows[1][6:]=["timeout","120","","",""]
        self.rows[2][6:]=["technical","","","",""]
        self.rows[5][8]="1"  # Wrong boundary for a filter interval.
        self.rows[6][-1]="filter"  # Correct frames, wrong cause for a gap.
        self.write(self.rows)
        result=score(self.out,self.root)
        baseline=result["counts"]["baseline"]
        self.assertEqual(baseline["gap"],dict(correct=6,wrong=1,timeout=1,technical=0))
        self.assertEqual(baseline["filter"],dict(correct=6,wrong=1,timeout=0,technical=1))
        for x in result["matched_correct"].values():
            self.assertEqual(x,dict(pairs=6,median_saved_s=-1.5,iqr_s=0.))

    def test_no_correct_pairs_and_reject_missing_or_duplicate(self):
        self.fill()
        for row in self.rows[1:]:
            if row[3]=="baseline":
                row[8]="0"
        self.write(self.rows)
        result=score(self.out,self.root)
        for x in result["matched_correct"].values():
            self.assertEqual(x,dict(pairs=0,median_saved_s=None,iqr_s=None))
        for bad in (self.rows[:-1], self.rows + [self.rows[1]], self.rows[:1] + [self.rows[1][:-1]]):
            self.write(bad)
            with self.assertRaises(ValueError):
                score(self.out,self.root)

    def test_invalid_time_fields_or_blank_reason_rejected(self):
        item=dict(status="answer",elapsed_s="3.4",first="7",last="8",cause="gap")
        for change in (dict(elapsed_s="120"),dict(elapsed_s="-1"),dict(elapsed_s="NaN"),
                       dict(cause=""),dict(first=""),dict(status="timeout"),dict(status="")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                classify(dict(item,**change), [7,8,"gap"])

    def test_changed_input_or_inconclusive_question_rejected(self):
        p=self.root/"projected_960/cam3_2.json"
        data=json.loads(p.read_bytes())
        p.write_text(json.dumps(data)+"\n",encoding="utf8")
        with self.assertRaisesRegex(ValueError,"changed"):
            score(self.out,self.root)
        frames=data["frames"]
        frames[1]["tracks"]=[]
        with self.assertRaisesRegex(ValueError,"different causes"):
            first_interval(frames,50)
