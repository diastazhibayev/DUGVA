import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.verify_evidence import SUITES, verify_files


class StudyExportTest(unittest.TestCase):
    def test_inventory_detects_changed_or_removed_results(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            files = ["scripts/verify_evidence.py", "docs/results/evaluation_environment.json",
                     "docs/results/example.json", *("tests/" + name for name in SUITES)]
            inventory = root / "STUDY_SHA256.json"
            for name in files:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"{}")
            hashes = {name: hashlib.sha256(b"{}").hexdigest() for name in files}
            inventory.write_text(json.dumps(hashes))
            self.assertEqual(verify_files(root), len(files))
            result = root / "docs/results/example.json"
            result.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "example.json"):
                verify_files(root)
            result.unlink()
            with self.assertRaisesRegex(ValueError, "example.json"):
                verify_files(root)
            inventory.write_text("{}")
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                verify_files(root)
