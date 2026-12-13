import json
import tempfile
import unittest
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from el.training.dataset_io import read_jsonl


class DatasetIOTests(unittest.TestCase):
    def test_reads_el_record(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.jsonl"
            path.write_text(json.dumps({"ai_name": "EL", "input": "Halo", "output": "Hai"}) + "\n", encoding="utf-8")
            examples, errors = read_jsonl(path)
            self.assertEqual(errors, [])
            self.assertEqual(examples[0]["ai_name"], "EL")
            self.assertEqual(examples[0]["input"], "Halo")

    def test_rejects_wrong_ai_name(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.jsonl"
            path.write_text(json.dumps({"ai_name": "OTHER", "input": "Halo", "output": "Hai"}) + "\n", encoding="utf-8")
            examples, errors = read_jsonl(path)
            self.assertEqual(examples, [])
            self.assertTrue(any("ai_name" in error for error in errors))

    def test_legacy_record_defaults_to_el(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.jsonl"
            path.write_text(json.dumps({"input": "Halo", "output": "Hai"}) + "\n", encoding="utf-8")
            examples, errors = read_jsonl(path)
            self.assertEqual(errors, [])
            self.assertEqual(examples[0]["ai_name"], "EL")


if __name__ == "__main__":
    unittest.main()
