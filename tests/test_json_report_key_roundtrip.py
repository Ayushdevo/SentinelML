import tempfile
import unittest
from pathlib import Path
from src.artifacts import write_json_atomic,read_json


class JsonReportKeyRoundtripTest(unittest.TestCase):
    def test_invalid_nested_keys_do_not_replace_existing_report(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'report.json'
            write_json_atomic(path,{'original':True})
            for invalid in ({1:'one','1':'string'}, {'nested':[{False:1}]}):
                with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError,'keys must be strings'):
                    write_json_atomic(path,invalid)
                self.assertEqual(read_json(path),{'original':True})
