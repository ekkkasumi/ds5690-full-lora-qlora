import tempfile
import unittest
from run import extract, chunks, recover, suffixes
from gsm8k_parser import normalize_number, parse_first_answer

class Core(unittest.TestCase):
    def test_extract(self):
        self.assertEqual(extract("work 12\n#### -1,234.50"), "-1234.50")
        self.assertIsNone(extract("Answer: 12"))
    def test_batches(self):
        self.assertEqual(list(chunks([1,4,6],2)), [[1,4],[6]])
    def test_suffix(self):
        self.assertEqual(list(suffixes([[0,5,3,9,9],[1,2,3,4,5]],2,{9},3)), [([3],False),([3,4,5],True)])
    def test_resume(self):
        with tempfile.TemporaryFile() as f:
            f.write(b'{"id":2}\n{"id":')
            self.assertEqual(recover(f), {2})
            f.write(b'{"id":1}\n')
            self.assertEqual(recover(f), {1,2})
    def test_gsm8k_parser(self):
        self.assertEqual(normalize_number("-1,234.50"), "-1234.5")
        self.assertEqual(parse_first_answer("work\n#### 42.\nQuestion: next\n#### 99")[:2], ("42", "####"))
        self.assertEqual(parse_first_answer("The answer is 1,200.\n[Question] next")[:2],
                         ("1200", "explicit_final_answer"))
        self.assertEqual(parse_first_answer("2 + 2 = 4.")[0], None)
