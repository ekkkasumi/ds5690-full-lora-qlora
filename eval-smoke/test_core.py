import tempfile
import unittest
from run import extract, chunks, recover, suffixes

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
