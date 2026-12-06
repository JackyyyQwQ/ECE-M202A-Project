"""Annotation adapter checks without accessing public waveforms."""
import tempfile
import unittest
from pathlib import Path
from .run import annotations


class AnnotationTests(unittest.TestCase):
    def parse(self,body):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'labels.tsv'
            path.write_text('filename\tevent_label\tonset\toffset\n'+body)
            return annotations(path)
    def test_empty_annotation_retains_negative_recording(self):
        self.assertEqual(self.parse('negative.wav\t\t\t\n'),{'negative.wav':[]})
    def test_reject_invalid_class(self):
        with self.assertRaises(AssertionError):self.parse('x.wav\tunknown\t0\t1\n')
    def test_reject_reversed_interval(self):
        with self.assertRaises(AssertionError):self.parse('x.wav\tSpeech\t2\t1\n')
    def test_preserve_intervals(self):
        self.assertEqual(self.parse('x.wav\tSpeech\t0.13\t1.27\n'),{'x.wav':[('Speech',.13,1.27)]})


if __name__=='__main__':unittest.main(verbosity=2)
