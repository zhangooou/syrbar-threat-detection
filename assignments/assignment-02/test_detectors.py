"""Run with python -m unittest -v after training."""
import csv
from pathlib import Path
import tempfile
import unittest

import torch
from detectors import encode, load, score
from predict import parse, predict


class InputTests(unittest.TestCase):
    def test_events(self):
        for value in ['E5 E22', '[E5,E22]', "['E5', 'E22']"]:
            self.assertEqual(parse(value, 'events'), ['E5','E22'])
        for value in ['', '[]', 'E2 hello']:
            with self.assertRaises(ValueError):
                parse(value, 'events')

    def test_padding_unknown_and_truncation(self):
        ids = encode(['ab','aaaab'], {'a':2}, 3)
        self.assertEqual(ids.tolist(), [[2,1,0],[2,2,2]])

    def test_reject_ambiguous(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'in.csv'
            path.write_text('url,events\nx,E2\n')
            with self.assertRaises(ValueError):
                predict(path, Path(tmp)/'out.csv')
            with self.assertRaises(ValueError):
                predict(path, path)

    def test_saved_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = [Path(tmp)/name for name in ('in.csv','out.csv')]
            for kind, text in [('url','https://library.invalid/'),('events','E5 E22 E999')]:
                src.write_text(f'id,{kind}\n007,{text}\n001,{text}\n')
                predict(src, dst)
                with dst.open() as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual([r['id'] for r in rows], ['007','001'])
                net, state = load(kind)
                ids = encode([parse(text,kind)], state['vocab'],state['length'])
                ref = float(score(net,ids)[0])
                for row in rows:
                    self.assertAlmostEqual(float(row['score']), ref, places=5)
                    self.assertEqual(int(row['alert']), int(ref>=state['threshold']))
                    self.assertEqual(row[kind], text)

    def test_packed_gru_padding(self):
        net, state = load('events')
        sample = torch.tensor([[2,3]])
        padded = torch.tensor([[2,3,0,0]])
        torch.testing.assert_close(net(sample), net(padded))
