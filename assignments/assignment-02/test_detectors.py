"""Run with python -m unittest -v after training."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import torch
from detectors import encode, load, score, MODELS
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

    def test_malformed_csv_does_not_replace_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = [Path(tmp)/name for name in ('in.csv', 'out.csv')]
            dst.write_text('preserve me')
            for text in ['url,url\na,b\n', 'events,score\nE1,0\n',
                         'url,alert\na,1\n', 'events,id\nE1\n', 'url\na,b\n',
                         'id\n1\n', 'events\nE1\ninvalid\n']:
                with self.subTest(text=text), self.assertRaises(ValueError):
                    src.write_text(text)
                    predict(src, dst)
                self.assertEqual(dst.read_text(), 'preserve me')

    def test_batch_boundary_and_threshold_equality(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = [Path(tmp)/name for name in ('in.csv', 'out.csv')]
            with src.open('w', encoding='utf-8-sig', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['id', 'events', 'notes'])
                for i in range(257):
                    writer.writerow([f'{i:04}', '[E1,E2]', 'a,b'])
            state = dict(vocab={'E1': 2, 'E2': 3}, length=2, threshold=0.5)
            with patch('predict.load', return_value=(None, state)), \
                    patch('predict.score', side_effect=[np.zeros(256), np.array([0.5])]):
                predict(src, dst)
            with dst.open(newline='') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 257)
            self.assertEqual([r['id'] for r in rows], [f'{i:04}' for i in range(257)])
            self.assertEqual([r['alert'] for r in rows], ['0'] * 256 + ['1'])
            self.assertEqual(rows[-1]['notes'], 'a,b')

    def test_baseline_artifacts(self):
        url_vec, url_lr = joblib.load(MODELS / 'url.joblib')
        url_cut = float(np.load(MODELS / 'url_lr_threshold.npy'))
        count_vec, count_lr, count_cut = joblib.load(MODELS / 'counts.joblib')
        for vec, model, cut, sample in [
            (url_vec, url_lr, url_cut, 'https://library.invalid/'),
            (count_vec, count_lr, count_cut, 'E5 E22 E9')
        ]:
            self.assertTrue(0 <= cut <= 1)
            self.assertEqual(model.classes_.tolist(), [0, 1])
            probability = model.predict_proba(vec.transform([sample]))[0, 1]
            self.assertTrue(0 <= probability <= 1)
