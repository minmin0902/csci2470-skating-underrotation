"""Focused checks for the new input/identity/evaluation boundaries; no full training."""
import argparse
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import common
import tcn
import tcn_combos_feet as study


def row(name, sample, joints=17, label='ok', split='train'):
    rng = np.random.default_rng(sum(map(ord, name)))
    k = rng.normal(size=(12, joints, 3)).astype(np.float32)
    k[:, 5:7, 1] += 2
    return dict(name=name, sample=sample, label=label, split=split,
                jump='3T', fps=25.0, kpts=k)


class InputAndProtocolChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_original17_arrays_and_augmentation_are_unchanged(self):
        rows = [row('a', 1), row('b', 2, label='<')]
        rows[0]['kpts'][3:5, 7] = np.nan
        ours = study.arrays(rows, 17)
        original = common.make_arrays(rows, 'coco3d')
        for a, b in zip(ours, original):
            np.testing.assert_array_equal(a, b)
        tcn.FLIP = common.FORMATS['coco3d']['flip']
        x = torch.from_numpy(ours[0])
        torch.manual_seed(5)
        expected = tcn.augment(x)
        torch.manual_seed(5)
        actual = study.mirror(x, 17)
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)

    def test_foot_flip_swaps_whole_feet_and_preserves_padding(self):
        x = torch.arange(2 * 5 * 23 * 3).float().reshape(2, 5, 69)
        x[:, 3:] = 0
        torch.manual_seed(0)
        # The first item is selected under this seed (first draw < 0.5).
        actual = study.mirror(x, 23).reshape(2, 5, 23, 3)
        expected = x.reshape(2, 5, 23, 3)[0, :, study.FLIP23].clone()
        expected[..., 0] *= -1
        torch.testing.assert_close(actual[0], expected)
        self.assertTrue(torch.equal(actual[:, 3:], torch.zeros_like(actual[:, 3:])))
        self.assertEqual([study.FLIP23[i] for i in study.FLIP23], list(range(23)))

    def test_combos_only_from_training_programs(self):
        tr, va, te = [row('s1_a', 1)], [row('s2_a', 2)], [row('s3_a', 3, split='test')]
        combo = [row(f's{n}_c', n) for n in (1, 2, 3, 999)]
        self.assertEqual([r['name'] for r in study.select_combos(combo, tr, va, te)], ['s1_c'])
        with self.assertRaisesRegex(ValueError, 'more than one'):
            study.select_combos(combo, tr, [row('s1_b', 1)], te)

    def test_pair_rejects_changed_original_joint_or_coverage(self):
        a = row('a', 1)
        b = copy.deepcopy(a)
        b['kpts'] = np.concatenate([a['kpts'], np.zeros((12, 6, 3), np.float32)], axis=1)
        study.pair_rows([a], [b], 'test')
        b['kpts'][0, 15, 0] += 1
        with self.assertRaisesRegex(ValueError, 'original joints'):
            study.pair_rows([a], [b], 'test')
        with self.assertRaisesRegex(ValueError, 'coverage'):
            study.pair_rows([a], [], 'test')

    def test_saved_predictions_round_trip_without_threshold_change(self):
        rows = [row('a', 1), row('b', 2, label='<')]
        p = np.array([0.123456789, 0.987654321], dtype=np.float32)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'val.csv'
            study.write_csv(path, study.prediction_rows(rows, p, 'val', 0))
            actual = study.read_val(path, rows)
            np.testing.assert_array_equal(actual, p.astype(float))

    def test_changed_protocol_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            study.freeze_protocol(d, {'data': 'a'})
            study.freeze_protocol(d, {'data': 'a'})
            with self.assertRaisesRegex(ValueError, 'NEW'):
                study.freeze_protocol(d, {'data': 'b'})

    def test_evaluation_requires_all_variants_and_seeds_before_predicting(self):
        with tempfile.TemporaryDirectory() as d:
            a = argparse.Namespace(out=d, seeds=5)
            with self.assertRaises(FileNotFoundError):
                study.freeze_evaluation({'val': [row('a', 1)]}, a, {'v': 1})
            self.assertFalse((Path(d) / 'evaluation_plan.json').exists())

    def test_23point_model_backward_has_finite_gradients(self):
        model = tcn.TCN(c_in=69, hidden=8, levels=2)
        x = torch.randn(3, 20, 69)
        mask = torch.ones(3, 20)
        mask[0, 10:] = 0
        x[0, 10:] = 0
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x, mask), torch.tensor([0., 1., 0.]))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_checkpoint_resume_and_evaluation_pipeline_on_synthetic_rows(self):
        with tempfile.TemporaryDirectory() as d:
            a = argparse.Namespace(out=d, seeds=1, epochs=1, patience=1, bs=2,
                predict_bs=4, hidden=8, levels=2, drop=0.2, lr=0.001, wd=0.001,
                device='cpu', bootstrap=30)
            protocol = {'synthetic_fixture': True}
            rows = {split: [row(f's{n}_element1', n, 23, label=label, split=split)
                            for n, label in zip(ids, ['ok', '<', 'ok', '<'])]
                    for split, ids in [('train', range(90001, 90005)),
                                       ('val', range(90005, 90009)), ('test', range(90009, 90013))]}
            by23 = {r['name']: r for rs in rows.values() for r in rs}
            for variant, j in study.VARIANTS.items():
                tr, va = study.arrays(rows['train'], j), study.arrays(rows['val'], j)
                study.train_one(0, variant, tr, va, rows['val'], a, protocol)
                # A completed, unchanged run can be resumed without fitting again.
                study.train_one(0, variant, tr, va, rows['val'], a, protocol)
            study.evaluate_stage(rows, by23, a, protocol)
            result = json.loads((Path(d) / 'results.json').read_text())
            self.assertEqual(set(result['results']), set(study.VARIANTS))
            self.assertTrue((Path(d) / 'evaluation_plan.json').is_file())
            text = (Path(d) / 'report.txt').read_text()
            self.assertIn('NONFINAL CHECK', text)
            for variant in study.VARIANTS:
                self.assertTrue((Path(d) / 'preds' / f'{variant}.csv').is_file())


if __name__ == '__main__':
    unittest.main()
