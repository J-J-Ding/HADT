"""Chunked reviewer metrics must match whole-variable evaluation."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data_provider.scaler import StandardScaler
from models.hadt_nq import HADTNQ
from scripts.reviewer_components import attention_diagnostics, evaluate
from scripts.reviewer_extension_metrics import boundary_diagnostics_extended, evaluate_extended
from utils.losses import DEFAULT_QUANTILES


class FixedIntervalModel(nn.Module):
    quantiles = DEFAULT_QUANTILES

    def __init__(self, horizon):
        super().__init__()
        self.horizon = horizon
        self.seen_channels = []

    def forward(self, x):
        self.seen_channels.append(x.shape[-1])
        center = x.mean(1)[:, None, :, None].expand(-1, self.horizon, -1, 7)
        return center + x.new_tensor([-3., -2., -1., 0., 1., 2., 3.])


class ReviewerExtensionMetricsTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def bundle(self, channels=5):
        x = torch.randn(7, 32, channels)
        y = torch.randn(7, 8, channels) * 2
        loader = DataLoader(TensorDataset(x, y), batch_size=3, shuffle=False)
        rng = np.random.default_rng(4)
        scale = np.geomspace(.2, 30, channels)
        training = rng.normal(size=(30, channels)) * scale + np.arange(channels) * 11
        return SimpleNamespace(scaler=StandardScaler().fit(training), test_loader=loader, n_vars=channels)

    def test_metrics_artifacts_and_global_scaler_indices(self):
        bundle = self.bundle()
        model = FixedIntervalModel(8)
        with tempfile.TemporaryDirectory() as directory:
            full_run = Path(directory) / 'full'
            chunk_run = Path(directory) / 'chunk'
            full = evaluate(model, bundle.test_loader, 'cpu', bundle, full_run)
            model.seen_channels.clear()
            chunked = evaluate_extended(model, bundle.test_loader, 'cpu', bundle, chunk_run, chunk_size=2)
            self.assertEqual(set(full), set(chunked))
            for key in full:
                self.assertAlmostEqual(full[key], chunked[key], delta=1e-7, msg=key)
            self.assertEqual(model.seen_channels, [2, 2, 1] * 3)
            # Raw widths require full-dataset scaler IDs, including the last chunk.
            self.assertAlmostEqual(chunked['MPIW90'], 6 * bundle.scaler.scale_.mean(), delta=1e-7)
            self.assertAlmostEqual(
                chunked['PINAW90'],
                np.mean(6 * bundle.scaler.scale_ / bundle.scaler.data_range_), delta=1e-7,
            )
            for key in ['coverage', 'quantiles', 'count_per_variable']:
                with np.load(full_run / 'quantile_calibration.npz') as a, np.load(chunk_run / 'quantile_calibration.npz') as b:
                    np.testing.assert_array_equal(a[key], b[key])
            pd.testing.assert_frame_equal(pd.read_csv(full_run / 'horizon_metrics.csv'), pd.read_csv(chunk_run / 'horizon_metrics.csv'))
            self.assertTrue((chunk_run / 'metrics.json').is_file())

    def test_actual_hadt_and_boundary_match_full_population(self):
        bundle = self.bundle(channels=3)
        model = HADTNQ(seq_len=32, pred_len=8, patch_len=8, stride=4,
                       d_model=16, n_heads=2, e_layers=2, d_ff=32, dropout=0,
                       n_points=4, encoder_kind='mlp', median_skip='linear').eval()
        nn.init.normal_(model.decoder.offset_projection.weight, std=.2)
        nn.init.normal_(model.skip_projection.weight, std=.05)
        with tempfile.TemporaryDirectory() as directory:
            full_run = Path(directory) / 'full'
            chunk_run = Path(directory) / 'chunk'
            full = evaluate(model, bundle.test_loader, 'cpu', bundle, full_run)
            chunked = evaluate_extended(model, bundle.test_loader, 'cpu', bundle, chunk_run, chunk_size=2)
            for key in full:
                self.assertAlmostEqual(full[key], chunked[key], delta=1e-7, msg=key)
            reference = attention_diagnostics(model, bundle, 'cpu', full_run)
            result = boundary_diagnostics_extended(model, bundle, 'cpu', chunk_run, chunk_size=2)
            for key, expected in reference.items():
                if isinstance(expected, float):
                    self.assertAlmostEqual(expected, result[key], delta=1e-7, msg=key)
            self.assertEqual(result['sample_indices'], [0, 3, 6])
            self.assertIn('All 3 variables', result['population'])
            self.assertTrue((chunk_run / 'attention_diagnostics.json').is_file())
            self.assertFalse((chunk_run / 'attention_diagnostics.npz').exists())

    def test_invalid_empty_and_nonfinite_input_fail(self):
        bundle = self.bundle()
        model = FixedIntervalModel(8)
        for chunk_size in [0, -1, True, 1.5]:
            with self.assertRaises(ValueError):
                evaluate_extended(model, bundle.test_loader, 'cpu', bundle, chunk_size=chunk_size)
        with self.assertRaises(ValueError):
            evaluate_extended(model, [], 'cpu', bundle)
        x, y = next(iter(bundle.test_loader))
        y[0, 0, -1] = float('nan')
        with self.assertRaisesRegex(RuntimeError, 'Non-finite evaluation target'):
            evaluate_extended(model, [(x, y)], 'cpu', bundle, chunk_size=2)

    def test_nonfinite_prediction_is_rejected(self):
        class InvalidModel(FixedIntervalModel):
            def forward(self, x):
                return super().forward(x) * float('nan')

        bundle = self.bundle()
        with self.assertRaisesRegex(RuntimeError, 'Non-finite review prediction'):
            evaluate_extended(InvalidModel(8), bundle.test_loader, 'cpu', bundle, chunk_size=2)


if __name__ == '__main__':
    unittest.main()
