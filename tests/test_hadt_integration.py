"""The final model must construct MLPs directly and preserve correction semantics."""
import unittest
import torch
from torch import nn
from models.hadt_nq import HADTNQ
from models.hadt_detail import DetailHADTNQ
from layers.hadt_nq.encoder import ResidualMLPEncoder


class IntegratedHADTTests(unittest.TestCase):
    def test_mlp_correction_and_compatibility_entry(self):
        torch.set_num_threads(2)
        params = dict(seq_len=32, pred_len=8, patch_len=8, stride=4,
                      d_model=16, n_heads=2, e_layers=2, d_ff=32,
                      dropout=0, encoder_kind='mlp', median_skip='linear')
        model = HADTNQ(**params).eval()
        self.assertIsInstance(model.encoder, ResidualMLPEncoder)
        self.assertFalse(any(isinstance(m, nn.MultiheadAttention) for m in model.encoder.modules()))
        # Nonzero weights exercise the correction, unlike its zero initialization.
        nn.init.normal_(model.skip_projection.weight, std=.01)
        legacy_entry = DetailHADTNQ(**params).eval()
        legacy_entry.load_state_dict(model.state_dict(), strict=True)
        x = torch.randn(2, 32, 3)
        actual, aux = model(x, return_aux=True)
        torch.testing.assert_close(actual, legacy_entry(x))
        norm, _, std = model.revin.normalize(x)
        correction = model.skip_projection(norm.transpose(1, 2).reshape(6, 32))
        correction = .5 * model.skip_gate.tanh() * correction.reshape(2, 3, 8).permute(0, 2, 1) * std
        torch.testing.assert_close(aux['median_skip'], correction)
        projection = model.skip_projection
        model.skip_projection = None
        baseline = model(x)
        model.skip_projection = projection
        torch.testing.assert_close(actual, baseline + correction.unsqueeze(-1))
        self.assertTrue((actual[..., 1:] >= actual[..., :-1]).all())
        actual.square().mean().backward()
        self.assertGreater(model.skip_projection.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.encoder[0].net[0].weight.grad.abs().sum().item(), 0)
