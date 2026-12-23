"""Comprueba que congelar incluye buffers y que la cabeza aprende sin tocar encoder."""

import unittest
import torch
from video_recommender.transfer import state_digest


class TransferTests(unittest.TestCase):
    """Congelación del extractor y entrenamiento de la cabeza."""

    def test_digest_detects_batchnorm_buffer_mutation(self):
        """La huella detecta cambios en los buffers de BatchNorm."""
        encoder = torch.nn.BatchNorm1d(4).eval().requires_grad_(False)
        before = state_digest(encoder)
        encoder.running_mean[0] = 1
        self.assertNotEqual(before, state_digest(encoder))

    def test_only_head_changes_when_encoder_eval_and_frozen(self):
        """Con el extractor congelado y en eval, sólo cambia la cabeza."""
        torch.manual_seed(42)
        encoder = (
            torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4))
            .eval()
            .requires_grad_(False)
        )
        head = torch.nn.Linear(4, 2)
        opt = torch.optim.Adam(head.parameters(), lr=0.01)
        before = state_digest(encoder)
        original = state_digest(head)
        with torch.no_grad():
            x = encoder(torch.randn(8, 3))
        loss = torch.nn.functional.cross_entropy(head(x), torch.tensor([0, 1] * 4))
        loss.backward()
        opt.step()
        self.assertEqual(before, state_digest(encoder))
        self.assertNotEqual(original, state_digest(head))
        self.assertTrue(all(p.grad is None for p in encoder.parameters()))


if __name__ == "__main__":
    unittest.main()
