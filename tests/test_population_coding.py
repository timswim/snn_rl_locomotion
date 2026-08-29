"""Smoke-тесты популяционного кодирования SNN (PopSAN): shapes, forward, mu_trace."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import tests._bootstrap  # noqa: F401,E402 — настройка sys.path

from rl.models import PopulationDecoder, PopulationLIFEncoder, SnnActorCritic  # noqa: E402


class TestPopulationCoding(unittest.TestCase):
    """Минимальные проверки encoder/decoder и SnnActorCritic с pop-out."""

    def setUp(self):
        torch.manual_seed(0)
        self.B = 4
        self.obs_dim = 12
        self.act_dim = 6
        self.T = 8
        self.in_pop = 10
        self.out_pop = 8
        self.hidden = [32, 32]
        self.obs = torch.randn(self.B, self.obs_dim)

    def test_encoder_shapes(self):
        enc = PopulationLIFEncoder(self.obs_dim, self.T, self.in_pop)
        spikes = enc(self.obs)
        self.assertEqual(spikes.shape, (self.T, self.B, self.obs_dim * self.in_pop))

    def test_encoder_deterministic(self):
        """Повторный encode на том же obs даёт тот же тензор (PPO replay)."""
        enc = PopulationLIFEncoder(self.obs_dim, self.T, self.in_pop)
        a = enc(self.obs)
        b = enc(self.obs)
        self.assertTrue(torch.equal(a, b))
        # все микрошаги — одна и та же rate-карта
        self.assertTrue(torch.equal(a[0], a[-1]))

    def test_encoder_rbf_trainable(self):
        """Детерминированный rate-код пропускает градиент в mean/std."""
        enc = PopulationLIFEncoder(self.obs_dim, self.T, self.in_pop)
        out = enc(self.obs)
        out.sum().backward()
        self.assertIsNotNone(enc.mean.grad)
        self.assertIsNotNone(enc.std.grad)

    def test_decoder_shapes(self):
        dec = PopulationDecoder(self.act_dim, self.out_pop)
        rates = torch.rand(self.B, self.act_dim * self.out_pop)
        mu = dec(rates)
        self.assertEqual(mu.shape, (self.B, self.act_dim))

    def test_snn_pop_out_forward(self):
        model = SnnActorCritic(
            self.obs_dim,
            self.act_dim,
            self.hidden,
            T=self.T,
            in_pop_size=self.in_pop,
            out_pop_size=self.out_pop,
        )
        dist, value, _, _ = model(self.obs)
        self.assertEqual(dist.mean.shape, (self.B, self.act_dim))
        self.assertEqual(dist.stddev.shape, (self.B, self.act_dim))
        self.assertEqual(value.shape, (self.B, 1))

    def test_snn_legacy_out_pop_zero(self):
        model = SnnActorCritic(
            self.obs_dim,
            self.act_dim,
            self.hidden,
            T=self.T,
            in_pop_size=0,
            out_pop_size=0,
        )
        dist, value, _, _ = model(self.obs)
        self.assertEqual(dist.mean.shape, (self.B, self.act_dim))
        self.assertEqual(value.shape, (self.B, 1))

    def test_mu_trace_invariant(self):
        model = SnnActorCritic(
            self.obs_dim,
            self.act_dim,
            self.hidden,
            T=self.T,
            in_pop_size=self.in_pop,
            out_pop_size=self.out_pop,
        )
        dist, _, _, _, mu_trace = model(self.obs, return_mu_trace=True)
        self.assertEqual(mu_trace.shape, (self.T, self.B, self.act_dim))
        self.assertTrue(
            torch.allclose(mu_trace[-1], dist.mean, atol=1e-6),
            msg="mu_trace[-1] must equal dist.mean (policy command before sampling)",
        )

    def test_sampled_action_shape(self):
        """Сэмпл из Normal — тот же контракт, что и у LI-readout (команда на приводы)."""
        model = SnnActorCritic(
            self.obs_dim,
            self.act_dim,
            self.hidden,
            T=self.T,
            in_pop_size=self.in_pop,
            out_pop_size=self.out_pop,
        )
        dist, _, _, _ = model(self.obs)
        action = dist.sample()
        self.assertEqual(action.shape, (self.B, self.act_dim))
        log_prob = dist.log_prob(action).sum(dim=-1)
        self.assertEqual(log_prob.shape, (self.B,))


if __name__ == "__main__":
    unittest.main()
