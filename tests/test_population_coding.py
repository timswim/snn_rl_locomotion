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

from rl.models import (  # noqa: E402
    ObsScaler,
    PopulationDecoder,
    PopulationLIFEncoder,
    SignedConstantCurrentLIFEncoder,
    SnnActorCritic,
    build_obs_scale,
    parse_obs_scale_cfg,
)
from rl.models.snn import make_lif_params  # noqa: E402


class TestObsScaler(unittest.TestCase):
    """Фиксированный per-term scale + clip из имён термов."""

    def test_build_obs_scale_by_terms(self):
        names = ["base_lin_vel", "joint_vel_rel", "last_action"]
        dims = [(3,), (12,), (12,)]
        scale = build_obs_scale(
            names,
            dims,
            term_scales={"base_lin_vel": 1.0, "joint_vel_rel": 21.0},
            default=1.0,
        )
        self.assertEqual(scale.numel(), 27)
        self.assertTrue(torch.allclose(scale[:3], torch.ones(3)))
        self.assertTrue(torch.allclose(scale[3:15], torch.full((12,), 21.0)))
        self.assertTrue(torch.allclose(scale[15:], torch.ones(12)))

    def test_clip_and_scale(self):
        scale = build_obs_scale(
            ["a", "b"],
            [(2,), (2,)],
            term_scales={"a": 1.0, "b": 21.0},
        )
        scaler = ObsScaler(4, scale=scale, clip=1.0)
        obs = torch.tensor([[-1.5, 0.5, 42.0, 0.0]])
        out = scaler(obs)
        self.assertTrue(torch.all(out >= -1.0) and torch.all(out <= 1.0))
        self.assertAlmostEqual(out[0, 0].item(), -1.0)
        self.assertAlmostEqual(out[0, 2].item(), 1.0)

    def test_default_ones_when_scale_none(self):
        scaler = ObsScaler(12)
        obs = torch.full((1, 12), 2.0)
        out = scaler(obs)
        self.assertTrue(torch.allclose(out, torch.ones(1, 12)))

    def test_parse_obs_scale_cfg(self):
        terms, default, clip = parse_obs_scale_cfg(
            {"clip": 1.0, "default": 2.0, "terms": {"joint_vel_rel": 21}}
        )
        self.assertEqual(terms["joint_vel_rel"], 21.0)
        self.assertEqual(default, 2.0)
        self.assertEqual(clip, 1.0)
        terms, default, clip = parse_obs_scale_cfg(None)
        self.assertEqual(terms, {})
        self.assertEqual(default, 1.0)


class TestSignedConstantCurrentLIFEncoder(unittest.TestCase):
    """Signed-split: отрицательные компоненты тоже дают ток."""

    def test_shapes_and_negative_activity(self):
        T, B, N = 5, 3, 4
        enc = SignedConstantCurrentLIFEncoder(T, p=make_lif_params(0.5, 0.4), dt=0.01)
        x = torch.tensor([[0.8, -0.9, 0.0, 0.3]]).expand(B, -1)
        spikes = enc(x)
        self.assertEqual(spikes.shape, (T, B, 2 * N))
        # pos channel 0 (0.8) и neg channel for dim1 (0.9) должны спайкать
        self.assertTrue((spikes[:, :, 0] > 0).any())
        self.assertTrue((spikes[:, :, N + 1] > 0).any())
        # neg channel for dim0 (relu(-0.8)=0) — тишина
        self.assertTrue(torch.all(spikes[:, :, N] == 0))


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
        self.assertIsInstance(model.encoder, SignedConstantCurrentLIFEncoder)
        dist, value, _, _ = model(self.obs)
        self.assertEqual(dist.mean.shape, (self.B, self.act_dim))
        self.assertEqual(value.shape, (self.B, 1))

    def test_snn_with_explicit_obs_scale(self):
        scale = build_obs_scale(
            ["x", "y"],
            [(6,), (6,)],
            term_scales={"y": 2.0},
            default=1.0,
        )
        model = SnnActorCritic(
            self.obs_dim,
            self.act_dim,
            self.hidden,
            T=4,
            in_pop_size=0,
            out_pop_size=0,
            obs_scale=scale,
            obs_clip=1.0,
        )
        self.assertTrue(torch.allclose(model.obs_scaler.scale[6:], torch.full((6,), 2.0)))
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
