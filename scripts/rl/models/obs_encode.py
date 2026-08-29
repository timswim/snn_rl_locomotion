"""Предобработка наблюдений для SNN-энкодеров: per-term scale и signed current."""

from __future__ import annotations

from typing import Mapping, Sequence

import torch
import torch.nn as nn
from norse.torch.module.encode import ConstantCurrentLIFEncoder


def build_obs_scale(
    term_names: Sequence[str],
    term_dims: Sequence[tuple[int, ...]],
    term_scales: Mapping[str, float] | None = None,
    default: float = 1.0,
    dtype=torch.float32,
    device=None,
) -> torch.Tensor:
    """
    Склеивает per-term scale в один вектор длины ``sum(prod(dim))``.

    Порядок и размеры — как у concatenated policy obs в Isaac Lab
    (``active_terms`` / ``group_obs_term_dim``). Неизвестный терм → ``default``.
    """
    if len(term_names) != len(term_dims):
        raise ValueError(
            "term_names (%d) и term_dims (%d) разной длины"
            % (len(term_names), len(term_dims))
        )
    scales = term_scales or {}
    parts = []
    for name, dim in zip(term_names, term_dims):
        n = 1
        for d in dim:
            n *= int(d)
        value = float(scales.get(name, default))
        if value <= 0.0:
            raise ValueError("obs_scale для %r должен быть > 0, получено %s" % (name, value))
        parts.append(torch.full((n,), value, dtype=dtype, device=device))
    if not parts:
        return torch.empty(0, dtype=dtype, device=device)
    return torch.cat(parts, dim=0)


def build_obs_scale_from_manager(
    observation_manager,
    group: str = "policy",
    term_scales: Mapping[str, float] | None = None,
    default: float = 1.0,
    dtype=torch.float32,
    device=None,
) -> torch.Tensor:
    """
    Строит scale-вектор из Isaac Lab ``ObservationManager``.

    Параметры:
        observation_manager: ``envs.unwrapped.observation_manager``.
        group: группа наблюдений (обычно ``policy``).
        term_scales: ``{term_name: scale}`` из Hydra.
        default: scale для термов, которых нет в ``term_scales``.
    """
    if group not in observation_manager.active_terms:
        raise KeyError(
            "Группа наблюдений %r отсутствует. Доступны: %s"
            % (group, sorted(observation_manager.active_terms.keys()))
        )
    term_names = observation_manager.active_terms[group]
    term_dims = observation_manager.group_obs_term_dim[group]
    return build_obs_scale(
        term_names,
        term_dims,
        term_scales=term_scales,
        default=default,
        dtype=dtype,
        device=device,
    )


def parse_obs_scale_cfg(cfg) -> tuple[dict[str, float], float, float]:
    """
    Разбирает Hydra ``obs_scale`` в ``(terms, default, clip)``.

    ``cfg is None`` → пустые terms, default=1, clip=1.
    """
    if cfg is None:
        return {}, 1.0, 1.0
    if not isinstance(cfg, Mapping):
        raise TypeError("obs_scale должен быть dict/None, получено: %r" % type(cfg))
    raw_terms = cfg.get("terms") or {}
    if not isinstance(raw_terms, Mapping):
        raise TypeError("obs_scale.terms должен быть dict, получено: %r" % type(raw_terms))
    terms = {str(k): float(v) for k, v in raw_terms.items()}
    default = float(cfg.get("default", 1.0))
    clip = float(cfg.get("clip", 1.0))
    return terms, default, clip


class ObsScaler(nn.Module):
    """
    Фиксированный per-dim scale + clip в ``[-clip, clip]``.

    ``scale`` задаётся снаружи (из observation manager + Hydra terms).
    Если ``scale is None`` — единицы длины ``obs_dim`` (тесты / fallback).
    """

    def __init__(self, obs_dim, scale=None, clip=1.0):
        """
        Параметры:
            obs_dim: размерность наблюдения.
            scale: тензор/список длины ``obs_dim``; иначе единицы.
            clip: абсолютный предел после деления.
        """
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.clip = float(clip)
        if scale is None:
            scale_t = torch.ones(self.obs_dim)
        else:
            scale_t = torch.as_tensor(scale, dtype=torch.float32).reshape(-1)
            if scale_t.numel() != self.obs_dim:
                raise ValueError(
                    "obs scale length %d != obs_dim %d"
                    % (scale_t.numel(), self.obs_dim)
                )
            if torch.any(scale_t <= 0):
                raise ValueError("все элементы obs scale должны быть > 0")
        self.register_buffer("scale", scale_t, persistent=False)

    def forward(self, obs):
        """
        Параметры:
            obs: ``(B, obs_dim)`` сырые наблюдения.

        Возвращает:
            ``(B, obs_dim)`` в ``[-clip, clip]``.
        """
        return (obs / self.scale).clamp(-self.clip, self.clip)


class SignedConstantCurrentLIFEncoder(nn.Module):
    """
    Signed-split + ``ConstantCurrentLIFEncoder``.

    Каждая компонента ``x`` → ``(relu(x), relu(-x))``, затем ток в LIF.
    Ожидает вход уже в районе ``[-1, 1]`` (после ``ObsScaler``).
    ``(B, N) → (T, B, 2N)``.
    """

    def __init__(self, seq_length, p, dt=0.01):
        """
        Параметры:
            seq_length: число микрошагов ``T``.
            p: ``LIFParameters`` для энкодера.
            dt: шаг интегрирования Norse.
        """
        super().__init__()
        self.seq_length = seq_length
        self.encoder = ConstantCurrentLIFEncoder(seq_length, p=p, dt=dt)

    def forward(self, x):
        """
        Параметры:
            x: наблюдения ``(B, N)``, желательно после scale/clip.

        Возвращает:
            спайки ``(T, B, 2N)``.
        """
        currents = torch.cat([torch.relu(x), torch.relu(-x)], dim=-1)
        return self.encoder(currents)
