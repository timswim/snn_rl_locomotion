"""Популяционное кодирование/декодирование (PopSAN): RBF encoder и rate-decoder."""

import torch
import torch.nn as nn
from norse.torch.module.lif import LIFCell
from norse.torch.module.sequential import SequentialState


class PopulationDecoder(nn.Module):
    """
    Декодер выходной популяции: firing rates → непрерывное действие.

    Для каждой компоненты действия обучаемые веса ``Conv1d`` (groups=act_dim)
    реализуют рецептивные поля выхода; затем ``tanh``.
    """

    def __init__(self, act_dim, pop_dim):
        """
        Параметры:
            act_dim: размерность действия (число выходных популяций).
            pop_dim: число нейронов в одной выходной популяции.
        """
        super().__init__()
        self.act_dim = act_dim
        self.pop_dim = pop_dim
        self.decoder = nn.Conv1d(act_dim, act_dim, kernel_size=pop_dim, groups=act_dim)

    def forward(self, pop_act):
        """
        Параметры:
            pop_act: firing rates формы ``(B, act_dim * pop_dim)``.

        Возвращает:
            ``(B, act_dim)`` — декодированное действие после ``tanh``.
        """
        pop_act = pop_act.view(-1, self.act_dim, self.pop_dim)
        return torch.tanh(self.decoder(pop_act).view(-1, self.act_dim))


class PopulationLIFEncoder(nn.Module):
    """
    Входной популяционный энкодер: RBF с обучаемыми ``μ, σ`` + детерминированный
    rate-код по времени (как deterministic encoding в PopSAN+PPO).

    Для каждой компоненты наблюдения строится популяция с гауссовыми рецептивными
    полями; амплитуда ``ae`` масштабируется в ожидаемую per-step активность
    ``dt * f_max * ae`` и повторяется на каждом из ``seq_length`` микрошагов.
    Без Poisson: повторный ``forward`` на том же ``obs`` даёт тот же тензор —
    совместимо с PPO replay. API как у ``ConstantCurrentLIFEncoder``:
    ``(B, N) → (T, B, N * pop_size)``.
    """

    def __init__(
        self,
        obs_dim,
        seq_length,
        pop_size,
        mean_range=(-1.0, 1.0),
        std_init=0.2,
        f_max=100.0,
        dt=0.01,
    ):
        """
        Параметры:
            obs_dim: размерность наблюдения.
            seq_length: число микрошагов ``T``.
            pop_size: размер популяции на одну компоненту наблюдения.
            mean_range: ``(low, high)`` — начальный диапазон ``μ`` (linspace).
            std_init: начальное значение ``σ`` для всех нейронов популяции.
            f_max: масштаб частоты (Гц); с ``dt`` задаёт per-step rate ``dt*f_max*ae``.
            dt: шаг интегрирования (должен совпадать с ``dt`` модели).
        """
        super().__init__()
        self.obs_dim = obs_dim
        self.seq_length = seq_length
        self.pop_size = pop_size
        self.f_max = f_max
        self.dt = dt

        means = torch.linspace(mean_range[0], mean_range[1], pop_size)
        # (1, obs_dim, pop_size) — как в официальном PopSAN
        self.mean = nn.Parameter(
            means.view(1, 1, pop_size).expand(1, obs_dim, pop_size).contiguous()
        )
        self.std = nn.Parameter(torch.full((1, obs_dim, pop_size), float(std_init)))

    def forward(self, obs):
        """
        Параметры:
            obs: наблюдения ``(B, obs_dim)``.

        Возвращает:
            детерминированный rate-код ``(T, B, obs_dim * pop_size)``.
        """
        # (B, N, 1) vs (1, N, P) → AE (B, N, P)
        x = obs.view(-1, self.obs_dim, 1)
        ae = torch.exp(-0.5 * ((x - self.mean) / self.std).pow(2))
        ae = ae.reshape(ae.shape[0], -1)  # (B, N*P)
        # E[poisson spike] = dt * f_max * ae при прежнем poisson_encode
        rate = (self.dt * self.f_max * ae).clamp(max=1.0)
        return rate.unsqueeze(0).expand(self.seq_length, -1, -1).contiguous()


def build_snn_sequential_pop_out(
    input_size, hidden_sizes, output_size, out_pop_size, lif_params, dt
):
    """
    SequentialState с Linear–LIF блоками и спайковым популяционным выходом.

    В отличие от ``build_snn_sequential``, последний слой — ``Linear → LIFCell``
    размера ``output_size * out_pop_size`` (без ``LILinearCell``). Rate-decode
    выполняется снаружи через ``PopulationDecoder``.
    """
    layers_list = []
    in_size = input_size
    for h in hidden_sizes:
        layers_list.append(nn.Linear(in_size, h))
        layers_list.append(LIFCell(p=lif_params, dt=dt))
        in_size = h
    layers_list.append(nn.Linear(in_size, output_size * out_pop_size))
    layers_list.append(LIFCell(p=lif_params, dt=dt))
    return SequentialState(*layers_list)
