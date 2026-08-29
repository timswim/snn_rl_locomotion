"""Гибрид: SNN-актор + ANN-критик."""

import torch
import torch.nn as nn
from torch.distributions import Normal

from .ann import build_mlp
from .obs_encode import ObsScaler, SignedConstantCurrentLIFEncoder
from .population import (
    PopulationDecoder,
    PopulationLIFEncoder,
    build_snn_sequential_pop_out,
)
from .snn import (
    aggregate_spike_activity_over_T,
    build_snn_sequential,
    forward_sequential_state_with_lif_spikes,
    make_lif_params,
)


class ActorCritic(nn.Module):
    """SNN-актор и ANN-критик. ``forward`` возвращает состояние только актора."""

    def __init__(
        self,
        num_inputs,
        num_outputs,
        hidden_sizes,
        T=16,
        alpha=1.0,
        std=0.0,
        lif_v_th=0.4,
        dt=0.01,
        in_pop_size=0,
        out_pop_size=0,
        obs_scale=None,
        obs_clip=1.0,
    ):
        """
        Параметры:
            num_inputs, num_outputs: размерности наблюдения и действия.
            hidden_sizes: размеры скрытых слоёв актора и критика.
            T: число микрошагов SNN на один шаг среды.
            alpha: параметр суррогратного градиента LIF (triangle).
            std: начальное значение ``log_std`` политики.
            lif_v_th: порог спайка LIF.
            dt: шаг интегрирования Norse.
            in_pop_size: размер входной популяции на компоненту наблюдения;
                ``0`` — ``SignedConstantCurrentLIFEncoder``; ``>0`` —
                ``PopulationLIFEncoder``. Перед энкодером актора —
                ``ObsScaler``. ANN-критик получает сырое наблюдение.
            out_pop_size: размер выходной популяции на компоненту действия;
                ``0`` — ``LILinearCell`` + last-timestep; ``>0`` — спайковый
                LIF-выход актора и ``PopulationDecoder`` по rate за ``T``.
                ANN-критик популяцией не кодируется.
            obs_scale: per-dim делители (из observation manager); ``None`` → единицы.
            obs_clip: clip после scale (по умолчанию ``[-1, 1]``).
        """
        super().__init__()
        self.log_std = nn.Parameter(torch.ones(1, num_outputs) * std)
        self.lif_params = make_lif_params(alpha, lif_v_th)
        self.dt = dt
        self.T = T
        self.alpha = alpha
        self.in_pop_size = in_pop_size
        self.out_pop_size = out_pop_size
        self.obs_scaler = ObsScaler(num_inputs, scale=obs_scale, clip=obs_clip)

        if in_pop_size > 0:
            self.encoder = PopulationLIFEncoder(
                num_inputs, T, in_pop_size, dt=self.dt
            )
            enc_features = num_inputs * in_pop_size
        else:
            self.encoder = SignedConstantCurrentLIFEncoder(
                T, p=self.lif_params, dt=self.dt
            )
            enc_features = num_inputs * 2
        self.constant_current_encoder = self.encoder

        self.critic = build_mlp(num_inputs, hidden_sizes, 1)
        if out_pop_size > 0:
            self.actor = build_snn_sequential_pop_out(
                enc_features,
                hidden_sizes,
                num_outputs,
                out_pop_size,
                self.lif_params,
                self.dt,
            )
            self.actor_decoder = PopulationDecoder(num_outputs, out_pop_size)
        else:
            self.actor = build_snn_sequential(
                enc_features, hidden_sizes, num_outputs, self.lif_params, self.dt
            )
            self.actor_decoder = None

    def forward(
        self,
        x,
        actor_state=None,
        critic_state=None,
        return_mu_trace=False,
        return_spike_activity=False,
        **kwargs,
    ):
        """
        Прямой проход: критик по сырому наблюдению, актор по scaled obs и
        T микрошагам SNN.

        При ``out_pop_size > 0`` mean политики — ``PopulationDecoder`` от
        средней частоты выходной популяции за всё ``T``. ``mu_trace[t]`` —
        decode частичной суммы с знаменателем ``T``; инвариант:
        ``mu_trace[-1]`` совпадает с ``mu`` (команда mean → сэмпл на приводы).
        Логируются только декодированные команды (после ``tanh``), не сырые rates.

        Возвращает:
            dist, value, actor_state, critic_state — critic_state всегда None;
            и опционально mu_trace / spike_activity, если запрошены адаптером.
        """
        value = self.critic(x)
        x_enc = self.encoder(self.obs_scaler(x))
        mu_trace = [] if return_mu_trace else None
        actor_spikes_per_t = [] if return_spike_activity else None
        actor_spike_sum = 0
        mu = None

        for t in range(self.T):
            x_t = x_enc[t, :, :]
            if return_spike_activity:
                mu_t, actor_state, actor_spikes = (
                    forward_sequential_state_with_lif_spikes(
                        self.actor, x_t, actor_state
                    )
                )
                # только скрытые LIF; выходная популяция не в spike activity
                if self.out_pop_size > 0:
                    actor_spikes_per_t.append(actor_spikes[:-1])
                else:
                    actor_spikes_per_t.append(actor_spikes)
            else:
                mu_t, actor_state = self.actor(x_t, actor_state)

            if self.out_pop_size > 0:
                actor_spike_sum = actor_spike_sum + mu_t
                if return_mu_trace:
                    mu_trace.append(
                        self.actor_decoder(actor_spike_sum / self.T)
                    )
            else:
                mu = torch.tanh(mu_t)
                if return_mu_trace:
                    mu_trace.append(mu)

        if self.out_pop_size > 0:
            mu = self.actor_decoder(actor_spike_sum / self.T)

        std = self.log_std.exp().expand_as(mu)
        dist = Normal(mu, std)
        extras = []
        if return_mu_trace:
            extras.append(torch.stack(mu_trace, dim=0))
        if return_spike_activity:
            extras.append(aggregate_spike_activity_over_T(actor_spikes_per_t))
        if extras:
            return (dist, value, actor_state, None, *extras)
        return dist, value, actor_state, None
