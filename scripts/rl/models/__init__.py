"""Модели актор-критик: ANN, SNN и гибрид. Единый контракт ``forward``."""

from .ann import ActorCritic as AnnActorCritic
from .ann import build_mlp
from .hybrid import ActorCritic as HybridActorCritic
from .obs_encode import (
    ObsScaler,
    SignedConstantCurrentLIFEncoder,
    build_obs_scale,
    build_obs_scale_from_manager,
    parse_obs_scale_cfg,
)
from .population import PopulationDecoder, PopulationLIFEncoder
from .snn import ActorCritic as SnnActorCritic
from .snn import build_snn_sequential

__all__ = [
    "AnnActorCritic",
    "SnnActorCritic",
    "HybridActorCritic",
    "ObsScaler",
    "SignedConstantCurrentLIFEncoder",
    "PopulationDecoder",
    "PopulationLIFEncoder",
    "build_obs_scale",
    "build_obs_scale_from_manager",
    "parse_obs_scale_cfg",
    "build_mlp",
    "build_snn_sequential",
]
