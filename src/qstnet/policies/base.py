from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple, Protocol, Optional
import numpy as np

from ..counts import MeasurementData, Setting
from ..pauli import pauli_from_string
from ..utils import largest_remainder_allocation

@dataclass(frozen=True)
class ExplorationSchedule:
    eps0: float = 0.25
    eps_min: float = 0.02

    def eps(self, r: int) -> float:
        r = max(1, int(r))
        return max(self.eps_min, self.eps0 / np.sqrt(r))

@dataclass(frozen=True)
class TemperatureSchedule:
    T0: float = 0.6
    T_min: float = 0.3

    def T(self, r: int) -> float:
        r = max(1, int(r))
        return max(self.T_min, self.T0 / np.sqrt(r))

def coverage_penalty(m_s: int) -> float:
    return 1.0 / np.sqrt(1.0 + float(m_s))

class Policy(Protocol):
    name: str
    def raw_weights(self, rho_hat: np.ndarray, data: MeasurementData, r: int) -> Dict[Setting, float]:
        ...

@dataclass
class PolicyRunner:
    policy: Policy
    explore: ExplorationSchedule = ExplorationSchedule()
    temp: TemperatureSchedule = TemperatureSchedule()

    def weights(self, rho_hat: np.ndarray, data: MeasurementData, r: int) -> Dict[Setting, float]:
        raw = self.policy.raw_weights(rho_hat, data, r)
        # normalize
        keys = list(raw.keys())
        w = np.array([max(0.0, float(raw[k])) for k in keys], dtype=float)
        if w.sum() <= 0:
            w[:] = 1.0
        w = w / w.sum()
        # annealed exploration: mix with uniform
        eps = self.explore.eps(r)
        w = (1.0 - eps) * w + eps * (1.0 / len(keys))
        return {k: float(v) for k, v in zip(keys, w)}

    def allocate(self, rho_hat: np.ndarray, data: MeasurementData, r: int, batch_size: int) -> Dict[Setting, int]:
        w = self.weights(rho_hat, data, r)
        return largest_remainder_allocation(w, budget=batch_size)

def predicted_mu(setting: Setting, rho_hat: np.ndarray) -> float:
    P = pauli_from_string(setting)
    return float(np.real_if_close(np.trace(P @ rho_hat)))
