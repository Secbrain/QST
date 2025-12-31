from __future__ import annotations
from dataclasses import dataclass
from typing import Dict
import numpy as np

from .base import Policy, coverage_penalty
from ..counts import MeasurementData, Setting
from ..measurement import bit_to_eigenvalue

def beta_variance(alpha: float, beta: float) -> float:
    return (alpha * beta) / (((alpha + beta) ** 2) * (alpha + beta + 1.0))

def pauli_setting_eigenvalue(setting: Setting, outcome: tuple[int, ...]) -> int:
    lam = 1
    for b in outcome:
        lam *= bit_to_eigenvalue(b)
    return lam

@dataclass(frozen=True)
class BayesianPolicy(Policy):
    name: str = "Bayesian"

    def raw_weights(self, rho_hat: np.ndarray, data: MeasurementData, r: int) -> Dict[Setting, float]:
        out: Dict[Setting, float] = {}
        for s in data.settings:
            ms = data.shots[s]
            if ms <= 0:
                # Beta(1,1) prior
                var = beta_variance(1.0, 1.0)
            else:
                n_plus = 0
                for b, cnt in data.counts[s].items():
                    if pauli_setting_eigenvalue(s, b) == +1:
                        n_plus += cnt
                n_minus = ms - n_plus
                alpha = 1.0 + n_plus
                beta = 1.0 + n_minus
                var = beta_variance(alpha, beta)
            out[s] = float(var) * coverage_penalty(ms)
        return out
