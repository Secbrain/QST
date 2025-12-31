from __future__ import annotations
from dataclasses import dataclass
from typing import Dict
import numpy as np
from .base import Policy, predicted_mu, coverage_penalty
from ..counts import MeasurementData, Setting

@dataclass(frozen=True)
class VariancePolicy(Policy):
    name: str = "VarianceMax"

    def raw_weights(self, rho_hat: np.ndarray, data: MeasurementData, r: int) -> Dict[Setting, float]:
        out: Dict[Setting, float] = {}
        for s in data.settings:
            mu = predicted_mu(s, rho_hat)
            p_plus = (1.0 + mu) / 2.0
            var = p_plus * (1.0 - p_plus)
            out[s] = float(var) * coverage_penalty(data.shots[s])
        return out
