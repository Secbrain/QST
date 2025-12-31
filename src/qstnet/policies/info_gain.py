from __future__ import annotations
from dataclasses import dataclass
from typing import Dict
import numpy as np
from .base import Policy, predicted_mu, coverage_penalty, TemperatureSchedule
from ..counts import MeasurementData, Setting

def binary_entropy(p: float) -> float:
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))

@dataclass(frozen=True)
class InfoGainPolicy(Policy):
    name: str = "InfoGain"
    temp: TemperatureSchedule = TemperatureSchedule()

    def raw_weights(self, rho_hat: np.ndarray, data: MeasurementData, r: int) -> Dict[Setting, float]:
        T = self.temp.T(r)
        out: Dict[Setting, float] = {}
        for s in data.settings:
            mu = predicted_mu(s, rho_hat)
            p_plus = (1.0 + mu) / 2.0
            H = binary_entropy(p_plus)
            out[s] = float(np.exp(H / T)) * coverage_penalty(data.shots[s])
        return out
