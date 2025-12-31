from __future__ import annotations
from dataclasses import dataclass
from typing import Dict
import numpy as np
from .base import Policy
from ..counts import MeasurementData, Setting

@dataclass(frozen=True)
class UniformPolicy(Policy):
    name: str = "Uniform"

    def raw_weights(self, rho_hat: np.ndarray, data: MeasurementData, r: int) -> Dict[Setting, float]:
        return {s: 1.0 for s in data.settings}
