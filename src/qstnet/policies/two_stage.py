from __future__ import annotations
from dataclasses import dataclass
from typing import Dict
import numpy as np
from .base import Policy
from .uniform import UniformPolicy
from .variance import VariancePolicy
from ..counts import MeasurementData, Setting

@dataclass(frozen=True)
class TwoStagePolicy(Policy):
    name: str = "TwoStage"
    tau_per_setting: int = 6  # τ in [4,8]

    def raw_weights(self, rho_hat: np.ndarray, data: MeasurementData, r: int) -> Dict[Setting, float]:
        # warmup until total shots < τ|S|
        if data.total_shots() < self.tau_per_setting * len(data.settings):
            return UniformPolicy().raw_weights(rho_hat, data, r)
        return VariancePolicy().raw_weights(rho_hat, data, r)
