from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional
import numpy as np
from .base import Policy
from ..counts import MeasurementData, Setting

@dataclass(frozen=True)
class RandomPolicy(Policy):
    name: str = "Random"
    seed_offset: int = 0

    def raw_weights(self, rho_hat: np.ndarray, data: MeasurementData, r: int) -> Dict[Setting, float]:
        # Pick a single setting uniformly at random each round.
        rng = np.random.default_rng(r + self.seed_offset)
        s_star = data.settings[int(rng.integers(0, len(data.settings)))]
        return {s: (1.0 if s == s_star else 0.0) for s in data.settings}
