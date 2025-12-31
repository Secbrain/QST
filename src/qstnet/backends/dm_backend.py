from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, List
import numpy as np

from ..measurement import sample_outcomes
from ..counts import Setting

@dataclass
class DensityMatrixBackend:
    """Backend that samples measurement outcomes from a fixed physical density matrix."""
    rho: np.ndarray
    meas_flip: float = 0.0
    seed: int = 0

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)

    def sample(self, setting: Setting, shots: int) -> List[Tuple[int, ...]]:
        return sample_outcomes(self.rho, setting, shots=shots, rng=self.rng, meas_flip=self.meas_flip)
