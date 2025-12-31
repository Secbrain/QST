from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, List, Tuple

import numpy as np

from ..counts import Setting

try:
    import netsquid as ns
    from netsquid.qubits import qubitapi as qapi, operators as ops
except Exception as e:  # pragma: no cover
    ns = None
    qapi = None
    ops = None

@dataclass
class NetSquidBackend:
    """Backend adapter around NetSquid state preparation + Pauli measurements.

    Notes:
    - Requires a working NetSquid installation (license may be required).
    - `prep_fn()` must return a list of NetSquid qubit objects, already prepared
      in the desired (noisy) physical state for this scenario.
    """
    prep_fn: Callable[[], list]
    seed: int = 0

    def __post_init__(self):  # pragma: no cover
        if ns is None:
            raise ImportError("NetSquid is not available. Install it and retry.")
        ns.set_random_state(self.seed)

    def sample(self, setting: Setting, shots: int) -> List[Tuple[int, ...]]:  # pragma: no cover
        out: List[Tuple[int, ...]] = []
        obs_map = {'X': ops.X, 'Y': ops.Y, 'Z': ops.Z}
        for _ in range(shots):
            qubits = self.prep_fn()
            bits = []
            for qb, axis in zip(qubits, setting):
                m, _ = qapi.measure(qb, observable=obs_map[axis], discard=True)
                bits.append(int(m))
            out.append(tuple(bits))
        return out
