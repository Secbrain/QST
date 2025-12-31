from __future__ import annotations
from typing import Tuple, Dict, Sequence
import numpy as np
from .utils import kron_all

I = np.array([[1, 0], [0, 1]], dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)

PAULI: Dict[str, np.ndarray] = {"I": I, "X": X, "Y": Y, "Z": Z}

def pauli_from_string(p: Sequence[str]) -> np.ndarray:
    return kron_all([PAULI[a] for a in p])

def all_pauli_strings(n: int, axes: Tuple[str, ...] = ("I","X","Y","Z")):
    import itertools
    return list(itertools.product(axes, repeat=n))
