from __future__ import annotations
from typing import Sequence
import numpy as np
from .utils import replace_subsystem_with_state
from .states import dm, ket0

def local_depolarize(rho: np.ndarray, p: float, qubit: int, dims: Sequence[int]) -> np.ndarray:
    """Apply single-qubit depolarizing with probability p on subsystem qubit.

    Map: (1-p) rho + p (I/2 ⊗ Tr_qubit(rho)).
    """
    if p <= 0:
        return rho
    d = dims[qubit]
    assert d == 2, "Only qubits supported."
    I2 = np.eye(2, dtype=complex)/2
    replaced = replace_subsystem_with_state(rho, k=qubit, sigma=I2, dims=dims)
    return (1.0 - p) * rho + p * replaced

def local_reset_to_zero(rho: np.ndarray, l: float, qubit: int, dims: Sequence[int]) -> np.ndarray:
    """Unheralded loss modeled as reset to |0><0| with probability l."""
    if l <= 0:
        return rho
    sigma = dm(ket0())
    replaced = replace_subsystem_with_state(rho, k=qubit, sigma=sigma, dims=dims)
    return (1.0 - l) * rho + l * replaced

def apply_independent_depolarizing(rho: np.ndarray, p: float, dims: Sequence[int]) -> np.ndarray:
    out = rho
    for k in range(len(dims)):
        out = local_depolarize(out, p=p, qubit=k, dims=dims)
    return out

def apply_independent_reset(rho: np.ndarray, l: float, dims: Sequence[int]) -> np.ndarray:
    out = rho
    for k in range(len(dims)):
        out = local_reset_to_zero(out, l=l, qubit=k, dims=dims)
    return out
