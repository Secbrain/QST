from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Tuple, Sequence, List
import numpy as np
from .utils import kron_all, bitstrings

# Local Pauli eigenprojectors for measurement outcomes b in {0,1}.
# Convention: b=0 corresponds to eigenvalue +1; b=1 corresponds to eigenvalue -1.

def _proj_from_state(ket: np.ndarray) -> np.ndarray:
    return ket @ ket.conj().T

@lru_cache(maxsize=None)
def local_projectors(axis: str) -> Tuple[np.ndarray, np.ndarray]:
    if axis == "Z":
        ket0 = np.array([[1.0],[0.0]], dtype=complex)
        ket1 = np.array([[0.0],[1.0]], dtype=complex)
        return _proj_from_state(ket0), _proj_from_state(ket1)
    if axis == "X":
        ketp = (np.array([[1.0],[0.0]]) + np.array([[0.0],[1.0]]))/np.sqrt(2)
        ketm = (np.array([[1.0],[0.0]]) - np.array([[0.0],[1.0]]))/np.sqrt(2)
        return _proj_from_state(ketp.astype(complex)), _proj_from_state(ketm.astype(complex))
    if axis == "Y":
        ketip = (np.array([[1.0],[0.0]]) + 1j*np.array([[0.0],[1.0]]))/np.sqrt(2)
        ketim = (np.array([[1.0],[0.0]]) - 1j*np.array([[0.0],[1.0]]))/np.sqrt(2)
        return _proj_from_state(ketip.astype(complex)), _proj_from_state(ketim.astype(complex))
    raise ValueError(f"Unknown axis: {axis}")

def bit_to_eigenvalue(b: int) -> int:
    return +1 if b == 0 else -1

@lru_cache(maxsize=4096)
def povm_elements(setting: Tuple[str, ...]) -> List[np.ndarray]:
    """Return POVM elements {E_b} for all b, for a Pauli setting."""
    n = len(setting)
    local = [local_projectors(a) for a in setting]
    Es = []
    for b in bitstrings(n):
        ops = [local[i][b[i]] for i in range(n)]
        Es.append(kron_all(ops))
    return Es

def probs_for_setting(rho: np.ndarray, setting: Tuple[str, ...]) -> np.ndarray:
    Es = povm_elements(setting)
    ps = np.array([np.real_if_close(np.trace(E @ rho)) for E in Es], dtype=float)
    ps = np.maximum(ps, 0.0)
    s = float(ps.sum())
    if s <= 0:
        ps[:] = 1.0/len(ps)
    else:
        ps /= s
    return ps

def sample_outcomes(rho: np.ndarray, setting: Tuple[str, ...], shots: int, rng: np.random.Generator,
                    meas_flip: float = 0.0) -> List[Tuple[int, ...]]:
    ps = probs_for_setting(rho, setting)
    n = len(setting)
    outcomes = []
    # sample indices of bitstrings
    idx = rng.choice(len(ps), size=shots, p=ps)
    bits = bitstrings(n)
    for j in idx:
        b = list(bits[j])
        if meas_flip and meas_flip > 0:
            for i in range(n):
                if rng.random() < meas_flip:
                    b[i] = 1 - b[i]
        outcomes.append(tuple(b))
    return outcomes
