from __future__ import annotations
from functools import lru_cache
from typing import Dict, Tuple, List
import numpy as np

from ..counts import MeasurementData, Setting
from ..pauli import all_pauli_strings, pauli_from_string
from ..measurement import bit_to_eigenvalue
from ..utils import project_to_psd_trace1

PauliString = Tuple[str, ...]

@lru_cache(maxsize=None)
def _matching_settings(p: PauliString, setting_space: Tuple[Setting, ...]) -> Tuple[Setting, ...]:
    # s ~ P: agree on non-identity positions
    out = []
    for s in setting_space:
        ok = True
        for a, b in zip(p, s):
            if a != "I" and a != b:
                ok = False
                break
        if ok:
            out.append(s)
    return tuple(out)

def _lambda_for_p(b: Tuple[int, ...], p: PauliString) -> int:
    lam = 1
    for bi, pi in zip(b, p):
        if pi == "I":
            continue
        lam *= bit_to_eigenvalue(bi)
    return lam

def aggregate_pauli_expectations(data: MeasurementData) -> Dict[PauliString, float]:
    """Identity aggregation over all Pauli strings in {I,X,Y,Z}^n."""
    n = data.n
    setting_space = tuple(data.settings)
    mu: Dict[PauliString, float] = {}
    for p in all_pauli_strings(n):
        if all(a == "I" for a in p):
            mu[p] = 1.0
            continue
        match = _matching_settings(p, setting_space)
        if not match:
            mu[p] = 0.0
            continue
        acc = 0.0
        for s in match:
            ms = data.shots[s]
            if ms <= 0:
                continue
            for b, cnt in data.counts[s].items():
                acc += _lambda_for_p(b, p) * (cnt / ms)
        mu[p] = acc / len(match)
    return mu

def reconstruct_linear(data: MeasurementData, eps_psd: float = 0.0) -> np.ndarray:
    """Algorithm 2: complete-Pauli linear inversion + PSD projection."""
    n = data.n
    mu = aggregate_pauli_expectations(data)
    d = 2 ** n
    rho_lin = np.zeros((d, d), dtype=complex)
    for p, m in mu.items():
        rho_lin += float(m) * pauli_from_string(p)
    rho_lin = rho_lin / (2 ** n)
    return project_to_psd_trace1(rho_lin, eps=eps_psd)
