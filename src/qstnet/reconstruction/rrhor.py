from __future__ import annotations
from typing import Tuple, List
import numpy as np

from ..counts import MeasurementData
from ..measurement import povm_elements
from ..utils import project_to_psd_trace1

def reconstruct_rrhor(data: MeasurementData, rho0: np.ndarray | None = None,
                      eps_prob: float = 1e-12, max_iter: int = 200,
                      tol: float = 1e-7) -> np.ndarray:
    """Algorithm 3: RρR maximum-likelihood estimator (iterative).

    Args:
        data: measurement counts over Pauli settings.
        rho0: initial PSD, trace-1 matrix (defaults to linear reconstruction).
        eps_prob: floor for probabilities p_k to avoid division blow-ups.
        max_iter: maximum iterations.
        tol: stopping threshold (relative Frobenius change).
    """
    n = data.n
    d = 2 ** n
    M = data.total_shots()
    if M <= 0:
        return np.eye(d, dtype=complex) / d

    # Build list of (E_k, f_k)
    Es: List[np.ndarray] = []
    fs: List[float] = []
    for s in data.settings:
        ms = data.shots[s]
        if ms <= 0:
            continue
        povms = povm_elements(s)
        # map outcome bitstring to index
        bits = list(range(len(povms)))
        # We need the same ordering as measurement.bitstrings; using povm_elements uses that.
        # Build bitstring->index by enumerating.
        from ..utils import bitstrings
        bmap = {b:i for i,b in enumerate(bitstrings(n))}
        for b, cnt in data.counts[s].items():
            if cnt <= 0:
                continue
            Es.append(povms[bmap[b]])
            fs.append(cnt / M)

    rho = rho0 if rho0 is not None else (np.eye(d, dtype=complex) / d)
    rho = project_to_psd_trace1(rho)

    for _ in range(max_iter):
        # probabilities
        ps = np.array([np.real_if_close(np.trace(E @ rho)) for E in Es], dtype=float)
        ps = np.maximum(ps, eps_prob)
        R = np.zeros((d, d), dtype=complex)
        for f, p, E in zip(fs, ps, Es):
            R += (f / p) * E
        rho_next = R @ rho @ R
        tr = np.real_if_close(np.trace(rho_next))
        if tr <= 0:
            break
        rho_next = rho_next / tr
        rho_next = project_to_psd_trace1(rho_next)  # numerical cleanup

        diff = np.linalg.norm(rho_next - rho, ord='fro') / max(1e-12, np.linalg.norm(rho, ord='fro'))
        rho = rho_next
        if diff < tol:
            break
    return rho
