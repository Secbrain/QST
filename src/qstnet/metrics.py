from __future__ import annotations
import numpy as np
import scipy.linalg

def fidelity(rho: np.ndarray, sigma: np.ndarray) -> float:
    """Uhlmann fidelity F(ρ,σ) = (Tr sqrt(sqrt(ρ) σ sqrt(ρ)))^2."""
    rho = (rho + rho.conj().T) / 2.0
    sigma = (sigma + sigma.conj().T) / 2.0
    sr = scipy.linalg.sqrtm(rho)
    inner = sr @ sigma @ sr
    s_inner = scipy.linalg.sqrtm(inner)
    val = np.real_if_close(np.trace(s_inner))
    f = float(np.clip(np.real(val)**2, 0.0, 1.0))
    return f

def trace_distance(rho: np.ndarray, sigma: np.ndarray) -> float:
    delta = rho - sigma
    w = np.linalg.eigvalsh((delta + delta.conj().T)/2.0)
    return 0.5 * float(np.sum(np.abs(w)))
