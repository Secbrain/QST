from __future__ import annotations
import itertools
from typing import Iterable, Sequence, Tuple, Dict, Any, List
import numpy as np

def kron_all(ops: Sequence[np.ndarray]) -> np.ndarray:
    out = np.array([[1.0]], dtype=complex)
    for a in ops:
        out = np.kron(out, a)
    return out

def bitstrings(n: int) -> List[Tuple[int, ...]]:
    return list(itertools.product([0, 1], repeat=n))

def project_to_psd_trace1(rho: np.ndarray, eps: float = 0.0) -> np.ndarray:
    """Project a Hermitian matrix to PSD cone and renormalize trace to 1."""
    # symmetrize
    rho_h = (rho + rho.conj().T) / 2.0
    w, v = np.linalg.eigh(rho_h)
    w = np.maximum(w, eps)
    tr = float(np.real_if_close(w.sum()))
    if tr <= 0:
        # fallback to maximally mixed
        d = rho.shape[0]
        return np.eye(d, dtype=complex) / d
    w = w / tr
    return (v * w) @ v.conj().T

def partial_trace(rho: np.ndarray, keep: Sequence[int], dims: Sequence[int]) -> np.ndarray:
    """Partial trace over subsystems not in `keep`.

    Args:
        rho: density matrix with dimension prod(dims).
        keep: indices of subsystems to keep (0-based).
        dims: dimensions per subsystem (e.g., [2,2]).

    Returns:
        Reduced density matrix on subsystems in `keep`.
    """
    keep = tuple(keep)
    n = len(dims)
    traced = [i for i in range(n) if i not in keep]
    # reshape to 2n tensor: (d0,...,dn-1, d0,...,dn-1)
    reshaped = rho.reshape(*dims, *dims)
    for t in sorted(traced, reverse=True):
        reshaped = np.trace(reshaped, axis1=t, axis2=t+n)
    new_dims = [dims[i] for i in keep]
    d = int(np.prod(new_dims)) if new_dims else 1
    return reshaped.reshape(d, d)

def replace_subsystem_with_state(rho: np.ndarray, k: int, sigma: np.ndarray, dims: Sequence[int]) -> np.ndarray:
    """Replace subsystem k with density matrix sigma, keeping others via partial trace.

    Implements: sigma_k ⊗ Tr_k(rho).
    """
    keep = [i for i in range(len(dims)) if i != k]
    rho_rest = partial_trace(rho, keep=keep, dims=dims)
    # build full as kron(sigma, rho_rest) with proper ordering
    # If k==0: sigma ⊗ rho_rest; else if k==last: rho_rest ⊗ sigma; else need permutation.
    # We'll construct via tensor product and then swap axes.
    n = len(dims)
    if n == 1:
        return sigma
    if k == 0:
        return np.kron(sigma, rho_rest)
    if k == n-1:
        return np.kron(rho_rest, sigma)
    # general case: build as kron(rho_rest, sigma) then permute to insert at position k.
    # We'll build full tensor and transpose axes.
    # Prepare ordering of subsystems for rho_rest: [0..n-1] without k
    rest_order = [i for i in range(n) if i != k]
    # tensor form
    full = np.kron(rho_rest, sigma)
    # current order in full is rest_order + [k]
    current = rest_order + [k]
    target = list(range(n))
    # compute permutation p such that current[p[i]] = target[i]
    p = [current.index(i) for i in target]
    # reshape and transpose
    reshaped = full.reshape(*[dims[i] for i in current], *[dims[i] for i in current])
    reshaped = np.transpose(reshaped, axes=p + [x+len(p) for x in p])
    return reshaped.reshape(int(np.prod(dims)), int(np.prod(dims)))

def largest_remainder_allocation(weights: Dict[Any, float], budget: int) -> Dict[Any, int]:
    """Convert nonnegative weights to integer allocations summing to budget."""
    keys = list(weights.keys())
    w = np.array([max(0.0, float(weights[k])) for k in keys], dtype=float)
    if w.sum() <= 0:
        w[:] = 1.0
    w = w / w.sum()
    raw = w * budget
    base = np.floor(raw).astype(int)
    r = budget - int(base.sum())
    rema = raw - base
    if r > 0:
        idx = np.argsort(-rema)[:r]
        base[idx] += 1
    return {k: int(a) for k, a in zip(keys, base)}
