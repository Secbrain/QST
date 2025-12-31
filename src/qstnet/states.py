from __future__ import annotations
import numpy as np

def ket0() -> np.ndarray:
    return np.array([[1.0],[0.0]], dtype=complex)

def ket1() -> np.ndarray:
    return np.array([[0.0],[1.0]], dtype=complex)

def ket_plus() -> np.ndarray:
    return (ket0() + ket1())/np.sqrt(2)

def dm(ket: np.ndarray) -> np.ndarray:
    return ket @ ket.conj().T

def bell_phi_plus() -> np.ndarray:
    # (|00> + |11>)/sqrt2
    v = np.zeros((4,1), dtype=complex)
    v[0,0] = 1/np.sqrt(2)
    v[3,0] = 1/np.sqrt(2)
    return v

def rho_plus() -> np.ndarray:
    return dm(ket_plus())

def rho_bell_phi_plus() -> np.ndarray:
    return dm(bell_phi_plus())
