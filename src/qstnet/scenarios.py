from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple, Sequence
import numpy as np

from .states import rho_plus, rho_bell_phi_plus
from .noise import apply_independent_depolarizing, local_reset_to_zero

@dataclass(frozen=True)
class Scenario:
    name: str
    n: int
    rho_target: np.ndarray
    rho_physical: np.ndarray
    meas_flip: float = 0.0  # readout flip prob (disabled by default)

def build_default_scenarios() -> Dict[str, Scenario]:
    # Table II-style defaults (can be edited in code or via scripts)
    scen: Dict[str, Scenario] = {}
    # SingleNode: |+>
    rho_tar = rho_plus()
    scen["SingleNode"] = Scenario("SingleNode", 1, rho_tar, rho_tar)

    # TwoNodes: Bell |Phi+>
    rho_tar2 = rho_bell_phi_plus()
    scen["TwoNodes"] = Scenario("TwoNodes", 2, rho_tar2, rho_tar2)

    # LinearChain: depolarizing per qubit p=0.02
    rho_phys = apply_independent_depolarizing(rho_tar2, p=0.02, dims=[2,2])
    scen["LinearChain"] = Scenario("LinearChain", 2, rho_tar2, rho_phys)

    # Star: unheralded reset/loss on the transmitted subsystem with l=0.02
    rho_phys = local_reset_to_zero(rho_tar2, l=0.02, qubit=1, dims=[2,2])
    scen["Star"] = Scenario("Star", 2, rho_tar2, rho_phys)

    # FullMesh: depolarizing per qubit p=0.05
    rho_phys = apply_independent_depolarizing(rho_tar2, p=0.05, dims=[2,2])
    scen["FullMesh"] = Scenario("FullMesh", 2, rho_tar2, rho_phys)

    return scen
