from __future__ import annotations
from typing import Dict
import numpy as np

from .scenarios import Scenario
from .states import rho_plus, rho_bell_phi_plus

try:
    import random
    from netsquid.qubits import qubitapi as qapi, ketstates as ks, operators as ops
    from netsquid.components.models.qerrormodels import DepolarNoiseModel
except Exception:  # pragma: no cover
    qapi = None
    ks = None
    ops = None
    DepolarNoiseModel = None
    random = None

def build_netsquid_scenarios() -> Dict[str, tuple]:
    """Return dict mapping scenario name -> (prep_fn, Scenario).

    prep_fn: () -> list[qubit]
    Scenario: contains rho_target (ideal) and placeholder rho_physical.
    """
    if qapi is None:  # pragma: no cover
        raise ImportError("NetSquid is not available.")
    out: Dict[str, tuple] = {}

    # SingleNode |+>
    def prep_single():
        [q] = qapi.create_qubits(1)
        qapi.assign_qstate([q], ks.s0)
        qapi.operate(q, ops.H)
        return [q]
    out["SingleNode"] = (prep_single, Scenario("SingleNode", 1, rho_plus(), rho_plus()))

    # TwoNodes Bell |Phi+>
    def prep_two():
        qA, qB = qapi.create_qubits(2)
        qapi.assign_qstate([qA, qB], ks.b00)  # Phi+
        return [qA, qB]
    out["TwoNodes"] = (prep_two, Scenario("TwoNodes", 2, rho_bell_phi_plus(), rho_bell_phi_plus()))

    # LinearChain depol p=0.02 per qubit
    def prep_chain():
        q1, q2 = qapi.create_qubits(2)
        qapi.assign_qstate([q1, q2], ks.b00)
        depol = DepolarNoiseModel(depolar_rate=0.02, time_independent=True)
        depol.error_operation([q1])
        depol.error_operation([q2])
        return [q1, q2]
    out["LinearChain"] = (prep_chain, Scenario("LinearChain", 2, rho_bell_phi_plus(), rho_bell_phi_plus()))

    # Star loss modeled as reset of transmitted qubit to |0> with prob 0.02
    def prep_star():
        qC, qA = qapi.create_qubits(2)
        qapi.assign_qstate([qC, qA], ks.b00)
        if random.random() < 0.02:
            qapi.assign_qstate([qA], ks.s0)
        return [qC, qA]
    out["Star"] = (prep_star, Scenario("Star", 2, rho_bell_phi_plus(), rho_bell_phi_plus()))

    # FullMesh depol p=0.05 per qubit
    def prep_mesh():
        q1, q2 = qapi.create_qubits(2)
        qapi.assign_qstate([q1, q2], ks.b00)
        depol = DepolarNoiseModel(depolar_rate=0.05, time_independent=True)
        depol.error_operation([q1])
        depol.error_operation([q2])
        return [q1, q2]
    out["FullMesh"] = (prep_mesh, Scenario("FullMesh", 2, rho_bell_phi_plus(), rho_bell_phi_plus()))
    return out
