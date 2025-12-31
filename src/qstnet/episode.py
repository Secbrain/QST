from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any

import numpy as np

from .counts import MeasurementData, Setting
from .metrics import fidelity
from .reconstruction.linear import reconstruct_linear
from .reconstruction.rrhor import reconstruct_rrhor
from .utils import project_to_psd_trace1
from .policies.base import PolicyRunner
from .scenarios import Scenario

def setting_space(n: int) -> List[Setting]:
    import itertools
    return list(itertools.product(['X','Y','Z'], repeat=n))

@dataclass
class EpisodeResult:
    rho_hat: np.ndarray
    F_star_target: float
    F_est_target: float
    gap_theory: float
    F_est_true: float
    history: List[Dict[str, Any]]
    alloc_summary: Dict[str, int]

def reconstruct(data: MeasurementData, method: str, rho0: Optional[np.ndarray] = None) -> np.ndarray:
    if method.lower() in ["linear", "lin"]:
        return reconstruct_linear(data)
    if method.lower() in ["mle", "rrhor", "rhor"]:
        if rho0 is None:
            rho0 = reconstruct_linear(data)
        return reconstruct_rrhor(data, rho0=rho0)
    raise ValueError(f"Unknown reconstruction method: {method}")

def reference_state_procedure(backend, scenario: Scenario, M_ref: int = 200_000,
                              recon: str = "linear") -> Tuple[np.ndarray, float]:
    """Section V-A/B: high-shot uniform run -> rho_ref, then F⋆_tar ≈ F(rho_ref, rho_target)."""
    S = setting_space(scenario.n)
    data = MeasurementData(n=scenario.n, settings=S)
    per = int(M_ref // len(S))
    for s in S:
        outs = backend.sample(s, per)
        data.add(s, outs)
    rho_ref = reconstruct(data, recon)
    F_star_target = fidelity(rho_ref, scenario.rho_target)
    return rho_ref, F_star_target

def run_episode(backend,
                scenario: Scenario,
                policy: PolicyRunner,
                budget: int,
                init_shots: int = 2,
                batch_size: int = 5,
                recon: str = "linear",
                rho_ref: Optional[np.ndarray] = None,
                F_star_target: Optional[float] = None,
                track_history: bool = True,
                early_stop_delta: Optional[float] = None,
                early_stop_patience: int = 3) -> EpisodeResult:
    S = setting_space(scenario.n)
    data = MeasurementData(n=scenario.n, settings=S)

    # Initialization: guarantee coverage
    for s in S:
        outs = backend.sample(s, init_shots)
        data.add(s, outs)

    # Initial reconstruction
    rho_hat = reconstruct(data, "linear")
    if rho_ref is None or F_star_target is None:
        rho_ref, F_star_target = reference_state_procedure(backend, scenario, M_ref=200_000, recon="linear")

    history: List[Dict[str, Any]] = []
    alloc_summary = {''.join(s): 0 for s in S}

    # early-stop bookkeeping
    ok_rounds = 0

    r = 1
    while data.total_shots() < budget:
        # allocate batch
        alloc = policy.allocate(rho_hat, data, r=r, batch_size=min(batch_size, budget - data.total_shots()))
        # sample
        for s, a in alloc.items():
            if a <= 0:
                continue
            outs = backend.sample(s, a)
            data.add(s, outs)
            alloc_summary[''.join(s)] += a

        # reconstruct
        rho_hat = reconstruct(data, recon, rho0=rho_hat)

        F_est_target = fidelity(rho_hat, scenario.rho_target)
        gap = abs(F_est_target - float(F_star_target))
        F_est_true = fidelity(rho_hat, rho_ref)

        if track_history:
            history.append({
                "shots": data.total_shots(),
                "F_est_target": F_est_target,
                "gap_theory": gap,
                "F_est_true": F_est_true
            })

        if early_stop_delta is not None:
            if gap <= early_stop_delta:
                ok_rounds += 1
                if ok_rounds >= early_stop_patience:
                    break
            else:
                ok_rounds = 0

        r += 1

    F_est_target = fidelity(rho_hat, scenario.rho_target)
    gap = abs(F_est_target - float(F_star_target))
    F_est_true = fidelity(rho_hat, rho_ref)

    return EpisodeResult(
        rho_hat=rho_hat,
        F_star_target=float(F_star_target),
        F_est_target=float(F_est_target),
        gap_theory=float(gap),
        F_est_true=float(F_est_true),
        history=history,
        alloc_summary=alloc_summary
    )
