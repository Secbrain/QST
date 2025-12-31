#!/usr/bin/env python3
from __future__ import annotations

import os, csv, json, time, argparse
import multiprocessing as mp
from typing import Dict, Tuple, Any

import numpy as np

from qstnet.scenarios import build_default_scenarios, Scenario
from qstnet.netsquid_scenarios import build_netsquid_scenarios
from qstnet.backends.dm_backend import DensityMatrixBackend
from qstnet.backends.netsquid_backend import NetSquidBackend
from qstnet.episode import run_episode, reference_state_procedure
from qstnet.policies.base import PolicyRunner, ExplorationSchedule, TemperatureSchedule
from qstnet.policies.uniform import UniformPolicy
from qstnet.policies.random import RandomPolicy
from qstnet.policies.variance import VariancePolicy
from qstnet.policies.info_gain import InfoGainPolicy
from qstnet.policies.two_stage import TwoStagePolicy
from qstnet.policies.bayes import BayesianPolicy

def policy_dict() -> Dict[str, PolicyRunner]:
    explore = ExplorationSchedule(eps0=0.25, eps_min=0.02)
    temp = TemperatureSchedule(T0=0.6, T_min=0.3)
    return {
        "Uniform": PolicyRunner(UniformPolicy(), explore=explore, temp=temp),
        "Random": PolicyRunner(RandomPolicy(), explore=explore, temp=temp),
        "VarianceMax": PolicyRunner(VariancePolicy(), explore=explore, temp=temp),
        "InfoGain": PolicyRunner(InfoGainPolicy(temp=temp), explore=explore, temp=temp),
        "TwoStage": PolicyRunner(TwoStagePolicy(tau_per_setting=6), explore=explore, temp=temp),
        "Bayesian": PolicyRunner(BayesianPolicy(), explore=explore, temp=temp),
    }

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def _backend_factory(backend: str, scen_name: str, scen: Scenario, prep_fn, seed: int):
    if backend == "dm":
        return DensityMatrixBackend(rho=scen.rho_physical, meas_flip=scen.meas_flip, seed=seed)
    if backend == "netsquid":
        return NetSquidBackend(prep_fn=prep_fn, seed=seed)
    raise ValueError(f"Unknown backend: {backend}")

def _one_run(args: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    backend = args["backend"]
    scen_name = args["scenario"]
    strat_name = args["strategy"]
    budget = int(args["budget"])
    repeat = int(args["repeat"])
    init_shots = int(args["init_shots"])
    batch_size = int(args["batch_size"])
    recon = args["recon"]
    seed = int(args["seed"])
    rho_ref = args["rho_ref"]
    F_star_target = float(args["F_star_target"])
    scen = args["scenario_obj"]
    prep_fn = args.get("prep_fn", None)

    be = _backend_factory(backend, scen_name, scen, prep_fn, seed=seed)
    pol = policy_dict()[strat_name]

    res = run_episode(
        be, scen, pol,
        budget=budget,
        init_shots=init_shots,
        batch_size=batch_size,
        recon=recon,
        rho_ref=rho_ref,
        F_star_target=F_star_target,
        track_history=True,
        early_stop_delta=None
    )

    out = {
        "scenario": scen_name,
        "strategy": strat_name,
        "budget": budget,
        "recon": recon,
        "repeat": repeat,
        "seed": seed,
        "F_star_target": res.F_star_target,
        "F_est_target": res.F_est_target,
        "gap_theory": res.gap_theory,
        "F_est_true": res.F_est_true,
        "history_json": json.dumps(res.history),
        "alloc_json": json.dumps(res.alloc_summary),
        "time_s": time.time() - t0,
    }
    return out

def _append_outputs(out: Dict[str, Any], runs_csv: str, hist_csv: str, alloc_csv: str):
    with open(runs_csv, "a", newline="") as f:
        w = csv.writer(f)
        w.writerow([out["scenario"], out["strategy"], out["budget"], out["recon"], out["repeat"], out["seed"],
                    f"{out['F_star_target']:.6f}", f"{out['F_est_target']:.6f}", f"{out['gap_theory']:.6f}", f"{out['F_est_true']:.6f}"])
    hist = json.loads(out["history_json"])
    with open(hist_csv, "a", newline="") as f:
        w = csv.writer(f)
        for h in hist:
            w.writerow([out["scenario"], out["strategy"], out["budget"], out["recon"], out["repeat"],
                        h["shots"], f"{h['F_est_target']:.6f}", f"{h['gap_theory']:.6f}", f"{h['F_est_true']:.6f}", f"{out['time_s']:.6f}"])
    alloc = json.loads(out["alloc_json"])
    with open(alloc_csv, "a", newline="") as f:
        w = csv.writer(f)
        for setting_str, cnt in alloc.items():
            w.writerow([out["scenario"], out["strategy"], out["budget"], out["recon"], out["repeat"], setting_str, int(cnt)])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results", help="Output directory (will contain runs.csv/history.csv/alloc.csv).")
    ap.add_argument("--backend", choices=["dm","netsquid"], default="dm")
    ap.add_argument("--budgets", nargs="+", type=int, default=[100,200,400,800])
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--init-shots", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=5)
    ap.add_argument("--recon", choices=["linear","mle"], default="linear")
    ap.add_argument("--ref-shots", type=int, default=200000)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count()//2))
    ap.add_argument("--seed-base", type=int, default=12345)
    args = ap.parse_args()

    ensure_dir(args.out)
    runs_csv = os.path.join(args.out, "runs.csv")
    hist_csv = os.path.join(args.out, "history.csv")
    alloc_csv = os.path.join(args.out, "alloc.csv")

    # headers
    with open(runs_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario","strategy","budget","recon","repeat","seed",
                    "F_star_target","F_est_target","gap_theory","F_est_true"])
    with open(hist_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario","strategy","budget","recon","repeat",
                    "shots","F_est_target","gap_theory","F_est_true","time_s"])
    with open(alloc_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario","strategy","budget","recon","repeat","setting","count"])

    # scenarios
    if args.backend == "dm":
        scen_map = build_default_scenarios()
        prep_map = {k: None for k in scen_map}
    else:
        ns_map = build_netsquid_scenarios()
        scen_map = {k: v[1] for k,v in ns_map.items()}
        prep_map = {k: v[0] for k,v in ns_map.items()}

    # reference state per scenario (fixed seed per scenario)
    ref: Dict[str, Tuple[np.ndarray, float]] = {}
    for i, (name, scen) in enumerate(scen_map.items()):
        ref_seed = args.seed_base + 9990 + i
        be = _backend_factory(args.backend, name, scen, prep_map[name], seed=ref_seed)
        rho_ref, F_star_target = reference_state_procedure(be, scen, M_ref=args.ref_shots, recon="linear")
        ref[name] = (rho_ref, F_star_target)

    policies = policy_dict()
    tasks = []
    scen_names = list(scen_map.keys())
    strat_names = list(policies.keys())
    for si, sname in enumerate(scen_names):
        for ti, tname in enumerate(strat_names):
            for bi, M in enumerate(args.budgets):
                for r in range(args.repeats):
                    seed = args.seed_base + (si+1)*1000000 + (ti+1)*10000 + (bi+1)*100 + r
                    rho_ref, F_star_target = ref[sname]
                    tasks.append({
                        "backend": args.backend,
                        "scenario": sname,
                        "scenario_obj": scen_map[sname],
                        "prep_fn": prep_map[sname],
                        "strategy": tname,
                        "budget": int(M),
                        "repeat": int(r),
                        "init_shots": int(args.init_shots),
                        "batch_size": int(args.batch_size),
                        "recon": args.recon,
                        "seed": int(seed),
                        "rho_ref": rho_ref,
                        "F_star_target": float(F_star_target),
                    })

    if args.workers and args.workers > 1:
        with mp.Pool(processes=args.workers) as pool:
            for out in pool.imap_unordered(_one_run, tasks):
                _append_outputs(out, runs_csv, hist_csv, alloc_csv)
    else:
        for t in tasks:
            out = _one_run(t)
            _append_outputs(out, runs_csv, hist_csv, alloc_csv)

if __name__ == "__main__":
    main()
