# ========= RECON PATCH: run both linear and MLE =========
import os, csv, json, math, time, statistics
import multiprocessing as mp
import numpy as np
from jicheng import *

def seed_everything(seed: int):
    import random
    import netsquid as ns
    random.seed(seed)
    np.random.seed(seed)
    ns.set_random_state(seed)

def scenario_dict():
    return {
        "SingleNode": scenario_single_node,
        "TwoNodes": scenario_two_nodes,
        "LinearChain": scenario_linear_chain,
        "Star": scenario_star_topology,
        "FullMesh": scenario_full_mesh
    }

def strategy_dict():
    return {
        "Uniform": uniform_strategy,
        "Random": random_strategy,
        "VarianceMax": variance_max_strategy,
        "InfoGain": info_gain_strategy,
        "TwoStage": two_stage_strategy,
        "Bayesian": bayesian_strategy
    }

def prepare_reference(prep_fn, n_qubits, rho_target, ref_shots):
    rho_star, F_star_target = get_reference_state(prep_fn, n_qubits, rho_target, ref_shots)
    return rho_star, F_star_target

def _one_run(args):
    """
    单次试验（供并行池调用）
    args:
      scenario, strategy, recon, budget, init_shots, batch_size,
      repeat_idx, seed_base, ref_shots
    """
    scenario = args['scenario']
    strategy = args['strategy']
    recon    = args['recon']      # 'linear' or 'mle'
    budget   = args['budget']
    init_shots = args['init_shots']
    batch_size = args['batch_size']
    repeat_idx = args['repeat_idx']
    seed_base  = args['seed_base']
    ref_shots  = args['ref_shots']

    # 为了不同 (scenario,strategy,recon,repeat) 有不同随机种子
    seed = int(
        seed_base
        + 97 * repeat_idx
        + 7919 * (0 if recon == 'linear' else 1)
        + 37 * hash(f"{scenario}-{strategy}") % (10**6)
    )
    seed_everything(seed)

    # 场景 + 真实目标态
    prep_fn, rho_true = scenario_dict()[scenario]()
    n_qubits = len(rho_true).bit_length() - 1

    # 参考真态（高 shots）
    rho_ref, F_star = prepare_reference(prep_fn, n_qubits, rho_true, ref_shots)

    # 运行一次 episode
    rho_est, F_est_target, history, alloc_hist = run_qst(
        prep_fn, rho_true,
        strategy_fn=strategy_dict()[strategy],
        n_qubits=n_qubits,
        total_shots=budget,
        init_shots=init_shots,
        batch_size=batch_size,
        recon=recon,
        rho_ref=rho_ref,
        F_star_target=F_star,
        track_history=True,
        early_stop=None,
        strategy_name=strategy,
        scenario_name=scenario,
        seed=seed
    )

    F_est_true = fidelity(rho_est, rho_ref)
    gap = abs(F_est_target - F_star)

    return {
        'scenario': scenario,
        'strategy': strategy,
        'recon': recon,
        'budget': budget,
        'repeat': repeat_idx,
        'seed': seed,
        'F_star_target': F_star,
        'F_est_target': F_est_target,
        'gap_theory': gap,
        'F_est_true': F_est_true,
        'alloc_json': json.dumps(alloc_hist),
        'history_json': json.dumps(history),
    }

def _append_outputs(out, runs_csv, hist_csv, alloc_csv):
    # runs.csv
    with open(runs_csv, "a", newline='') as f:
        w = csv.writer(f)
        w.writerow([
            out['scenario'], out['strategy'], out['recon'],
            out['budget'], out['repeat'], out['seed'],
            f"{out['F_star_target']:.6f}",
            f"{out['F_est_target']:.6f}",
            f"{out['gap_theory']:.6f}",
            f"{out['F_est_true']:.6f}",
        ])

    # history.csv
    hist = json.loads(out['history_json'])
    with open(hist_csv, "a", newline='') as f:
        w = csv.writer(f)
        for h in hist:
            w.writerow([
                out['scenario'], out['strategy'], out['recon'],
                out['budget'], out['repeat'],
                h['shots'],
                f"{h['F_est_target']:.6f}",
                f"{h['gap_theory']:.6f}",
                f"{h['F_est_true']:.6f}",
                f"{h['time_s']:.6f}",
            ])

    # alloc.csv
    alloc = json.loads(out['alloc_json'])
    with open(alloc_csv, "a", newline='') as f:
        w = csv.writer(f)
        for setting_str, cnt in alloc.items():
            w.writerow([
                out['scenario'], out['strategy'], out['recon'],
                out['budget'], out['repeat'], setting_str, cnt
            ])

def run_grid_and_save(out_dir="results_recon",
                      budgets=(100,200,400,800),
                      repeats=20,
                      init_shots=4,
                      batch_size=12,
                      ref_shots=200_000,
                      scenarios=None,
                      strategies=None,
                      workers=0,
                      seed_base=12345):
    """
    同时扫 recon = 'linear' 和 'mle'，
    把所有结果写入 out_dir/runs.csv, history.csv, alloc.csv
    """
    os.makedirs(out_dir, exist_ok=True)
    runs_csv  = os.path.join(out_dir, "runs.csv")
    hist_csv  = os.path.join(out_dir, "history.csv")
    alloc_csv = os.path.join(out_dir, "alloc.csv")

    if scenarios  is None: scenarios  = list(scenario_dict().keys())
    if strategies is None: strategies = list(strategy_dict().keys())

    # 写表头
    with open(runs_csv, "w", newline='') as f:
        w = csv.writer(f)
        w.writerow([
            "scenario","strategy","recon",
            "budget","repeat","seed",
            "F_star_target","F_est_target","gap_theory","F_est_true"
        ])
    with open(hist_csv, "w", newline='') as f:
        w = csv.writer(f)
        w.writerow([
            "scenario","strategy","recon",
            "budget","repeat",
            "shots","F_est_target","gap_theory","F_est_true","time_s"
        ])
    with open(alloc_csv, "w", newline='') as f:
        w = csv.writer(f)
        w.writerow([
            "scenario","strategy","recon",
            "budget","repeat","setting","count"
        ])

    # 构造任务列表：多一维 recon
    tasks = []
    recon_modes = ["linear", "mle"]
    for scen in scenarios:
        for strat in strategies:
            for recon in recon_modes:
                for M in budgets:
                    for r in range(repeats):
                        tasks.append({
                            "scenario": scen,
                            "strategy": strat,
                            "recon": recon,
                            "budget": M,
                            "init_shots": init_shots,
                            "batch_size": batch_size,
                            "repeat_idx": r,
                            "seed_base": seed_base,
                            "ref_shots": ref_shots,
                        })

    # 执行（可串行/并行）
    if workers and workers > 1:
        with mp.Pool(processes=workers) as pool:
            for out in pool.imap_unordered(_one_run, tasks):
                _append_outputs(out, runs_csv, hist_csv, alloc_csv)
    else:
        for t in tasks:
            out = _one_run(t)
            _append_outputs(out, runs_csv, hist_csv, alloc_csv)

    print(f"[DONE] Saved runs to {out_dir}")
    return runs_csv, hist_csv, alloc_csv

# 示例 main（你可以只保留一个）
if __name__ == "__main__":
    budgets    = (100, 200, 400, 800)
    repeats    = 20
    init_shots = 6
    batch_size = 16
    ref_shots  = 200_000
    workers    = max(1, mp.cpu_count() // 2)

    run_grid_and_save(out_dir="results_recon",
                      budgets=budgets,
                      repeats=repeats,
                      init_shots=init_shots,
                      batch_size=batch_size,
                      ref_shots=ref_shots,
                      workers=workers,
                      seed_base=20250902)
