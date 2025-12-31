# ================== PATCH B: batch harness & CSV logger ==================
import os, csv, json, math, time, statistics
import multiprocessing as mp
import netsquid as ns  # for seeding
from jicheng import *
import time

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    ns.set_random_state(seed)

def ci95_mean(xs):
    # 返回 (mean, lower, upper)；样本量 <2 时给 NaN 区间
    n = len(xs)
    m = float(sum(xs)/max(1,n))
    if n < 2:
        return m, float('nan'), float('nan')
    sd = statistics.pstdev(xs) if n==1 else statistics.stdev(xs)
    # t critical for 95% ~ 1.96 (近似)，小样本可用 scipy; 这里只用近似
    half = 1.96 * sd / math.sqrt(n)
    return m, m - half, m + half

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

def recon_for_scenario(scen):
    return 'linear' if scen == 'SingleNode' else 'mle'

def prepare_reference(prep_fn, n_qubits, rho_target, ref_shots):
    rho_star, F_star_target = get_reference_state(prep_fn, n_qubits, rho_target, ref_shots)
    return rho_star, F_star_target

def _one_run(args):
    """
    单次试验（供并行池调用）
    args: dict with keys:
      scenario, strategy, budget, init_shots, batch_size, recon, repeat_idx, seed_base, ref_shots
    """
    scenario = args['scenario']
    strategy = args['strategy']
    budget = args['budget']
    init_shots = args['init_shots']
    batch_size = args['batch_size']
    recon = args['recon']
    repeat_idx = args['repeat_idx']
    seed_base = args['seed_base']
    ref_shots = args['ref_shots']

    # 设定种子（每次重复不同）
    seed = int(seed_base + 9973*repeat_idx + 37*hash(f"{scenario}-{strategy}") % (10**6))
    seed_everything(seed)

    # 场景
    prep_fn, rho_true = scenario_dict()[scenario]()
    n_qubits = len(rho_true).bit_length() - 1

    # 参照态和理论保真度（注意：可以缓存复用；这里为隔离并行简单起见每个进程也可重算一次）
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
        early_stop=None,  # 可换 {'delta':0.02,'patience':2}
        strategy_name=strategy,
        scenario_name=scenario,
        seed=seed
    )
    # 结果
    F_est_true = fidelity(rho_est, rho_ref)
    gap = abs(F_est_target - F_star)
    return {
        'scenario': scenario,
        'strategy': strategy,
        'budget': budget,
        'recon': recon,
        'repeat': repeat_idx,
        'seed': seed,
        'F_star_target': F_star,
        'F_est_target': F_est_target,
        'gap_theory': gap,
        'F_est_true': F_est_true,
        'alloc_json': json.dumps(alloc_hist),
        'history_json': json.dumps(history),
    }

def run_grid_and_save(out_dir="results",
                      budgets=(100,200,400,800,1600),
                      repeats=20,
                      init_shots=4,
                      batch_size=12,
                      ref_shots=200_000,
                      scenarios=None,
                      strategies=None,
                      workers=0,  # 0/1 = 串行；>1 = 并行进程数
                      seed_base=12345):
    os.makedirs(out_dir, exist_ok=True)
    runs_csv = os.path.join(out_dir, "runs.csv")
    hist_csv = os.path.join(out_dir, "history.csv")
    alloc_csv = os.path.join(out_dir, "alloc.csv")

    if scenarios is None: scenarios = list(scenario_dict().keys())
    if strategies is None: strategies = list(strategy_dict().keys())

    # 写 CSV 头
    with open(runs_csv, "w", newline='') as f:
        w = csv.writer(f)
        w.writerow(["scenario","strategy","budget","recon","repeat","seed",
                    "F_star_target","F_est_target","gap_theory","F_est_true"])
    with open(hist_csv, "w", newline='') as f:
        w = csv.writer(f)
        w.writerow(["scenario","strategy","budget","recon","repeat",
                    "shots","F_est_target","gap_theory","F_est_true","time_s"])
    with open(alloc_csv, "w", newline='') as f:
        w = csv.writer(f)
        # setting 用字符串，如 'XZ'、'YY'
        w.writerow(["scenario","strategy","budget","recon","repeat","setting","count"])

    # 生成任务列表
    tasks = []
    for scen in scenarios:
        recon = recon_for_scenario(scen)
        for strat in strategies:
            for M in budgets:
                for r in range(repeats):
                    tasks.append({
                        'scenario': scen, 'strategy': strat, 'budget': M,
                        'init_shots': init_shots, 'batch_size': batch_size,
                        'recon': recon, 'repeat_idx': r,
                        'seed_base': seed_base, 'ref_shots': ref_shots
                    })

    # 执行
    if workers and workers > 1:
        with mp.Pool(processes=workers) as pool:
            for out in pool.imap_unordered(_one_run, tasks):
                _append_outputs(out, runs_csv, hist_csv, alloc_csv)
    else:
        for t in tasks:
            out = _one_run(t)
            _append_outputs(out, runs_csv, hist_csv, alloc_csv)

    print(f"[DONE] Saved: {runs_csv}, {hist_csv}, {alloc_csv}")
    return runs_csv, hist_csv, alloc_csv

def _append_outputs(out, runs_csv, hist_csv, alloc_csv):
    # 追加 runs.csv
    with open(runs_csv, "a", newline='') as f:
        w = csv.writer(f)
        w.writerow([out['scenario'], out['strategy'], out['budget'], out['recon'],
                    out['repeat'], out['seed'],
                    f"{out['F_star_target']:.6f}",
                    f"{out['F_est_target']:.6f}",
                    f"{out['gap_theory']:.6f}",
                    f"{out['F_est_true']:.6f}"])
    # 追加 history.csv
    hist = json.loads(out['history_json'])
    with open(hist_csv, "a", newline='') as f:
        w = csv.writer(f)
        for h in hist:
            w.writerow([out['scenario'], out['strategy'], out['budget'], out['recon'],
                        out['repeat'],
                        h['shots'],
                        f"{h['F_est_target']:.6f}",
                        f"{h['gap_theory']:.6f}",
                        f"{h['F_est_true']:.6f}",
                        f"{h['time_s']:.6f}"])
    # 追加 alloc.csv
    alloc = json.loads(out['alloc_json'])
    with open(alloc_csv, "a", newline='') as f:
        w = csv.writer(f)
        for setting_str, cnt in alloc.items():
            w.writerow([out['scenario'], out['strategy'], out['budget'], out['recon'],
                        out['repeat'], setting_str, cnt])

# ---------- optional CLI ----------
if __name__ == "__main__":
    # 示例：直接批量跑一遍（可按需修改）
    # 注意：你上面已有一个 __main__ 循环；要么把旧 main 注释掉，只保留这个；要么改成用函数调用，避免重复。
    budgets = (100, 200, 400, 800)   # 预算扫描
    repeats = 20
    init_shots = 6
    batch_size = 16
    ref_shots = 200_000
    workers = max(1, mp.cpu_count()//2)  # 并行进程数（NetSquid 通常可进程并行）

    print("[RUNNING GRID] budgets:", budgets, "repeats:", repeats, "workers:", workers)
    run_grid_and_save(out_dir="results",
                      budgets=budgets, repeats=repeats,
                      init_shots=init_shots, batch_size=batch_size,
                      ref_shots=ref_shots,
                      scenarios=list(scenario_dict().keys()),
                      strategies=list(strategy_dict().keys()),
                      workers=workers,
                      seed_base=20250902)
# ================== END PATCH B ==================
