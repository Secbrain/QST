# hyperparam_grid.py
# 扫描 init_shots 和 batch_size 的小网格，生成 runs_hyper.csv
# 用来做超参鲁棒性分析（所有场景、所有策略）。

import os
import csv
import json
import math
import time
import random
import argparse
import numpy as np

import jicheng as qexp  # 这里假设你的主代码文件叫 jicheng.py


def seed_everything(seed: int):
    import netsquid as ns
    random.seed(seed)
    np.random.seed(seed)
    ns.set_random_state(seed)


def scenario_dict():
    # 按你的函数名来
    return {
        "SingleNode": qexp.scenario_single_node,
        "TwoNodes": qexp.scenario_two_nodes,
        "LinearChain": qexp.scenario_linear_chain,
        "Star": qexp.scenario_star_topology,
        "FullMesh": qexp.scenario_full_mesh,
    }


def strategy_dict():
    return {
        "Uniform": qexp.uniform_strategy,
        "Random": qexp.random_strategy,
        "VarianceMax": qexp.variance_max_strategy,
        "InfoGain": qexp.info_gain_strategy,
        "TwoStage": qexp.two_stage_strategy,
        "Bayesian": qexp.bayesian_strategy,
    }


def choose_recon_for_scenario(scen_name: str) -> str:
    # 你之前是：SingleNode 用 linear，其它场景用 mle
    if scen_name == "SingleNode":
        return "linear"
    else:
        return "mle"


def one_run(scenario, strategy, init_shots, batch_size,
            budget, repeat_idx, ref_shots, seed_base=98765):
    """
    单次试验：固定 (scenario, strategy, init_shots, batch_size, budget, repeat)
    返回一行结果 dict，便于写 CSV。
    """
    # 生成稳定的种子（避免不同配置之间相关）
    seed = int(
        seed_base
        + 31 * repeat_idx
        + 101 * init_shots
        + 1009 * batch_size
        + 37 * hash(f"{scenario}-{strategy}") % (10**6)
    )
    seed_everything(seed)

    scen_fn = scenario_dict()[scenario]
    prep_fn, rho_true = scen_fn()
    n_qubits = len(rho_true).bit_length() - 1

    # 参考真态：用你现有的 get_reference_state（linear 重构）
    rho_star, F_star_target = qexp.get_reference_state(
        prep_fn, n_qubits, rho_true, ref_shots=ref_shots
    )

    recon = choose_recon_for_scenario(scenario)

    # 调用你现有的 run_qst
    t0 = time.time()
    res = qexp.run_qst(
        prep_fn, rho_true,
        strategy_fn=strategy_dict()[strategy],
        n_qubits=n_qubits,
        total_shots=budget,
        init_shots=init_shots,
        batch_size=batch_size,
        recon=recon
    )
    t1 = time.time()

    # 兼容不同版本的 run_qst 返回值：
    # - 如果是 (rho, F) / (rho, F, ...)，取前两个
    # - 如果只返回 rho，就自己算 F_est_target
    if isinstance(res, tuple):
        rho_est = res[0]
        F_est_target = res[1]
    else:
        rho_est = res
        F_est_target = qexp.fidelity(rho_est, rho_true)


    # 对参考态的 fidelity
    F_est_true = qexp.fidelity(rho_est, rho_star)
    gap = abs(F_est_target - F_star_target)

    return {
        "scenario": scenario,
        "strategy": strategy,
        "recon": recon,
        "init_shots": init_shots,
        "batch_size": batch_size,
        "budget": budget,
        "repeat": repeat_idx,
        "seed": seed,
        "F_star_target": F_star_target,
        "F_est_target": F_est_target,
        "gap_theory": gap,
        "F_est_true": F_est_true,
        "time_s": (t1 - t0),
    }


def run_hyper_grid(out_dir="results_hyper",
                   budgets=(100, 200, 400, 800),
                   init_list=(2, 6, 10),
                   batch_list=(8, 16, 32),
                   repeats=20,
                   ref_shots=200000):
    """
    扫描所有场景、所有策略、给定的 init_shots / batch_size / budgets。
    输出 runs_hyper.csv。
    """
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "runs_hyper.csv")

    scenarios = list(scenario_dict().keys())
    strategies = list(strategy_dict().keys())

    # 写表头
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "scenario", "strategy", "recon",
            "init_shots", "batch_size",
            "budget", "repeat", "seed",
            "F_star_target", "F_est_target",
            "gap_theory", "F_est_true", "time_s"
        ])

    total_jobs = (
        len(scenarios)
        * len(strategies)
        * len(init_list)
        * len(batch_list)
        * len(budgets)
        * repeats
    )
    job_idx = 0

    for scen in scenarios:
        for strat in strategies:
            for init_shots in init_list:
                for batch_size in batch_list:
                    for M in budgets:
                        for r in range(repeats):
                            job_idx += 1
                            print(f"[{job_idx}/{total_jobs}] "
                                  f"{scen}, {strat}, init={init_shots}, "
                                  f"batch={batch_size}, M={M}, rep={r}")
                            out = one_run(
                                scenario=scen,
                                strategy=strat,
                                init_shots=init_shots,
                                batch_size=batch_size,
                                budget=M,
                                repeat_idx=r,
                                ref_shots=ref_shots
                            )
                            with open(out_csv, "a", newline="") as f:
                                w = csv.writer(f)
                                w.writerow([
                                    out["scenario"], out["strategy"], out["recon"],
                                    out["init_shots"], out["batch_size"],
                                    out["budget"], out["repeat"], out["seed"],
                                    f"{out['F_star_target']:.6f}",
                                    f"{out['F_est_target']:.6f}",
                                    f"{out['gap_theory']:.6f}",
                                    f"{out['F_est_true']:.6f}",
                                    f"{out['time_s']:.6f}",
                                ])

    print(f"[DONE] hyper-parameter grid saved to {out_csv}")
    return out_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", dest="out_dir", default="results_hyper",
                    help="输出目录（默认 results_hyper）")
    ap.add_argument("--repeats", type=int, default=20,
                    help="每个配置重复次数（默认 20）")
    ap.add_argument("--ref_shots", type=int, default=200000,
                    help="reference-state tomography 的总 shots（默认 200k）")
    args = ap.parse_args()

    # 这里可以按需要调整网格大小
    budgets    = (100, 200, 400, 800)
    init_list  = (2, 6, 10)
    batch_list = (8, 16, 32)

    run_hyper_grid(
        out_dir=args.out_dir,
        budgets=budgets,
        init_list=init_list,
        batch_list=batch_list,
        repeats=args.repeats,
        ref_shots=args.ref_shots
    )


if __name__ == "__main__":
    main()
