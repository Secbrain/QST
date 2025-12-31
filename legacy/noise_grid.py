# noise_grid.py
# 在不同 depolarization / loss 档位下跑噪声敏感性实验

import os
import csv
import math
import time
import random
import argparse
import numpy as np

import jicheng_noise as qexp  # 你的主 QST 脚本

def seed_everything(seed: int):
    import netsquid as ns
    random.seed(seed)
    np.random.seed(seed)
    ns.set_random_state(seed)

# 定义每个场景的噪声配置列表
def noise_configs():
    """
    返回一个 dict:
      scenario -> list of {id, depol_rate, loss_prob}
    不适用的字段用 None。
    """
    return {
        "SingleNode": [
            {"id": "clean",  "depol_rate": 0.0,  "loss_prob": None},
            {"id": "mild",   "depol_rate": 0.01, "loss_prob": None},
            {"id": "strong", "depol_rate": 0.05, "loss_prob": None},
        ],
        "TwoNodes": [
            {"id": "clean",  "depol_rate": 0.0,  "loss_prob": None},
            {"id": "mild",   "depol_rate": 0.01, "loss_prob": None},
            {"id": "strong", "depol_rate": 0.03, "loss_prob": None},
        ],
        "LinearChain": [
            {"id": "mild",   "depol_rate": 0.01, "loss_prob": None},
            {"id": "default","depol_rate": 0.02, "loss_prob": None},
            {"id": "strong", "depol_rate": 0.05, "loss_prob": None},
        ],
        "FullMesh": [
            {"id": "mild",   "depol_rate": 0.01, "loss_prob": None},
            {"id": "default","depol_rate": 0.05, "loss_prob": None},
            {"id": "strong", "depol_rate": 0.10, "loss_prob": None},
        ],
        "Star": [
            {"id": "loss0",  "depol_rate": 0.0,  "loss_prob": 0.0},
            {"id": "loss2",  "depol_rate": 0.0,  "loss_prob": 0.02},
            {"id": "loss5",  "depol_rate": 0.0,  "loss_prob": 0.05},
        ],
    }

def strategies():
    return {
        "Uniform": qexp.uniform_strategy,
        "Random": qexp.random_strategy,
        "VarianceMax": qexp.variance_max_strategy,
        "InfoGain": qexp.info_gain_strategy,
        "TwoStage": qexp.two_stage_strategy,
        "Bayesian": qexp.bayesian_strategy,
    }

def choose_recon_for_scenario(scen: str) -> str:
    # 保持和你主实验一致：SingleNode 用 linear，其它用 mle
    if scen == "SingleNode":
        return "linear"
    else:
        return "mle"

def build_scenario_with_noise(scen: str, cfg: dict):
    """根据场景名和噪声配置，调用 jicheng 中对应的 scenario_*."""
    depol = cfg.get("depol_rate", None)
    loss  = cfg.get("loss_prob", None)

    if scen == "SingleNode":
        depol_rate = 0.0 if depol is None else depol
        return qexp.scenario_single_node(depol_rate=depol_rate)

    elif scen == "TwoNodes":
        depol_rate = 0.0 if depol is None else depol
        return qexp.scenario_two_nodes(depol_rate=depol_rate)

    elif scen == "LinearChain":
        depol_rate = 0.02 if depol is None else depol
        return qexp.scenario_linear_chain(depol_rate=depol_rate)

    elif scen == "FullMesh":
        depol_rate = 0.05 if depol is None else depol
        return qexp.scenario_full_mesh(depol_rate=depol_rate)

    elif scen == "Star":
        loss_prob  = 0.02 if loss  is None else loss
        depol_rate = 0.0  if depol is None else depol
        return qexp.scenario_star_topology(loss_prob=loss_prob,
                                           depol_rate=depol_rate)
    else:
        raise ValueError(f"Unknown scenario {scen}")


def one_run_noise(scenario, noise_cfg, strategy,
                  budget, repeat_idx,
                  ref_shots, seed_base=24680):
    """
    在固定场景 + 噪声档位 + 策略 + 预算 + repeat 下跑一次。
    """
    noise_id   = noise_cfg["id"]
    depol_rate = noise_cfg.get("depol_rate", None)
    loss_prob  = noise_cfg.get("loss_prob", None)

    # 稳定随机种子：包括噪声档位信息
    seed = int(
        seed_base
        + 37 * repeat_idx
        + 101 * hash(f"{scenario}-{noise_id}-{strategy}") % (10**6)
    )
    seed_everything(seed)

    # 创建带噪声的场景
    prep_fn, rho_true = build_scenario_with_noise(scenario, noise_cfg)
    n_qubits = len(rho_true).bit_length() - 1

    # 为这个噪声档位跑 reference-state tomography
    rho_star, F_star_target = qexp.get_reference_state(
        prep_fn, n_qubits, rho_true, ref_shots=ref_shots
    )

    recon = choose_recon_for_scenario(scenario)

    t0 = time.time()
    res = qexp.run_qst(
        prep_fn, rho_true,
        strategy_fn=strategies()[strategy],
        n_qubits=n_qubits,
        total_shots=budget,
        init_shots=6,    # 这里你可按主实验的设置改，比如 6
        batch_size=16,   # 同上，比如 16
        recon=recon
    )
    t1 = time.time()

    # 兼容 run_qst 返回值格式
    if isinstance(res, tuple):
        rho_est = res[0]
        F_est_target = res[1]
    else:
        rho_est = res
        F_est_target = qexp.fidelity(rho_est, rho_true)

    F_est_true = qexp.fidelity(rho_est, rho_star)
    gap = abs(F_est_target - F_star_target)

    return {
        "scenario": scenario,
        "noise_id": noise_id,
        "depol_rate": depol_rate if depol_rate is not None else "",
        "loss_prob": loss_prob if loss_prob is not None else "",
        "strategy": strategy,
        "recon": recon,
        "budget": budget,
        "repeat": repeat_idx,
        "seed": seed,
        "F_star_target": F_star_target,
        "F_est_target": F_est_target,
        "gap_theory": gap,
        "F_est_true": F_est_true,
        "time_s": t1 - t0,
    }


def run_noise_grid(out_dir="results_noise",
                   budgets=(100, 200, 400, 800),
                   repeats=20,
                   ref_shots=200_000):
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "runs_noise.csv")

    scen_list = list(noise_configs().keys())
    strat_list = list(strategies().keys())
    noise_map = noise_configs()

    # 写表头
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "scenario", "noise_id", "depol_rate", "loss_prob",
            "strategy", "recon",
            "budget", "repeat", "seed",
            "F_star_target", "F_est_target",
            "gap_theory", "F_est_true", "time_s"
        ])

    total_jobs = (
        len(scen_list)
        * sum(len(noise_map[s]) for s in scen_list)
        * len(strat_list)
        * len(budgets)
        * repeats
    )
    job_idx = 0

    for scen in scen_list:
        for cfg in noise_map[scen]:
            for strat in strat_list:
                for M in budgets:
                    for r in range(repeats):
                        job_idx += 1
                        print(f"[{job_idx}/{total_jobs}] "
                              f"{scen}, noise={cfg['id']}, {strat}, "
                              f"M={M}, rep={r}")
                        out = one_run_noise(
                            scenario=scen,
                            noise_cfg=cfg,
                            strategy=strat,
                            budget=M,
                            repeat_idx=r,
                            ref_shots=ref_shots
                        )
                        with open(out_csv, "a", newline="") as f:
                            w = csv.writer(f)
                            w.writerow([
                                out["scenario"], out["noise_id"],
                                out["depol_rate"], out["loss_prob"],
                                out["strategy"], out["recon"],
                                out["budget"], out["repeat"], out["seed"],
                                f"{out['F_star_target']:.6f}",
                                f"{out['F_est_target']:.6f}",
                                f"{out['gap_theory']:.6f}",
                                f"{out['F_est_true']:.6f}",
                                f"{out['time_s']:.6f}",
                            ])
    print(f"[DONE] noise grid saved to {out_csv}")
    return out_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", dest="out_dir", default="results_noise",
                    help="输出目录（默认 results_noise）")
    ap.add_argument("--repeats", type=int, default=3,
                    help="每个配置重复次数（默认 20）")
    ap.add_argument("--ref_shots", type=int, default=10000,
                    help="reference-state tomography 总 shots（默认 200k）")
    args = ap.parse_args()

    budgets = (100, 200, 400, 800)
    run_noise_grid(
        out_dir=args.out_dir,
        budgets=budgets,
        repeats=args.repeats,
        ref_shots=args.ref_shots
    )

if __name__ == "__main__":
    main()
