import os
import argparse
import pandas as pd
import numpy as np
import ast


def compute_alloc_mean(alloc_csv, out_csv, budget=None):
    """
    从 alloc.csv 计算每个 (scenario,strategy,recon,budget) 配置下，
    各个测量 setting 的平均分配比例（合并所有 repeats）。

    输出 alloc_mean_fraction.csv 列：
      scenario, strategy, recon, budget,
      setting, frac, n_qubits, axis1, axis2
    """
    out_dir = os.path.dirname(out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(alloc_csv)

    # 兼容没有 recon 列的旧版本
    if "recon" not in df.columns:
        df["recon"] = "NA"

    # budget 过滤：如果用户指定就过滤，否则用全局最大 budget
    if budget is not None:
        df = df[df["budget"] == budget]
    else:
        max_budget = df["budget"].max()
        df = df[df["budget"] == max_budget]

    # 把 count 转成数值
    df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(0).astype(float)

    # 聚合：对所有 repeats，把相同 (scenario,strategy,recon,budget,setting) 的 count 累加
    g = (
        df.groupby(
            ["scenario", "strategy", "recon", "budget", "setting"],
            as_index=False
        )["count"].sum()
        .rename(columns={"count": "total_count"})
    )

    # 对每个 (scenario,strategy,recon,budget) 归一化成分数
    g["sum_total"] = g.groupby(
        ["scenario", "strategy", "recon", "budget"]
    )["total_count"].transform("sum")

    g["frac"] = g["total_count"] / g["sum_total"]

    # 解析 setting 字符串：一般是 "('X', 'Z')" 这样的
    def parse_axes(s):
        try:
            t = ast.literal_eval(s)
            # 可能是一维 ("X",)，也可能二维 ("X","Z")
            if isinstance(t, tuple):
                return list(t)
            elif isinstance(t, list):
                return t
            else:
                return [str(t)]
        except Exception:
            return [str(s)]

    g["axes"] = g["setting"].apply(parse_axes)
    g["n_qubits"] = g["axes"].apply(len)
    g["axis1"] = g["axes"].apply(lambda xs: xs[0] if len(xs) >= 1 else None)
    g["axis2"] = g["axes"].apply(lambda xs: xs[1] if len(xs) >= 2 else None)

    # 只保留我们关心的列
    out_cols = [
        "scenario", "strategy", "recon", "budget",
        "setting", "frac", "n_qubits", "axis1", "axis2"
    ]
    g[out_cols].to_csv(out_csv, index=False)
    print(f"[OK] saved mean allocation fractions to {out_csv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alloc", required=True,
                    help="path to alloc.csv")
    ap.add_argument("--out", required=True,
                    help="output path for alloc_mean_fraction.csv")
    ap.add_argument("--budget", type=int, default=None,
                    help="which budget to use (default: max budget in alloc.csv)")
    args = ap.parse_args()

    compute_alloc_mean(args.alloc, args.out, budget=args.budget)


if __name__ == "__main__":
    main()
