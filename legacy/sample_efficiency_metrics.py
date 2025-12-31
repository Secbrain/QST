# sample_efficiency_metrics.py
import os
import argparse
import math
import pandas as pd
import numpy as np

def ensure_numeric(df, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    return df

def t95_halfwidth(std, n):
    if n is None or n < 2 or not np.isfinite(std):
        return np.nan
    return 1.96 * std / math.sqrt(n)

def mean_ci(series):
    s = pd.to_numeric(series, errors='coerce').dropna()
    n = len(s)
    if n == 0:
        return np.nan, np.nan, np.nan, 0.0
    m = float(s.mean())
    sd = float(s.std(ddof=1)) if n > 1 else 0.0
    half = t95_halfwidth(sd, n)
    return m, m - half, m + half, sd

def compute_delta_gap(runs, deltas=(0.02,), success=0.95):
    rows = []
    for sc, gsc in runs.groupby("scenario"):
        budgets_sorted = sorted(gsc["budget"].unique())
        for st, gst in gsc.groupby("strategy"):
            for delta in deltas:
                hit_budget = np.nan
                for M in budgets_sorted:
                    gm = gst[gst["budget"] == M]
                    if gm.empty:
                        continue
                    rate = (gm["gap_theory"] <= delta).mean()
                    if rate >= success:
                        hit_budget = M
                        break
                rows.append({
                    "scenario": sc,
                    "strategy": st,
                    "delta": delta,
                    "success_threshold": success,
                    "min_budget": hit_budget
                })
    return pd.DataFrame(rows).sort_values(
        ["scenario", "delta", "min_budget", "strategy"]
    )

def compute_aug_gap(runs):
    rows = []
    for (sc, st), g in runs.groupby(["scenario", "strategy"]):
        rep_augs = []
        rep_Mmax = []
        for rep, gr in g.groupby("repeat"):
            gr = gr.sort_values("budget")
            M = gr["budget"].values
            y = gr["gap_theory"].astype(float).values
            if len(M) < 2:
                continue
            # 梯形积分
            aug = np.trapz(y, M)
            rep_augs.append(aug)
            rep_Mmax.append(M[-1])
        if not rep_augs:
            continue
        Mmax = np.median(rep_Mmax)
        m, lo, hi, sd = mean_ci(pd.Series(rep_augs))
        rows.append({
            "scenario": sc,
            "strategy": st,
            "AUG_mean": m,
            "AUG_ci_lo": lo,
            "AUG_ci_hi": hi,
            "AUG_std": sd,
            "Mmax_typical": Mmax,
            "AUG_norm_mean": m / Mmax if Mmax > 0 else np.nan
        })
    return pd.DataFrame(rows).sort_values(["scenario", "AUG_mean"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_dir", required=True,
                    help="input dir containing runs.csv")
    ap.add_argument("--out", dest="out_dir", required=True,
                    help="output dir for metrics csv")
    ap.add_argument("--deltas", nargs="+", type=float, default=[0.02],
                    help="delta list for M_delta")
    ap.add_argument("--success", type=float, default=0.95,
                    help="success prob threshold for M_delta")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    runs_path = os.path.join(args.in_dir, "runs.csv")
    runs = pd.read_csv(runs_path)
    runs = ensure_numeric(
        runs,
        ["budget", "repeat", "gap_theory", "F_star_target",
         "F_est_target", "F_est_true"]
    )

    # δ-gap shot complexity
    df_delta = compute_delta_gap(runs, deltas=args.deltas,
                                 success=args.success)
    df_delta.to_csv(
        os.path.join(args.out_dir, "delta_gap_shot_complexity.csv"),
        index=False
    )

    # AUG
    df_aug = compute_aug_gap(runs)
    df_aug.to_csv(
        os.path.join(args.out_dir, "aug_gap.csv"),
        index=False
    )

    print("[OK] Saved:",
          os.path.join(args.out_dir, "delta_gap_shot_complexity.csv"),
          "and",
          os.path.join(args.out_dir, "aug_gap.csv"))

if __name__ == "__main__":
    main()
