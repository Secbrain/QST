# noise_analysis.py
import os
import argparse
import pandas as pd
import numpy as np
import math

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
        return np.nan, np.nan, np.nan, 0.0, 0
    m = float(s.mean())
    sd = float(s.std(ddof=1)) if n > 1 else 0.0
    half = t95_halfwidth(sd, n)
    return m, m - half, m + half, sd, n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_dir", required=True,
                    help="包含 runs_noise.csv 的目录")
    ap.add_argument("--out", dest="out_dir", required=True,
                    help="输出目录，保存 noise_summary.csv")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    in_path = os.path.join(args.in_dir, "runs_noise.csv")
    df = pd.read_csv(in_path)

    df = ensure_numeric(df, [
        "depol_rate", "loss_prob", "budget", "repeat",
        "F_star_target", "F_est_target",
        "gap_theory", "F_est_true", "time_s"
    ])

    group_cols = [
        "scenario", "noise_id", "depol_rate", "loss_prob",
        "strategy", "recon", "budget"
    ]

    rows = []
    for key, g in df.groupby(group_cols):
        (scenario, noise_id, depol, loss,
         strategy, recon, budget) = key

        Fm, Flo, Fhi, Fsd, Fn = mean_ci(g["F_est_true"])
        Gm, Glo, Ghi, Gsd, Gn = mean_ci(g["gap_theory"])
        Tm, Tlo, Thi, Tsd, Tn = mean_ci(g["time_s"])

        rows.append({
            "scenario": scenario,
            "noise_id": noise_id,
            "depol_rate": depol,
            "loss_prob": loss,
            "strategy": strategy,
            "recon": recon,
            "budget": int(budget),

            "F_ref_mean": Fm,
            "F_ref_ci_lo": Flo,
            "F_ref_ci_hi": Fhi,
            "F_ref_std": Fsd,

            "gap_mean": Gm,
            "gap_ci_lo": Glo,
            "gap_ci_hi": Ghi,
            "gap_std": Gsd,

            "time_mean": Tm,
            "time_ci_lo": Tlo,
            "time_ci_hi": Thi,
            "time_std": Tsd,

            "n_runs": int(Fn)
        })

    out_df = pd.DataFrame(rows).sort_values(
        ["scenario", "noise_id", "strategy", "budget"]
    )
    out_path = os.path.join(args.out_dir, "noise_summary.csv")
    out_df.to_csv(out_path, index=False)
    print("[OK] saved", out_path)

if __name__ == "__main__":
    main()
