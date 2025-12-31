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
        return np.nan, np.nan, np.nan, 0.0
    m = float(s.mean())
    sd = float(s.std(ddof=1)) if n > 1 else 0.0
    half = t95_halfwidth(sd, n)
    return m, m - half, m + half, sd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_dir", required=True,
                    help="dir containing runs.csv from recon grid")
    ap.add_argument("--out", dest="out_dir", required=True,
                    help="dir to save summary csv")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    runs = pd.read_csv(os.path.join(args.in_dir, "runs.csv"))
    runs = ensure_numeric(runs,
                          ["budget","repeat","F_star_target",
                           "F_est_target","gap_theory","F_est_true"])

    rows = []
    for (sc, st, recon, M), g in runs.groupby(
        ["scenario","strategy","recon","budget"]
    ):
        mF, lF, uF, sdF   = mean_ci(g["F_est_true"])
        mG, lG, uG, sdG   = mean_ci(g["gap_theory"])
        rows.append({
            "scenario": sc,
            "strategy": st,
            "recon": recon,
            "budget": M,
            "F_ref_mean": mF,
            "F_ref_ci_lo": lF,
            "F_ref_ci_hi": uF,
            "gap_mean": mG,
            "gap_ci_lo": lG,
            "gap_ci_hi": uG,
            "n_runs": len(g),
        })
    df = pd.DataFrame(rows).sort_values(
        ["scenario","budget","strategy","recon"]
    )
    out_path = os.path.join(args.out_dir, "recon_compare_summary.csv")
    df.to_csv(out_path, index=False)
    print("[OK] saved", out_path)

if __name__ == "__main__":
    main()
