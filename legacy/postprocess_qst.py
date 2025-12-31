# postprocess_qst.py
# Read runs.csv, history.csv, alloc.csv and produce summary CSVs + plots.
# Usage:
#   python3 postprocess_qst.py --in results --out analysis --deltas 0.02 0.01 --success 0.95

import os
import argparse
import json
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict

# -------------------- utils --------------------

def ensure_numeric(df, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    return df

def t95_halfwidth(std, n):
    if n is None or n < 2 or not np.isfinite(std):
        return np.nan
    # 近似用 1.96；小样本更精细可换 scipy.stats.t.ppf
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

def snake(s):  # safe filename chunk
    return str(s).replace(" ", "_")

def scenario_qubit_count_from_alloc(alloc_df, scenario):
    # 估 n by the length of 'setting' in alloc for this scenario
    subset = alloc_df[alloc_df['scenario'] == scenario]
    if subset.empty:
        return None
    # find first non-null setting
    for v in subset['setting'].dropna().values:
        return len(str(v))
    return None

# -------------------- readers --------------------

def read_all(in_dir):
    runs = pd.read_csv(os.path.join(in_dir, "runs.csv"))
    hist = pd.read_csv(os.path.join(in_dir, "history.csv"))
    alloc = pd.read_csv(os.path.join(in_dir, "alloc.csv"))
    # enforce dtypes
    runs = ensure_numeric(runs, ["budget","repeat","seed","F_star_target","F_est_target","gap_theory","F_est_true"])
    hist = ensure_numeric(hist, ["budget","repeat","shots","F_est_target","gap_theory","F_est_true","time_s"])
    alloc = ensure_numeric(alloc, ["budget","repeat","count"])
    return runs, hist, alloc

# -------------------- summaries --------------------

def make_summary_tables(runs, out_dir):
    """
    Summary by (scenario, strategy, budget): mean ± 95% CI for F_est_target, gap, F_est_true
    """
    rows = []
    for (sc, st, M), g in runs.groupby(["scenario","strategy","budget"]):
        m1, l1, u1, sd1 = mean_ci(g["F_est_target"])
        m2, l2, u2, sd2 = mean_ci(g["gap_theory"])
        m3, l3, u3, sd3 = mean_ci(g["F_est_true"])
        rows.append({
            "scenario": sc, "strategy": st, "budget": M, "n_runs": len(g),
            "F_est_target_mean": m1, "F_est_target_ci_lo": l1, "F_est_target_ci_hi": u1, "F_est_target_std": sd1,
            "gap_mean": m2, "gap_ci_lo": l2, "gap_ci_hi": u2, "gap_std": sd2,
            "F_est_ref_mean": m3, "F_est_ref_ci_lo": l3, "F_est_ref_ci_hi": u3, "F_est_ref_std": sd3
        })
    df = pd.DataFrame(rows).sort_values(["scenario","budget","strategy"])
    out = os.path.join(out_dir, "summary_by_scenario_strategy_budget.csv")
    df.to_csv(out, index=False)
    return df

def make_winners_tables(summary_df, out_dir):
    # min gap winners per (scenario, budget)
    rows_min_gap, rows_max_ref = [], []
    for (sc, M), g in summary_df.groupby(["scenario","budget"]):
        g_min = g.loc[g["gap_mean"].idxmin()]
        rows_min_gap.append({
            "scenario": sc, "budget": M,
            "strategy_min_gap": g_min["strategy"],
            "min_gap": g_min["gap_mean"]
        })
        g_max = g.loc[g["F_est_ref_mean"].idxmax()]
        rows_max_ref.append({
            "scenario": sc, "budget": M,
            "strategy_max_Festref": g_max["strategy"],
            "max_Festref": g_max["F_est_ref_mean"]
        })
    pd.DataFrame(rows_min_gap).to_csv(os.path.join(out_dir, "winners_min_gap_by_scenario_budget.csv"), index=False)
    pd.DataFrame(rows_max_ref).to_csv(os.path.join(out_dir, "winners_max_fref_by_scenario_budget.csv"), index=False)

def make_reference_table(runs, out_dir):
    rows = []
    for sc, g in runs.groupby("scenario"):
        m, l, u, sd = mean_ci(g["F_star_target"])
        rows.append({"scenario": sc, "F_star_target_mean": m, "F_star_target_ci_lo": l, "F_star_target_ci_hi": u, "F_star_target_std": sd})
    df = pd.DataFrame(rows).sort_values("scenario")
    df.to_csv(os.path.join(out_dir, "ref_fid_by_scenario.csv"), index=False)
    return df

def make_delta_gap_shot_complexity(runs, out_dir, deltas=(0.02,), success=0.95):
    """
    For each (scenario, strategy), find minimal budget whose success rate >= success
    where success = P(gap <= delta)
    """
    rows = []
    for sc, gsc in runs.groupby("scenario"):
        budgets_sorted = sorted(gsc["budget"].unique())
        for st, gst in gsc.groupby("strategy"):
            for delta in deltas:
                hit_budget = np.nan
                for M in budgets_sorted:
                    gm = gst[gst["budget"]==M]
                    if gm.empty:
                        continue
                    rate = (gm["gap_theory"] <= delta).mean()
                    if rate >= success:
                        hit_budget = M
                        break
                rows.append({"scenario": sc, "strategy": st, "delta": delta, "success_threshold": success, "min_budget": hit_budget})
    df = pd.DataFrame(rows).sort_values(["scenario","delta","min_budget","strategy"])
    df.to_csv(os.path.join(out_dir, "delta_gap_shot_complexity.csv"), index=False)
    return df

def make_aug_gap(runs, out_dir):
    """
    AUG = integral_0^{Mmax} gap(M) dM, approximated by trapezoids over available budgets.
    We compute per-repeat AUG then average across repeats.
    """
    rows = []
    for (sc, st), g in runs.groupby(["scenario","strategy"]):
        rep_groups = g.groupby("repeat")
        rep_augs = []
        rep_Mmax = []
        for r, gr in rep_groups:
            gr = gr.sort_values("budget")
            M = gr["budget"].values
            y = gr["gap_theory"].astype(float).values
            if len(M) < 2:
                continue
            aug = np.trapz(y, M)
            rep_augs.append(aug)
            rep_Mmax.append(M[-1])
        if len(rep_augs) == 0:
            continue
        Mmax = np.median(rep_Mmax)  # typical max
        m, l, u, sd = mean_ci(pd.Series(rep_augs))
        rows.append({
            "scenario": sc, "strategy": st, "AUG_mean": m, "AUG_ci_lo": l, "AUG_ci_hi": u, "AUG_std": sd,
            "Mmax_typical": Mmax, "AUG_norm_mean": m / Mmax if Mmax>0 else np.nan
        })
    df = pd.DataFrame(rows).sort_values(["scenario","AUG_mean"])
    df.to_csv(os.path.join(out_dir, "aug_gap.csv"), index=False)
    return df

# -------------------- curves from history --------------------

def make_convergence_curves(hist, runs, out_dir):
    """
    For each scenario, take the largest budget present per (scenario,strategy),
    aggregate history at that budget across repeats: shots -> mean ± 95% CI for gap and F_est_ref.
    Save per-scenario curve CSVs to out_dir (one file per scenario).
    """
    # map largest budget per (scenario, strategy)
    maxM = runs.groupby(["scenario","strategy"])["budget"].max().reset_index()
    hist = hist.merge(maxM, on=["scenario","strategy","budget"], how="inner")

    for sc, gsc in hist.groupby("scenario"):
        rows = []
        for (st), gst in gsc.groupby(["strategy"]):
            # aggregate by shots
            for shots, gshots in gst.groupby("shots"):
                m_gap, l_gap, u_gap, _ = mean_ci(gshots["gap_theory"])
                m_fr, l_fr, u_fr, _ = mean_ci(gshots["F_est_true"])
                rows.append({
                    "scenario": sc, "strategy": st, "shots": shots,
                    "gap_mean": m_gap, "gap_ci_lo": l_gap, "gap_ci_hi": u_gap,
                    "F_est_ref_mean": m_fr, "F_est_ref_ci_lo": l_fr, "F_est_ref_ci_hi": u_fr
                })
        df = pd.DataFrame(rows).sort_values(["strategy","shots"])
        out = os.path.join(out_dir, f"curves_Mmax_{snake(sc)}.csv")
        df.to_csv(out, index=False)

# -------------------- allocation histograms --------------------

def make_allocation_stats(alloc, out_dir):
    """
    For each (scenario,strategy,budget,setting): mean±CI of fraction across repeats.
    """
    # compute fractions per episode
    # total shots per episode = sum count over settings
    totals = alloc.groupby(["scenario","strategy","budget","repeat"])["count"].sum().rename("total_count").reset_index()
    merged = alloc.merge(totals, on=["scenario","strategy","budget","repeat"])
    merged["fraction"] = merged["count"] / merged["total_count"].replace(0,np.nan)

    rows = []
    for (sc, st, M, setting), g in merged.groupby(["scenario","strategy","budget","setting"]):
        m, l, u, sd = mean_ci(g["fraction"])
        rows.append({
            "scenario": sc, "strategy": st, "budget": M, "setting": setting,
            "mean_fraction": m, "ci_lo": l, "ci_hi": u, "std": sd
        })
    df = pd.DataFrame(rows).sort_values(["scenario","strategy","budget","setting"])
    df.to_csv(os.path.join(out_dir, "alloc_mean_fraction.csv"), index=False)
    return df

# -------------------- plotting --------------------

def plot_gap_vs_budget(summary_df, out_dir):
    plt.rcParams.update({"font.size": 15})
    for sc, gsc in summary_df.groupby("scenario"):
        plt.figure()
        for st, gst in gsc.groupby("strategy"):
            x = gst["budget"].values
            y = gst["gap_mean"].values
            ylo = gst["gap_ci_lo"].values
            yhi = gst["gap_ci_hi"].values
            plt.plot(x, y, marker='o', label=st)
            plt.fill_between(x, ylo, yhi, alpha=0.2)
        plt.xlabel("Shots (budget)")
        plt.ylabel("Gap to theoretical fidelity")
        #plt.ylim(0.8, 1.05)
        plt.title(f"Gap vs. Budget - {sc}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"plot_gap_vs_budget_{snake(sc)}.png"), dpi=180)
        plt.close()

def plot_fref_vs_budget(summary_df, out_dir):
    for sc, gsc in summary_df.groupby("scenario"):
        plt.figure()
        for st, gst in gsc.groupby("strategy"):
            x = gst["budget"].values
            y = gst["F_est_ref_mean"].values
            ylo = gst["F_est_ref_ci_lo"].values
            yhi = gst["F_est_ref_ci_hi"].values
            plt.plot(x, y, marker='o', label=st)
            plt.fill_between(x, ylo, yhi, alpha=0.2)
        plt.xlabel("Shots (budget)")
        plt.ylabel(r"$F_{\mathrm{est,ref}}$")
        plt.ylim(0.0, 1.05)
        plt.title(f"Reconstruction Fidelity vs. Budget - {sc}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"plot_fref_vs_budget_{snake(sc)}.png"), dpi=180)
        plt.close()

def plot_convergence_curves(curves_dir, out_dir):
    plt.rcParams.update({"font.size": 15})
    # read all curves_Mmax_*.csv
    for fname in os.listdir(curves_dir):
        if not fname.startswith("curves_Mmax_") or not fname.endswith(".csv"):
            continue
        df = pd.read_csv(os.path.join(curves_dir, fname))
        sc = df["scenario"].iloc[0] if not df.empty else fname
        # GAP
        plt.figure()
        for st, gst in df.groupby("strategy"):
            x = gst["shots"].values
            y = gst["gap_mean"].values
            ylo = gst["gap_ci_lo"].values
            yhi = gst["gap_ci_hi"].values
            plt.plot(x, y, label=st[2:-3])
            plt.fill_between(x, ylo, yhi, alpha=0.15)
        plt.xlabel("Shots")
        plt.ylabel("Gap to theory")
        plt.ylim(0, 0.14)
        #plt.title(f"Convergence (Gap) - {sc} @ Mmax")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"plot_convergence_gap_Mmax_{snake(sc)}.png"), dpi=180)
        plt.close()

        # F_est_ref
        plt.figure()
        for st, gst in df.groupby("strategy"):
            x = gst["shots"].values
            y = gst["F_est_ref_mean"].values
            ylo = gst["F_est_ref_ci_lo"].values
            yhi = gst["F_est_ref_ci_hi"].values
            plt.plot(x, y, label=st[2:-3])
            plt.fill_between(x, ylo, yhi, alpha=0.15)
        plt.xlabel("Shots")
        plt.ylabel(r"$F_{\mathrm{ref}}$")
        plt.yticks([0.8, 0.85, 0.9, 0.95, 1.0])
        plt.ylim(0.8, 1.0)
        #plt.title(f"Convergence (Fidelity) - {sc} @ Mmax")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"plot_convergence_fref_Mmax_{snake(sc)}.png"), dpi=180)
        plt.close()

def plot_allocation_heatmaps(alloc_mean_df, out_dir, alloc_raw_df):
    """
    For largest budget per (scenario,strategy), plot allocation heatmap (n=2) or bars (n=1).
    """
    # find largest budget per (scenario, strategy)
    max_budgets = alloc_mean_df.groupby(["scenario","strategy"])["budget"].max().reset_index()
    df = alloc_mean_df.merge(max_budgets, on=["scenario","strategy","budget"], how="inner")

    order = ['X','Y','Z']
    plt.rcParams.update({"font.size": 15})
    for (sc, st), g in df.groupby(["scenario","strategy"]):
        # infer n from raw alloc
        n = scenario_qubit_count_from_alloc(alloc_raw_df, sc)
        if n is None:
            continue

        if n == 1:
            # bar plot for X,Y,Z
            sub = {ax:0.0 for ax in order}
            for _, row in g.iterrows():
                setting = str(row["setting"])
                if setting in sub:
                    sub[setting] = row["mean_fraction"]
            xs = order
            ys = [sub[a] for a in xs]
            plt.figure(figsize=(3, 3))
            plt.bar(xs, ys)
            plt.ylim(0, 1.0)
            #plt.title(f"{sc}, {st}")
            plt.ylabel("Mean fraction")
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, f"plot_alloc_{snake(sc)}_{snake(st)}.png"), dpi=180)
            plt.close()

        elif n == 2:
            #continue
            # heatmap 3x3 over (first, second) axes in order X,Y,Z
            grid = np.zeros((3,3), dtype=float)
            for _, row in g.iterrows():
                s = str(row["setting"])
                if len(s) != 2:
                    continue
                i = order.index(s[0])
                j = order.index(s[1])
                grid[i,j] = row["mean_fraction"]
            plt.figure(figsize=(3, 3))
            plt.imshow(grid, vmin=0, vmax=max(1e-6, 0.16), origin='upper')
            plt.xticks(range(3), order)
            plt.yticks(range(3), order)
            plt.colorbar(label="Mean fraction")
            #plt.title(f"{sc}, {st}")
            plt.xlabel("Qubit 2 axis")
            plt.ylabel("Qubit 1 axis")
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, f"plot_alloc_heat_{snake(sc)}_{snake(st)}.png"), dpi=180)
            plt.close()
            break

        else:
            # n>2: skip plotting (可自行扩展)
            continue

# -------------------- main --------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_dir", required=True, help="Input dir containing runs.csv, history.csv, alloc.csv")
    ap.add_argument("--out", dest="out_dir", required=True, help="Output dir for derived CSVs and plots")
    ap.add_argument("--deltas", nargs="+", type=float, default=[0.02], help="Delta list for shot complexity")
    ap.add_argument("--success", type=float, default=0.95, help="Success threshold for shot complexity")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    runs, hist, alloc = read_all(args.in_dir)

    '''
    # 1) summary tables
    summary = make_summary_tables(runs, args.out_dir)
    make_winners_tables(summary, args.out_dir)
    make_reference_table(runs, args.out_dir)
    '''

    # 2) delta-gap shot complexity & AUG
    #make_delta_gap_shot_complexity(runs, args.out_dir, deltas=args.deltas, success=args.success)
    #make_aug_gap(runs, args.out_dir)

    # 3) convergence curves at Mmax
    #make_convergence_curves(hist, runs, args.out_dir)

    # 4) allocation stats
    alloc_mean = make_allocation_stats(alloc, args.out_dir)

    out = os.path.join(args.out_dir, "summary_by_scenario_strategy_budget.csv")
    summary = pd.read_csv(out)
    # 5) plots
    #plot_gap_vs_budget(summary, args.out_dir)
    #plot_fref_vs_budget(summary, args.out_dir)
    plot_convergence_curves(args.out_dir, args.out_dir)
    #plot_allocation_heatmaps(alloc_mean, args.out_dir, alloc)

    print("[OK] Derived CSVs and plots saved to:", args.out_dir)

if __name__ == "__main__":
    main()
