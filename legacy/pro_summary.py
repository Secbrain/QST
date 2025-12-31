# Revised processor for the actual (long) layout detected.
import pandas as pd
from pathlib import Path

in_path = Path("./analysis/summary_by_scenario_strategy_budget.csv")
out_path = Path("./processed_summary.csv")

df = pd.read_csv(in_path)

# 1) Drop duplicates so that for a given (scenario, strategy, budget) we keep only one row.
df = df.drop_duplicates(subset=["scenario", "strategy", "budget"], keep="first")

# 2) Build the "mean±std" strings
def combine(mean_col, std_col, nd=3):
    import pandas as pd

    def fmt(s):
        # 转成数值、四舍五入，并格式化成固定小数位
        vals = pd.to_numeric(df[s], errors="coerce").round(nd)
        return vals.map(lambda x: "" if pd.isna(x) else f"{x:.{nd}f}")

    m = fmt(mean_col)
    s = fmt(std_col)
    return m + "\pm" + s

df["F_est_target_combined"] = combine("F_est_target_mean", "F_est_target_std")
df["gap_combined"]         = combine("gap_mean", "gap_std")
df["F_est_ref_combined"]   = combine("F_est_ref_mean", "F_est_ref_std")

# 3) Restrict to requested budgets and columns
budgets = [100, 200, 400, 800]
df = df[df["budget"].isin(budgets)].copy()

# 4) Create wide tables for each metric
def pivot_metric(col, prefix):
    wide = df.pivot_table(index=["scenario","strategy"], columns="budget", values=col, aggfunc="first")
    # rename columns to "{budget}_{prefix}"
    wide = wide.rename(columns={b: f"{b}_{prefix}" for b in wide.columns})
    wide = wide.reset_index()
    return wide

wide_target = pivot_metric("F_est_target_combined", "F_est_target")
wide_gap    = pivot_metric("gap_combined", "gap")
wide_ref    = pivot_metric("F_est_ref_combined", "F_est_ref")

# 5) Merge the wide tables
from functools import reduce
dfs = [wide_target, wide_gap, wide_ref]
out = reduce(lambda left, right: pd.merge(left, right, on=["scenario","strategy"], how="outer"), dfs)

# 6) Order columns
first_cols = ["scenario","strategy"]
other_cols = [c for c in out.columns if c not in first_cols]
# For a predictable order: by budget then metric
def sort_key(c):
    if "_" not in c:
        return (0, c)
    b = int(c.split("_", 1)[0])
    return (b, c)
other_cols = sorted(other_cols, key=sort_key)
out = out[first_cols + other_cols]
out.to_csv(out_path, index=False)
