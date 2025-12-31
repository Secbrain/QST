import os
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def load_alloc_mean(path):
    df = pd.read_csv(path)
    # 过滤掉不是 X/Y/Z 的（理论上不会有，但以防万一）
    df = df[df["axis1"].isin(["X", "Y", "Z"])]
    df.loc[df["n_qubits"] > 1, "axis2"] = df.loc[df["n_qubits"] > 1, "axis2"].where(
        df["axis2"].isin(["X", "Y", "Z"]), np.nan
    )
    return df


def plot_single_node_bars(df, out_dir, scenario="SingleNode"):
    """
    SingleNode：对每个策略画一次条形图：
      x 轴是 X/Y/Z，y 轴是 frac。
    """
    os.makedirs(out_dir, exist_ok=True)
    d = df[(df["scenario"] == scenario) & (df["n_qubits"] == 1)]

    if d.empty:
        print(f"[WARN] no data for scenario={scenario}")
        return

    strategies = sorted(d["strategy"].unique())
    axes_order = ["X", "Y", "Z"]

    for strat in strategies:
        sub = d[d["strategy"] == strat]
        # 计算每个轴的总分配比例（这里多 recon/budget 会自动融合）
        frac_by_axis = sub.groupby("axis1")["frac"].sum()
        fracs = [frac_by_axis.get(a, 0.0) for a in axes_order]

        plt.figure()
        x = np.arange(len(axes_order))
        plt.bar(x, fracs)
        plt.xticks(x, axes_order)
        plt.ylim(0, 1.0)
        plt.ylabel("Fraction of shots")
        plt.title(f"{scenario} – {strat}")

        fname = os.path.join(out_dir, f"alloc_{scenario}_{strat}_bars.png")
        plt.tight_layout()
        plt.savefig(fname, dpi=300)
        plt.close()
        print(f"[OK] saved {fname}")


def plot_twoqubit_heatmaps(df, out_dir,
                           scenarios=None,
                           strategies=None):
    """
    对 n_qubits=2 的场景绘制 3x3 heatmap:
      行：axis1 = X/Y/Z
      列：axis2 = X/Y/Z
      值：frac（测量分配比例）
    """
    os.makedirs(out_dir, exist_ok=True)

    d = df[df["n_qubits"] == 2]
    if d.empty:
        print("[WARN] no 2-qubit allocation data")
        return

    all_scen = sorted(d["scenario"].unique())
    all_strat = sorted(d["strategy"].unique())

    if not scenarios:
        scenarios = all_scen
    if not strategies:
        strategies = all_strat

    axes_order = ["X", "Y", "Z"]
    idx_axis = {a: i for i, a in enumerate(axes_order)}

    for sc in scenarios:
        for st in strategies:
            sub = d[(d["scenario"] == sc) & (d["strategy"] == st)]
            if sub.empty:
                continue

            # 对给定 scenario+strategy，把所有 recon/budget 的分配比例合并
            # frac 已经是归一化过的，这里 sum 后再归一化一次以防多个配置叠加
            sub = sub.copy()
            # 合并所有 setting (= axis1,axis2)
            g = sub.groupby(["axis1", "axis2"])["frac"].sum().reset_index()
            total = g["frac"].sum()
            if total > 0:
                g["frac"] = g["frac"] / total

            mat = np.zeros((3, 3), dtype=float)
            for _, row in g.iterrows():
                a1, a2 = row["axis1"], row["axis2"]
                if a1 in idx_axis and a2 in idx_axis:
                    i, j = idx_axis[a1], idx_axis[a2]
                    mat[i, j] = row["frac"]

            plt.figure()
            im = plt.imshow(mat, origin="lower", aspect="equal")
            plt.xticks(np.arange(3), axes_order)
            plt.yticks(np.arange(3), axes_order)
            plt.xlabel("Second qubit basis")
            plt.ylabel("First qubit basis")
            plt.title(f"{sc} – {st}")
            plt.colorbar(im, label="Fraction of shots")

            fname = os.path.join(out_dir, f"alloc_{sc}_{st}_heatmap.png")
            plt.tight_layout()
            plt.savefig(fname, dpi=300)
            plt.close()
            print(f"[OK] saved {fname}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alloc-mean", required=True,
                    help="path to alloc_mean_fraction.csv")
    ap.add_argument("--out", required=True,
                    help="output directory for figures")
    args = ap.parse_args()

    df = load_alloc_mean(args.alloc_mean)

    # 1) SingleNode 条形图
    plot_single_node_bars(df, os.path.join(args.out, "SingleNode_bars"),
                          scenario="SingleNode")

    # 2) 2-qubit 场景 heatmap
    plot_twoqubit_heatmaps(df, os.path.join(args.out, "TwoQ_heatmaps"))


if __name__ == "__main__":
    main()
