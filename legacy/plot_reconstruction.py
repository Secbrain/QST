import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("reconstruction_results.csv")
sns.set_theme(style="whitegrid")

# ---- 聚合不同策略的平均表现 ----
agg = (
    df[df["Metric"] == "F_ref"]
    .groupby(["Scenario", "M", "Method"], as_index=False)
    .Mean.agg("mean")
)
# ↑ 如果报错就用：.agg({"Mean": "mean"}) 改成 agg({"Mean": "mean"})

# === 图 1: 汇总趋势图 (所有场景合并) ===
plt.figure(figsize=(7,5))
sns.lineplot(data=agg, x="M", y="Mean", hue="Method", marker="o", errorbar="sd")
plt.title("Overall Reconstruction Fidelity vs Budget (Averaged over Scenarios)")
plt.ylabel("Mean Fidelity $F_{ref}$")
plt.xlabel("Budget M")
plt.tight_layout()
plt.savefig("summary_trend.png", dpi=300)
plt.close()

# === 图 2: MLE 提升幅度热力图 ===
pivot = (
    agg.pivot_table(index="Scenario", columns=["M","Method"], values="Mean")
)
pivot["Δ(MLE-Linear)_100"] = pivot[(100, "MLE")] - pivot[(100, "Linear")]
pivot["Δ(MLE-Linear)_400"] = pivot[(400, "MLE")] - pivot[(400, "Linear")]
pivot["Δ(MLE-Linear)_800"] = pivot[(800, "MLE")] - pivot[(800, "Linear")]
heat = pivot[[c for c in pivot.columns if "Δ" in c]]

plt.figure(figsize=(6,3))
sns.heatmap(heat, annot=True, cmap="YlGnBu", cbar_kws={"label": "Δ Fidelity"})
plt.title("Improvement of MLE over Linear across Scenarios")
plt.xlabel("Budget M")
plt.ylabel("Scenario")
plt.tight_layout()
plt.savefig("mle_gain_heatmap.png", dpi=300)
plt.close()
