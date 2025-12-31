import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

tex_file = "/mnt2/jsac/analysis_recon/recon_recon_tables.tex"  # 修改成你的 tex 文件名
text = Path(tex_file).read_text()

# === 1. 分离每个表格块（包括 caption 和表体） ===
tables = re.findall(
    r"\\caption\{[^}]*?scenario\s+\\textsc\{([^}]*)\}[^}]*?budget\s*\$M\s*=\s*(\d+)[^}]*?\}.*?\\begin\{tabular\}.*?\\toprule(.*?)\\bottomrule",
    text,
    flags=re.S | re.IGNORECASE
)

data = []
for scenario, M, body in tables:
    scenario = scenario.strip()
    M = int(M)

    # 清理 LaTeX 控制符
    body = re.sub(r"\\[a-zA-Z]+\s*", "", body)
    body = body.replace("±", "pm")

    # 匹配行：Strategy & 0.851 (pm0.011) & 0.892 (pm0.017) & 0.167 (pm0.024) & 0.067 (pm0.027)
    pattern = re.compile(
        r"([A-Za-z]+)\s*&\s*([\d\.]+)\s*\(pm([\d\.]+)\)\s*&\s*([\d\.]+)\s*\(pm([\d\.]+)\)\s*&\s*([\d\.]+)\s*\(pm([\d\.]+)\)\s*&\s*([\d\.]+)\s*\(pm([\d\.]+)\)"
    )

    for m in pattern.finditer(body):
        strategy = m.group(1)
        vals = {
            "Linear_F_ref": (float(m.group(2)), float(m.group(3))),
            "MLE_F_ref": (float(m.group(4)), float(m.group(5))),
            "Linear_Gap": (float(m.group(6)), float(m.group(7))),
            "MLE_Gap": (float(m.group(8)), float(m.group(9))),
        }
        for method in ["Linear", "MLE"]:
            for metric in ["F_ref", "Gap"]:
                mean, ci = vals[f"{method}_{metric}"]
                data.append({
                    "Scenario": scenario,
                    "M": M,
                    "Strategy": strategy,
                    "Method": method,
                    "Metric": metric,
                    "Mean": mean,
                    "CI": ci
                })

df = pd.DataFrame(data)
df.to_csv("reconstruction_results.csv", index=False)
print(f"✅ 提取完成，共 {len(df)} 条记录，已保存到 reconstruction_results.csv")

if df.empty:
    raise RuntimeError("❌ 未提取到任何数据，请确认 LaTeX 文件路径或格式。")

# === 绘图 ===
sns.set_theme(style="whitegrid")

f_ref = df[df["Metric"] == "F_ref"]

# 图1: F_ref vs M (per scenario)
g = sns.FacetGrid(f_ref, col="Scenario", hue="Method", col_wrap=3, height=3.0, sharey=False)
g.map(sns.lineplot, "M", "Mean", marker="o", ci=None)
g.add_legend()
g.set_axis_labels("Budget M", "Mean Fidelity $F_{ref}$")
g.fig.suptitle("Fidelity vs Budget across Scenarios", y=1.03)
plt.tight_layout()
plt.savefig("plot_fidelity_trends.png", dpi=300)
plt.close()

# 图2: 策略总体对比
plt.figure(figsize=(8,5))
sns.barplot(
    data=f_ref,
    x="Strategy", y="Mean", hue="Method",
    ci="sd", capsize=.1
)
plt.title("Overall Reconstruction Fidelity by Strategy")
plt.ylabel("Mean Fidelity $F_{ref}$")
plt.xlabel("Strategy")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("plot_strategy_comparison.png", dpi=300)
plt.close()

# 图3: Gap vs M
gap = df[df["Metric"] == "Gap"]
g2 = sns.FacetGrid(gap, col="Scenario", hue="Method", col_wrap=3, height=3.0, sharey=False)
g2.map(sns.lineplot, "M", "Mean", marker="o", ci=None)
g2.add_legend()
g2.set_axis_labels("Budget M", "Mean Gap to Target")
g2.fig.suptitle("Gap vs Budget across Scenarios", y=1.03)
plt.tight_layout()
plt.savefig("plot_gap_trends.png", dpi=300)
plt.close()

print("✅ 图像已输出：")
print("  • plot_fidelity_trends.png")
print("  • plot_strategy_comparison.png")
print("  • plot_gap_trends.png")
