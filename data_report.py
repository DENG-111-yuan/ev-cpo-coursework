#数据概览
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# 1. 设置路径
project_root = Path(__file__).resolve().parents[1]
processed_dir = project_root / "data" / "processed"
reports_dir = project_root / "reports"
outputs_dir = project_root / "outputs"

reports_dir.mkdir(parents=True, exist_ok=True)
outputs_dir.mkdir(parents=True, exist_ok=True)


# 2. 分别读取三个数据集，统计并绘图
split_names = ["train", "validation", "test"]
records = []

fig, axes = plt.subplots(3, 1, figsize=(12, 9))

for name, ax in zip(split_names, axes):
    data = pd.read_csv(
        processed_dir / f"{name}_prices.csv",
        parse_dates=["timestamp"],
    )

    prices = data["price"]

    records.append({
        "split": name,
        "hours": len(data),
        "start": data["timestamp"].min(),
        "end": data["timestamp"].max(),
        "mean_USD_per_kWh": prices.mean(),
        "std_USD_per_kWh": prices.std(ddof=0),
        "min_USD_per_kWh": prices.min(),
        "max_USD_per_kWh": prices.max(),
        "negative_price_hours": int((prices < 0).sum()),
    })

    ax.plot(
        data["timestamp"],
        prices,
        linewidth=0.6,
    )
    ax.set_title(name)
    ax.set_ylabel("Price (USD/kWh)")
    ax.grid(alpha=0.3)
    ax.tick_params(axis="x", labelrotation=20)


# 3. 保存数据统计表
summary = pd.DataFrame(records)
summary_file = reports_dir / "data_summary.csv"

summary.to_csv(
    summary_file,
    index=False,
    encoding="utf-8-sig",
    float_format="%.12f",
)


# 4. 保存电价曲线图
axes[-1].set_xlabel("Date")
fig.suptitle("PJM-COMED hourly electricity prices")
fig.tight_layout()

figure_file = outputs_dir / "price_overview.png"
fig.savefig(figure_file, dpi=200)
plt.close(fig)


# 5. 显示结果
print(summary.to_string(index=False))
print("\n统计表已保存：", summary_file)
print("电价曲线已保存：", figure_file)