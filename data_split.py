#数据划分
from pathlib import Path
import pandas as pd

# 1. 读取已经转换好单位的数据
project_root = Path(__file__).resolve().parents[1]
processed_dir = project_root / "data" / "processed"

input_file = processed_dir / "prices_hourly_USD_per_kWh.csv"

data = pd.read_csv(
    input_file,
    parse_dates=["timestamp"],
)


# 2. 确认时间顺序正确，没有重复时间戳
if not data["timestamp"].is_monotonic_increasing:
    raise ValueError("时间没有按先后顺序排列，请检查数据。")

if data["timestamp"].duplicated().any():
    raise ValueError("存在重复时间戳，请检查数据。")


# 3. 设置划分区间：包含起点，不包含终点
split_rules = {
    "train": ("2016-01-01", "2016-11-01", 7320),
    "validation": ("2016-11-01", "2017-01-01", 1464),
    "test": ("2017-01-01", "2018-01-01", 8760),
}

datasets = {}

for name, (start, end, expected_rows) in split_rules.items():
    mask = (
        (data["timestamp"] >= pd.Timestamp(start))
        & (data["timestamp"] < pd.Timestamp(end))
    )

    subset = data.loc[mask].copy()

    if len(subset) != expected_rows:
        raise ValueError(
            f"{name} 行数不符合预期："
            f"实际 {len(subset)}，预期 {expected_rows}"
        )

    datasets[name] = subset


# 4. 检查三个数据集的时间边界
assert (
    datasets["train"]["timestamp"].max()
    < datasets["validation"]["timestamp"].min()
)

assert (
    datasets["validation"]["timestamp"].max()
    < datasets["test"]["timestamp"].min()
)


# 5. 分别保存，并显示划分结果
for name, subset in datasets.items():
    output_file = processed_dir / f"{name}_prices.csv"

    subset.to_csv(
        output_file,
        index=False,
        encoding="utf-8",
        float_format="%.12f",
    )

    print(f"\n数据集：{name}")
    print("行数：", len(subset))
    print("开始时间：", subset["timestamp"].min())
    print("结束时间：", subset["timestamp"].max())
    print("保存位置：", output_file)

print("\n数据划分完成，行数和时间边界检查通过。")