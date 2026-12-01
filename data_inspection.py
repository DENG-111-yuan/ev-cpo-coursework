##数据检查
from pathlib import Path
import numpy as np
import pandas as pd

# 1. 定位项目根目录和原始数据
project_root = Path(__file__).resolve().parents[1]
raw_file = project_root / "data" / "raw" / "PJM_original.csv"

print("读取文件：", raw_file)

# 2. 读取 CSV，清除列名前后的空格
data = pd.read_csv(raw_file, skipinitialspace=True)
data.columns = data.columns.str.strip()

print("\n数据形状（行数，列数）：")
print(data.shape)

print("\n列名：")
print(data.columns.tolist())

print("\n前五行：")
print(data.head().to_string(index=False))


# 3. 将时间和电价转换为对应的数据类型
times = pd.to_datetime(data["Date"], errors="raise")
prices = pd.to_numeric(data["Zonal COMED price"], errors="raise")

print("\n时间范围：")
print("开始：", times.min())
print("结束：", times.max())


# 4. 检查数据完整性
print("\n各列缺失值数量：")
print(data.isna().sum())

print("\n重复时间戳数量：")
print(times.duplicated().sum())

print("\n相邻时间间隔及出现次数：")
print(times.diff().dropna().value_counts())

expected_times = pd.date_range(
    start=times.min(),
    end=times.max(),
    freq="h",
)
missing_times = expected_times.difference(pd.DatetimeIndex(times))

print("\n缺失的小时数量：")
print(len(missing_times))

print("\n非有限电价数量：")
print((~np.isfinite(prices)).sum())


# 5. 查看电价范围
print("\n电价统计（原始单位 USD/MWh）：")
print("最小值：", prices.min())
print("最大值：", prices.max())
print("负电价数量：", (prices < 0).sum())

print("\n数据读取与检查完成。")