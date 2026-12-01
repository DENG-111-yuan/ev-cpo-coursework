#数据预处理
from pathlib import Path
import pandas as pd

# 1. 设置文件路径
project_root = Path(__file__).resolve().parents[1]
raw_file = project_root / "data" / "raw" / "PJM_original.csv"
processed_dir = project_root / "data" / "processed"
processed_dir.mkdir(parents=True, exist_ok=True)

# 2. 读取原始数据
raw_data = pd.read_csv(raw_file, skipinitialspace=True)
raw_data.columns = raw_data.columns.str.strip()


# 3. 提取时间和电价，转换数据类型与单位
original_prices = pd.to_numeric(
    raw_data["Zonal COMED price"],
    errors="raise",
)

processed_data = pd.DataFrame({
    "timestamp": pd.to_datetime(raw_data["Date"], errors="raise"),
    "price": original_prices / 1000.0,
})


# 4. 保存处理后的数据
output_file = processed_dir / "prices_hourly_USD_per_kWh.csv"

processed_data.to_csv(
    output_file,
    index=False,
    encoding="utf-8",
    float_format="%.12f",
)


# 5. 显示结果，供人工核对
print("第一条电价转换示例：")
print("转换前（USD/MWh）：", original_prices.iloc[0])
print("转换后（USD/kWh）：", processed_data["price"].iloc[0])

print("\n处理后的前五行：")
print(processed_data.head().to_string(index=False))

print("\n处理后的数据形状：", processed_data.shape)
print("\n文件已保存至：", output_file)