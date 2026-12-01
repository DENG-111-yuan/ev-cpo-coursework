##配置依赖
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import scipy
from scipy.linalg import solve
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


# 1. 检查数值计算和表格处理
values = np.array([1.0, 2.0, 3.0])
table = pd.DataFrame({"value": values})
assert table["value"].sum() == 6.0

solution = solve(np.eye(2), np.array([1.0, 2.0]))
assert np.allclose(solution, [1.0, 2.0])


# 2. 检查一阶、二阶自动求导
x = torch.tensor(2.0, requires_grad=True)
first = torch.autograd.grad(x ** 2, x, create_graph=True)[0]
second = torch.autograd.grad(first, x)[0]

assert first.item() == 4.0
assert second.item() == 2.0


# 3. 创建结果文件夹
output_dir = Path(__file__).resolve().parent / "outputs"
output_dir.mkdir(parents=True, exist_ok=True)


# 4. 检查绘图并保存图片
fig, ax = plt.subplots()
ax.plot(values, values ** 2, marker="o")
ax.set_xlabel("x")
ax.set_ylabel("x squared")
ax.set_title("Dependency check")

fig.savefig(output_dir / "dependency_check.png", dpi=150)
plt.close(fig)


# 5. 保存环境信息和检查结果
result = {
    "python": sys.version.split()[0],
    "python_path": sys.executable,
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "scipy": scipy.__version__,
    "matplotlib": matplotlib.__version__,
    "torch": torch.__version__,
    "first_derivative": first.item(),
    "second_derivative": second.item(),
    "status": "ALL CHECKS PASSED",
}

result_file = output_dir / "dependency_check.json"
result_file.write_text(
    json.dumps(result, indent=2),
    encoding="utf-8",
)

print(json.dumps(result, indent=2))
print("Results saved to:", output_dir)