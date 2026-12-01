##CMDP的单元测试脚本，验证环境代码中的物理逻辑、经济计算和时间推进是否完全正确
from pathlib import Path
import numpy as np
from cmdp_no_class import create_env, reset, step

# 读取电价并创建环境字典
project_root = Path(__file__).resolve().parents[1]
price_file = project_root / "data" / "processed" / "train_prices.csv"
env = create_env(price_file)

# 初始化：停车14小时，初始电量12kWh
state = reset(env, 42, 56, 12.0)

assert state.shape == (25,), "初始状态维度错误"
assert state[0] == 12.0, "初始电量错误"

np.testing.assert_allclose(
    state[1:],
    env["prices"][19:43], #窗口是左闭右开区间，从43开始往前看24小时
)

print("初始状态维度：", state.shape)
print("初始电量：", state[0])
print("停车总步数：", env["T"])


# 执行一次充电动作
price = float(env["prices"][42]) # 获取当前时刻的真实电价
next_state, reward, cost, done, info = step(env, 6.0)

# 与手算结果核对
assert next_state.shape == (25,), "下一状态维度错误"
assert np.isclose(env["energy"], 18.0), "电量更新错误"
assert np.isclose(reward, -6.0 * price), "奖励计算错误"
assert cost == 0.0, "合法中间状态的约束代价应为0"
assert env["t"] == 1, "时间推进错误"
assert done is False, "第一步不应结束停车过程"

# 执行一步后，价格时间窗口应该变为索引20至43
np.testing.assert_allclose(
    next_state[1:],
    env["prices"][20:44],
)

print("\n本次电价：", price)
print("执行动作：", info["executed_action"])
print("更新后的电量：", env["energy"])
print("本步奖励：", reward)
print("新状态约束代价：", cost)
print("当前相对时刻：", env["t"])
print("是否离站：", done)

print("\n单步环境检查通过。")