#环境验证：完整停车过程及离站未达标代价
from pathlib import Path
import numpy as np
from cmdp_no_class import create_env, reset, step, episode_result


def check_episode(price_file):
    env = create_env(price_file)

    # 场景1：立即充电，到24kWh后保持不充不放。
    state = reset(env, 42, 56, 12.0)
    costs = []
    actions = []
    while not env["done"]:
        action = min(env["config"].max_charge_energy,
                     max(env["config"].energy_target - state[0], 0.0)) # 如果没充满，就按最大功率充；如果充满了，就充0
        state, reward, cost, done, info = step(env, action)
        costs.append(cost)
        actions.append(info["executed_action"])

    result = episode_result(env)
    expected_net_cost = 6.0 * (env["prices"][42] + env["prices"][43])
    assert len(actions) == 14, "停车过程的动作次数错误"
    np.testing.assert_allclose(actions, [6.0, 6.0] + [0.0] * 12) #验证动作序列必须是：[6.0, 6.0, 0, 0, ..., 0]（前两步充6度，后面12步全是0）。
    assert env["t"] == env["T"] == 14 and env["done"] is True
    assert np.isclose(result["terminal_energy_kWh"], 24.0)
    np.testing.assert_allclose(costs, 0.0)
    assert result["discounted_cost"] == 0.0
    assert np.isclose(result["net_cost_USD"], expected_net_cost)

    print("场景1：立即充电")
    print("执行动作：", actions)
    print("动作次数：", len(actions))
    print("离站电量：", result["terminal_energy_kWh"])
    print("净购电费用：", result["net_cost_USD"])
    print("折扣累计约束代价：", result["discounted_cost"])
    print("场景1检查通过。")

    # 场景2：故意始终不充电，用来检查离站电量误差。
    state = reset(env, 42, 56, 12.0)
    costs = []
    while not env["done"]:
        state, reward, cost, done, info = step(env, 0.0) # 永远执行动作0
        costs.append(cost)

    result = episode_result(env)
    expected_cost = env["config"].gamma ** 14 * 12.0
    np.testing.assert_allclose(costs, [0.0] * 13 + [12.0])
    assert np.isclose(result["terminal_energy_kWh"], 12.0) #离站时电量没达标，约束代价
    assert np.isclose(result["discounted_cost"], expected_cost)
    assert result["net_cost_USD"] == 0.0 #没充电，奖励（购电成本）为0

    print("\n场景2：始终不充电")
    print("每步状态代价：", costs)
    print("离站电量：", result["terminal_energy_kWh"])
    print("折扣累计约束代价：", result["discounted_cost"])
    print("手算预期：", expected_cost)
    print("场景2检查通过。")
    print("\n完整停车过程与离站约束检查通过。")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    check_episode(project_root / "data" / "processed" / "train_prices.csv")