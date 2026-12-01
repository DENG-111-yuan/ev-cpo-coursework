##单车充放电调度模型
#1. 时间步长为1小时，一次episode对应一次停车过程。
#2. 采用理想无损充放电模型，忽略能量转换损耗。
#3. 状态为当前电量和截至当前时刻的24个小时电价：s_t = [E_t, P_(t-23), ..., P_t]，状态维度为25。
#4. 动作为每小时与电网交换的电量：a_t属于[-6, 6]，单位为kWh。正值表示充电，负值表示放电，零表示不充不放。
#5. 电池能量更新：E_(t+1) = E_t + a_t。
#6. 每次动作后时间推进1小时，并更新价格历史窗口。
#7. 到达次日离开时刻后，检查离站电量并结束episode。
#8. 奖励为 r_t = -a_t * P_t。
#9. 状态约束代价
   #停车期间，即0 <= t < T：c_t = max(2.4-E_t, E_t-24, 0)。
   #离站时刻，即t = T：c_T = abs(E_T-24)。约束代价单位为kWh。离站时只计算离站电量误差，不重复叠加中间越界代价。
#10. 时间索引
# 一次停车共执行T次动作，动作时刻为0到T-1。E_t表示执行第t次动作之前的电量。执行动作后得到E_(t+1)。  E_T是执行完最后一次动作后的离站电量。初始电量在合法范围内，因此c_0=0。
#11. 经济目标
#最大化策略的期望折扣累计奖励：J_R(pi) = E_pi[sum(t=0到T-1, gamma^t * r_t)]。
#12. 安全约束
    #限制策略的期望折扣累计约束代价：J_C(pi) = E_pi[sum(t=0到T, gamma^t * c_t)]<= cost_limit。gamma=0.995，cost_limit=0.1 kWh。

import numpy as np
import pandas as pd
from config import EVConfig


def create_env(price_file, config=None):
    config = EVConfig() if config is None else config #参数使用说明
    data = pd.read_csv(price_file, parse_dates=["timestamp"])
    prices = data["price"].to_numpy(dtype=float)
    if not np.isfinite(prices).all():
        raise ValueError("电价中存在非有限数值。")
    if not data["timestamp"].diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError("电价必须连续且时间间隔为1小时。")
    if config.time_step_hours != 1.0:
        raise ValueError("当前实现的时间步长必须为1小时。")
    return {"config": config, "prices": prices, "done": True}

#初始化一次停车过程
def reset(env, arrival_index, departure_index, initial_energy):
    config = env["config"]
    if not isinstance(arrival_index, (int, np.integer)) or not isinstance(departure_index, (int, np.integer)):
        raise ValueError("到达和离开索引必须为整数。")
    if not 23 <= arrival_index < departure_index < len(env["prices"]):
        raise ValueError("时间索引不合法，或历史/次日电价不足。")
    if not config.energy_min <= initial_energy <= config.capacity:
        raise ValueError("初始电量必须在合法范围内。")

    env["arrival_index"] = int(arrival_index)
    env["T"] = int(departure_index - arrival_index)
    env["t"] = 0
    env["energy"] = float(initial_energy)
    env["done"] = False
    env["reward_return"] = 0.0
    env["cost_return"] = constraint_cost(env)  # 合法初始状态的c_0=0
    env["net_cost"] = 0.0
    return get_state(env)

def get_state(env):
    index = env["arrival_index"] + env["t"]
    history = env["prices"][index - 23:index + 1]
    return np.concatenate(([env["energy"]], history))

def constraint_cost(env):
        config = env["config"]
        energy = env["energy"]
        if env["t"] == env["T"]:
            return float(abs(energy - config.energy_target))
        return float(max(config.energy_min - energy,
                         energy - config.capacity, 0.0))

def step(env, action):
    if env["done"]:
        raise RuntimeError("请先reset；离站后不能继续执行动作。")
    value = np.asarray(action, dtype=float)
    if value.size != 1 or not np.isfinite(value).all():
        raise ValueError("动作必须包含一个有限数值。")

    config = env["config"]
    proposed_action = float(value.reshape(-1)[0])
    # 动作A：交换电量，限制在允许范围内。
    action = float(np.clip(proposed_action,
        -config.max_discharge_energy, config.max_charge_energy))
    action_t = env["t"]
    price = float(env["prices"][env["arrival_index"] + action_t])
    # 奖励R。
    reward = -action * price
    # 转移P：无损充放电，保留越界电量以计量违规。
    env["energy"] += action
    env["t"] += 1
    env["done"] = env["t"] == env["T"]
    # 计算新状态的c_(t+1)。
    state_cost = constraint_cost(env)

    env["reward_return"] += config.gamma ** action_t * reward
    env["cost_return"] += config.gamma ** env["t"] * state_cost
    env["net_cost"] += action * price
    info = {
        "t": env["t"],
        "price": price,
        "energy": env["energy"],
        "proposed_action": proposed_action,
        "executed_action": action,
        "cost_for_cpo": config.gamma * state_cost,
    }
    return get_state(env), float(reward), state_cost, env["done"], info

#汇总一次停车结果
def episode_result(env):
    if not env["done"] or "T" not in env:
        raise RuntimeError("请先完成一次停车过程。")
    return {
        "discounted_reward": float(env["reward_return"]),
        "discounted_cost": float(env["cost_return"]),
        "net_cost_USD": float(env["net_cost"]),
        "terminal_energy_kWh": float(env["energy"]),
    }

#对轨迹回报取均值，估计J_R和J_C。
def estimate_policy_objectives(results, cost_limit):
    if not results:
        raise ValueError("至少需要一条已完成的轨迹。")
    jr = float(np.mean([r["discounted_reward"] for r in results]))
    jc = float(np.mean([r["discounted_cost"] for r in results]))
    return {"J_R_estimate": jr, "J_C_estimate": jc,
            "empirical_cost_within_budget": jc <= cost_limit}
