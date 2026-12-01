##采样器
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from cmdp_no_class import create_env, reset, step, episode_result#从 cmdp_no_class 导入环境相关的函数（创建环境、重置、单步执行等）
from networks import GaussianPolicy, ValueNetwork#从 networks 导入策略网络和价值网络

##基础工具函数
#截断正态分布采样
def truncated_normal(rng, mean, std, lower, upper):
    while True:
        value = rng.normal(mean, std)
        if lower <= value <= upper:
            return float(value)

#计算回报G_t = x_t + discount * G_(t+1)
def discounted_cumsum(values, discount):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all() or not 0.0 <= discount <= 1.0:
        raise ValueError("回报序列必须是一维有限数值，折扣因子必须位于[0,1]。")
    output = np.zeros_like(values) #创建一个和 values 形状一样、全为 0.0 的数组，用来存放计算结果
    running = 0.0
    for t in range(len(values) - 1, -1, -1): #从序列的最后一个元素，一直倒着遍历到第 0 个元素
        running = values[t] + discount * running
        output[t] = running
    return output

#广义优势估计GAE
def generalized_advantage(signals, values, gamma, gae_lambda):
    signals = np.asarray(signals, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if signals.shape != values.shape or not 0.0 <= gae_lambda <= 1.0:
        raise ValueError("信号和价值的形状必须相同，GAE lambda必须位于[0,1]。")
    next_values = np.append(values[1:], 0.0) #构造一个数组，包含t+1时刻的状态价值
    deltas = signals + gamma * next_values - values #计算TD误差
    return discounted_cumsum(deltas, gamma * gae_lambda)

##场景生成与初始化
def create_sampler(price_file, seed=42):
    env = create_env(price_file)
    data = pd.read_csv(price_file, parse_dates=["timestamp"]) #将 timestamp 这一列直接解析为时间对象，方便后续提取小时数
    midnight_indices = np.flatnonzero(data["timestamp"].dt.hour.to_numpy() == 0) #保存了所有午夜 0 点对应的数据行的索引，代表一个完整自然日的起始位置。
    valid_days = midnight_indices[
        (midnight_indices + 15 >= 23) # 最早15点到达时仍要有23小时历史
        & (midnight_indices + 24 + 11 < len(env["prices"])) # 最晚次日11点离开时仍有价格。
    ]
#合法性检验
    if len(valid_days) == 0:
        raise ValueError("没有同时满足历史价格和次日离站时间的完整停车日期。") #检验经过上面的筛选，数据是否为空
    config = env["config"]
    if not config.energy_min <= 0.2 * config.capacity < 0.8 * config.capacity <= config.capacity:
        raise ValueError("本场景分布的初始电量范围不适用于当前电池参数。") #检验电池参数是否匹配
    return {
        "env": env,
        "rng": np.random.default_rng(seed),
        "valid_days": valid_days,
        "timestamps": data["timestamp"].to_numpy(),
    }

##随机生成一个具体的、用于仿真的完整场景
def sample_scenario(sampler):
    rng = sampler["rng"] #提取随机数生成器
    day_start = int(rng.choice(sampler["valid_days"]))
    arrival_hour = int(np.rint(truncated_normal(rng, 18.0, 1.0, 15.0, 21.0)))
    departure_hour = int(np.rint(truncated_normal(rng, 8.0, 1.0, 6.0, 11.0)))
    capacity = sampler["env"]["config"].capacity
    initial_energy = truncated_normal(
        rng, 0.5 * capacity, 0.1 * capacity, 0.2 * capacity, 0.8 * capacity
    )
    return {
        "arrival_index": day_start + arrival_hour,
        "departure_index": day_start + 24 + departure_hour,
        "initial_energy": initial_energy,
        "arrival_hour": arrival_hour,
        "departure_hour": departure_hour,
    }


##核心数据采集
def collect_episodes(sampler, policy, value_network, num_episodes=8, gae_lambda=0.95):
    if not isinstance(num_episodes, (int, np.integer)) or num_episodes < 1:
        raise ValueError("至少采样一条完整轨迹。")
    actor_parameter = next(policy.parameters())
    critic_parameter = next(value_network.parameters())
    dtype, device = actor_parameter.dtype, actor_parameter.device
    if (critic_parameter.dtype, critic_parameter.device) != (dtype, device):
        raise ValueError("策略与价值网络必须使用相同的数据类型和设备。")
    env = sampler["env"]
    gamma = env["config"].gamma
    episodes = []

    for _ in range(num_episodes):
        scenario = sample_scenario(sampler)
        state = reset(env, scenario["arrival_index"], scenario["departure_index"],
                      scenario["initial_energy"])
        path = {key: [] for key in (
            "states", "raw_actions", "executed_actions", "old_log_probs",
            "old_means", "old_log_stds", "rewards", "state_costs", "costs"
        )}
        while not env["done"]: #开始交互循环
            state_tensor = torch.tensor(state, dtype=dtype, device=device).unsqueeze(0) #把状态转为张量，在第 0 维增加一个批次（batch）维度
            raw_action, log_prob, mean, log_std = policy.sample_action(state_tensor) #策略网络采样动作
            proposed_action = raw_action.item()
            next_state, reward, state_cost, done, info = step(env, proposed_action) #调用 step 函数，把动作传给环境，环境返回5个信息
            path["states"].append(state.copy())
            path["raw_actions"].append([proposed_action])
            path["executed_actions"].append(info["executed_action"])
            path["old_log_probs"].append(log_prob.item())
            path["old_means"].append([mean.item()])
            path["old_log_stds"].append([log_std.item()])
            path["rewards"].append(reward)
            path["state_costs"].append(state_cost)  # 到达新状态 s_(t+1) 时，该状态本身引发的纯状态成本
            path["costs"].append(info["cost_for_cpo"]) # 专供 CPO 算法使用的成本项。因动作索引是 t，成本发生在 t+1，这里包含了动作+状态的总成本，直接用于计算成本优势函数。
            state = next_state

        path = {key: np.asarray(value, dtype=np.float64) for key, value in path.items()}
        with torch.no_grad():
            reward_values, cost_values = value_network(
                torch.tensor(path["states"], dtype=dtype, device=device) # 用价值网络预测每一步的“状态价值”
            )
        path["reward_values"] = reward_values.cpu().numpy()
        path["cost_values"] = cost_values.cpu().numpy()
        path["reward_returns"] = discounted_cumsum(path["rewards"], gamma) #累计折扣奖励
        path["cost_returns"] = discounted_cumsum(path["costs"], gamma) #累计折扣成本
        path["reward_advantages"] = generalized_advantage(
            path["rewards"], path["reward_values"], gamma, gae_lambda
        )
        path["cost_advantages"] = generalized_advantage(
            path["costs"], path["cost_values"], gamma, gae_lambda
        )
        path["discount_weights"] = gamma ** np.arange(len(path["rewards"])) # 保存每一步在整条轨迹中的折扣，生成一个与轨迹长度相同的数组
        path["scenario"] = scenario
        path["result"] = episode_result(env)
        path["terminal_state"] = state.copy()
        #逐轨迹精确匹配环境统计，一致性校验
        if not np.isclose(path["cost_returns"][0], path["result"]["discounted_cost"]):
            raise AssertionError("采样器与环境的约束累计值不一致，请检查折扣索引。")
        if not np.isclose(path["reward_returns"][0], path["result"]["discounted_reward"]):
            raise AssertionError("采样器与环境的奖励累计值不一致。")
        episodes.append(path)

    tensor_keys = [key for key in episodes[0]
                   if key not in ("scenario", "result", "terminal_state")] #排除这3个，将轨迹里其他键送到神经网络训练
    data = {
        key: torch.tensor(np.concatenate([p[key] for p in episodes], axis=0), #把多条轨迹中同一个键的数据取出来，放进一个列表中，沿着第0维拼成大数组
                          dtype=dtype, device=device)
        for key in tensor_keys
    }
    #数值安全检查
    if not all(torch.isfinite(value).all() for value in data.values()):
        raise FloatingPointError("采样结果存在非有限数值。")
    return {
        "data": data,
        "episodes": episodes,
        "num_episodes": int(num_episodes),
        "episode_lengths": [len(p["rewards"]) for p in episodes],
        "J_R_estimate": float(np.mean([p["reward_returns"][0] for p in episodes])),
        "J_C_estimate": float(np.mean([p["cost_returns"][0] for p in episodes])),
    }


#单元测试/验证脚本，检查前面提到的核心数学计算函数以及数据接口是否编写正确
def check_sampling(price_file, report_file=None):
    torch.manual_seed(42)
    policy = GaussianPolicy().double()
    value_network = ValueNetwork().double()
    sampler = create_sampler(price_file, seed=42)

    np.testing.assert_allclose(discounted_cumsum([1, 2, 3], 0.5), [2.75, 3.5, 3.0])
    np.testing.assert_allclose(discounted_cumsum(0.5 * np.array([2, 3, 4]), 0.5)[0], 2.25)
    advantages = generalized_advantage([1, 2, 3], [4, 5, 6], 0.5, 1.0)
    np.testing.assert_allclose(advantages, np.array([2.75, 3.5, 3.0]) - [4, 5, 6])
    print("1 手算回报、代价折扣索引和GAE边界检查通过。")

#检查了环境交互、动作执行、电池电量转移、GAE计算等多个环节是否符合物理逻辑和数学逻辑
    #保存初始网络参数
    actor_before = [p.detach().clone() for p in policy.parameters()]
    critic_before = [p.detach().clone() for p in value_network.parameters()]

    #收集批量轨迹与基础形状检查
    batch = collect_episodes(sampler, policy, value_network, num_episodes=8)
    data = batch["data"]
    num_steps = sum(batch["episode_lengths"])
    assert data["states"].shape == (num_steps, 25)
    assert data["raw_actions"].shape == (num_steps, 1)

    #把刚才收集到的状态和动作重新输入给当前的 policy 网络，计算出的“新对数概率（new_log_probs）”应该与在收集时记录的“旧对数概率（old_log_probs）”完全相等。
    with torch.no_grad():
        new_log_probs = policy.log_prob(data["states"], data["raw_actions"])
    torch.testing.assert_close(new_log_probs, data["old_log_probs"], atol=1e-10, rtol=1e-10)
    #验证之前设定的物理边界是否被严格执行
    for path in batch["episodes"]:
        scenario = path["scenario"]
        assert 15 <= scenario["arrival_hour"] <= 21
        assert 6 <= scenario["departure_hour"] <= 11
        assert 4.8 <= scenario["initial_energy"] <= 19.2
        assert len(path["rewards"]) == scenario["departure_index"] - scenario["arrival_index"]
        energies = np.append(path["states"][:, 0], path["terminal_state"][0])
        np.testing.assert_allclose(np.diff(energies), path["executed_actions"], atol=1e-12)     #验证每一步的动作，确实严格导致电量发生对应数值的变化
        np.testing.assert_allclose(path["costs"], sampler["env"]["config"].gamma * path["state_costs"]) #验证成本对齐逻辑
        np.testing.assert_allclose(
            generalized_advantage(path["costs"], path["cost_values"], 0.995, 1.0),
            path["cost_returns"] - path["cost_values"], atol=1e-10,
        ) #验证 GAE 边界
    print("2 完整轨迹、动作概率、电量转移和逐轨迹累计值检查通过。")
    assert all(torch.equal(a, b) for a, b in zip(actor_before, policy.parameters()))
    assert all(torch.equal(a, b) for a, b in zip(critic_before, value_network.parameters())) #验证网络参数未被修改
    print("3 采样期间网络参数保持不变，未执行训练更新。")

    summary = {
        "status": "ALL SAMPLING CHECKS PASSED",
        "num_episodes": batch["num_episodes"],
        "num_steps": num_steps,
        "episode_lengths": batch["episode_lengths"],
        "state_shape": list(data["states"].shape),
        "raw_action_shape": list(data["raw_actions"].shape),
        "J_R_estimate": batch["J_R_estimate"],
        "J_C_estimate": batch["J_C_estimate"],
        "cost_limit": sampler["env"]["config"].cost_limit,
        "gamma": sampler["env"]["config"].gamma,
        "gae_lambda": 0.95,
        "scenario_seed": 42,
        "torch_seed": 42,
        "trained": False,
        "scenario_time_discretization": "truncated normal, then nearest integer hour",
        "episodes": [dict(p["scenario"], **p["result"]) for p in batch["episodes"]],
    }
    print(f"\n采样轨迹数：{batch['num_episodes']}")
    print(f"总动作步数：{num_steps}")
    print(f"状态批次形状：{tuple(data['states'].shape)}")
    print(f"奖励目标样本估计 J_R：{batch['J_R_estimate']:.6f}")
    print(f"约束目标样本估计 J_C：{batch['J_C_estimate']:.6f}")
    print("说明：策略尚未训练，此处不要求J_C满足0.1预算。")
    if report_file is not None:
        report_file = Path(report_file)
        report_file.parent.mkdir(parents=True, exist_ok=True)
        report_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print("采样检查报告：", report_file)
    print("\n轨迹采样与回报计算检查全部通过。")
    return batch


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    check_sampling(
        root / "data" / "processed" / "train_prices.csv",
        root / "outputs" / "sampling_check.json",
    )
