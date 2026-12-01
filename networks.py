#定义策略网络与双输出价值网络
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal, kl_divergence

#创建特征提取网络
def make_backbone():
    layers = []
    input_size = 25 #25维输入
    for output_size in (64, 64, 64): #3个全连接层，每层64个神经元
        linear = nn.Linear(input_size, output_size)
        nn.init.orthogonal_(linear.weight, gain=2.0 ** 0.5) #对权重进行正交初始化
        nn.init.zeros_(linear.bias)
        layers.extend([linear, nn.ReLU()])
        input_size = output_size #将下一层的输入维度设为当前层的输出维度
    return nn.Sequential(*layers)

#初始化输出层
def init_output(layer, gain):
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)


def state_scale():
    return torch.tensor([24.0] + [0.1] * 24)# 固定尺度：电量除以24 kWh，电价除以0.1（数值缩放，减小不同输入量纲和数值大小的差异）

#定义高斯分布策略网络
class GaussianPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("input_scale", state_scale())
        self.backbone = make_backbone() #创建策略网络自己的特征提取主体
        self.mean_head = nn.Linear(64, 1) #创建均值输出层，将 64 维特征转换为一个动作均值
        self.log_std_head = nn.Linear(64, 1) #创建对数标准差输出层，同样将 64 维特征转换为一个数
        init_output(self.mean_head, gain=0.01) #用较小的权重尺度初始化均值输出层
        init_output(self.log_std_head, gain=0.01) #用相同的小尺度初始化对数标准差输出层

    #策略网络的前向计算
    def forward(self, states):
        features = self.backbone(states / self.input_scale)
        mean = self.mean_head(features)
        log_std = self.log_std_head(features).clamp(-5.0, 2.0) #限制分布标准差
        return mean, log_std

    def distribution(self, states):
        mean, log_std = self(states)
        return Normal(mean, log_std.exp())

    def log_prob(self, states, raw_actions):
        return self.distribution(states).log_prob(raw_actions).sum(dim=-1)
#采样一个动作
    @torch.no_grad()
    def sample_action(self, states, deterministic=False):
        mean, log_std = self(states)
        distribution = Normal(mean, log_std.exp())
        if deterministic:
            raw_action = mean #直接把均值作为动作
        else:
            raw_action = distribution.sample() #随机采样
        log_prob = distribution.log_prob(raw_action).sum(dim=-1)
        return raw_action, log_prob, mean, log_std

##双输出价值网络
class ValueNetwork(nn.Module):

    def __init__(self):
        super().__init__()
        self.register_buffer("input_scale", state_scale())
        self.backbone = make_backbone()
        self.reward_head = nn.Linear(64, 1)
        self.cost_head = nn.Linear(64, 1)
        init_output(self.reward_head, gain=1.0)
        init_output(self.cost_head, gain=1.0)

    def forward(self, states):
        features = self.backbone(states / self.input_scale)
        reward_value = self.reward_head(features).squeeze(-1)
        cost_value = self.cost_head(features).squeeze(-1)
        return reward_value, cost_value

#网络监测
def check_networks():
    from cmdp_no_class import create_env, reset, step #导入环境函数

    torch.manual_seed(42)
    project_root = Path(__file__).resolve().parents[1]
    env = create_env(project_root / "data" / "processed" / "train_prices.csv")
    state = reset(env, 42, 56, 12.0) #初始化一次停车
    states = torch.tensor(state, dtype=torch.float64).unsqueeze(0)
    policy = GaussianPolicy().double() #创建策略网络，并转成双精度
    value_network = ValueNetwork().double() #创建双精度价值网络

    raw_actions, old_log_prob, old_mean, old_log_std = policy.sample_action(states)
    reward_values, cost_values = value_network(states)
    assert states.shape == (1, 25)
    assert raw_actions.shape == old_mean.shape == old_log_std.shape == (1, 1)
    assert reward_values.shape == cost_values.shape == old_log_prob.shape == (1,)
    assert torch.isfinite(raw_actions).all() and torch.isfinite(old_log_prob).all()
    print("1 网络维度检查通过：输入25维，策略输出1维，价值输出2个标量。")

    # 网络尚未更新，同一动作的新旧概率应相同
    ratio = (policy.log_prob(states, raw_actions) - old_log_prob).exp() #计算比值
    torch.testing.assert_close(ratio, torch.ones_like(ratio))
    policy_grad = torch.autograd.grad(policy.log_prob(states, raw_actions).mean(),
                                      tuple(policy.parameters())) #计算平均动作对数概率密度，对所有策略网络参数的梯度
    assert all(torch.isfinite(g).all() for g in policy_grad)
    print("2 策略概率与一阶梯度检查通过。")

    # 检查价值网络梯度
    dummy_loss = (reward_values + 1.0).square().mean()
    dummy_loss = dummy_loss + (cost_values - 2.0).square().mean()
    value_grad = torch.autograd.grad(dummy_loss, tuple(value_network.parameters())) #计算测试损失对价值网络所有参数的梯度
    assert all(torch.isfinite(g).all() for g in value_grad)
    print("3 奖励、代价值网络梯度检查通过。")

    #检查 KL 二阶导和 Hessian 向量积
    old_distribution = Normal(old_mean, old_log_std.exp())
    mean_kl = kl_divergence(old_distribution, policy.distribution(states)).sum(-1).mean()
    torch.testing.assert_close(mean_kl, torch.zeros_like(mean_kl), atol=1e-12, rtol=0.0)
    parameters = tuple(policy.parameters())
    kl_grad = torch.autograd.grad(mean_kl, parameters, create_graph=True)
    flat_grad = torch.cat([g.reshape(-1) for g in kl_grad])
    direction = torch.randn_like(flat_grad)
    direction = direction / direction.norm()
    hvp = torch.autograd.grad((flat_grad * direction).sum(), parameters)
    flat_hvp = torch.cat([h.reshape(-1) for h in hvp])
    assert torch.isfinite(flat_hvp).all() and flat_hvp.norm() > 0
    assert (direction * flat_hvp).sum() >= -1e-10
    print("4 KL二阶导与Hessian向量积检查通过。")

#检查网络能否连接充放电环境
    proposed_action = raw_actions.item()
    next_state, reward, cost, done, info = step(env, proposed_action)
    executed_action = info["executed_action"]
    assert (
        next_state.shape == (25,)
        and np.isfinite(next_state).all()
    )
    assert -6.0 <= executed_action <= 6.0
    assert np.isclose(next_state[0], 12.0 + executed_action)
    assert np.isclose(reward, -executed_action * info["price"])
    print("5 策略与现有环境的单步连接检查通过。")
    print(f"  策略原始动作：{proposed_action:.6f} kWh")
    print(f"  环境执行动作：{executed_action:.6f} kWh")
    print(f"  动作后电量：{next_state[0]:.6f} kWh")
    print("\n网络检查全部通过；尚未进行CPO更新或正式训练。")


if __name__ == "__main__":
    check_networks()
