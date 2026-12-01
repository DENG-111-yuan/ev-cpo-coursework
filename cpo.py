import math
import torch
from torch.distributions import Normal, kl_divergence
from torch.nn.utils import parameters_to_vector, vector_to_parameters

##引入数学函数，方便高效计算
# 把各个参数矩阵的梯度“拉平”拼成一个大的一维向量
def flat_gradient(value, parameters, create_graph=False):
    gradients = torch.autograd.grad(value, parameters, create_graph=create_graph)
    return torch.cat([g.reshape(-1) for g in gradients])

# 用共轭梯度求解线性方程，近似求解Hx=rhs；matvec提供Hv，再迭代寻找解
def conjugate_gradient(matvec, rhs, max_iterations=20):
    x = torch.zeros_like(rhs) #初始解设为零向量
    residual = rhs.clone() #初始化残差  残差定义为r=rhs-Hx
    direction = residual.clone() #初始搜索方向设为残差方向
    rr = residual.dot(residual) #计算残差与自己的点积，即残差长度的平方
    initial_rr = float(rr)
    if initial_rr <= 1e-30:
        return x, 0.0 #如果右侧向量已经非常接近零，就不需要继续求解，返回零解和零相对残差
    for _ in range(max_iterations):
        hd = matvec(direction) #计算当前搜索方向与矩阵的乘积
        denominator = direction.dot(hd)  #d转置*（Hd），在当前方向的曲率

        if not torch.isfinite(denominator) or denominator <= 0:
            print("警告: 共轭梯度遇到非正曲率，跳过本次更新。") #如果该值不是有限数，或者不为正，就停止这次线性求解
            return torch.zeros_like(rhs), 1.0 #返回零向量，相对残差标记为1.0
        alpha = rr / denominator #计算本次迭代的步长
        x = x + alpha * direction #计算本次迭代的步长
        residual = residual - alpha * hd #沿搜索方向更新近似解
        next_rr = residual.dot(residual) #更新残差

        if float(next_rr) <= max(1e-30, initial_rr * 1e-16): #如果残差已经足够小，就停止迭代
            rr = next_rr
            break

        direction = residual + (next_rr / rr) * direction #构造下一个共轭搜索方向
        rr = next_rr
    return x, math.sqrt(max(float(rr), 0.0) / initial_rr) #返回求出来的解、相对残差（衡量这次求解多精确）


def solve_local_step(g, b, v, w, violation, kl_limit):
    q = max(float(g.dot(v)), 0.0) #奖励方向在当前二阶度量下的大小
    s = max(float(b.dot(w)), 0.0) #代价方向在同一度量下的大小
    r = float(g.dot(w)) #描述奖励方向和代价方向之间的关联
    eps = 1e-16 #设置判断“接近零”的阈值
    if s <= eps:
        if violation > 0:
            return torch.zeros_like(g), "no_cost_gradient" #当前违规，但又缺乏有效的代价梯度，因此返回零更新
        if q <= eps:
            return torch.zeros_like(g), "no_reward_gradient" #当前没有违规，奖励方向也接近零，不更新
        return math.sqrt(2 * kl_limit / q) * v, "reward_only" #否则只沿提高奖励的方向更新
    if violation > math.sqrt(2 * kl_limit * s): #判断当前违规是否严重到局部无法消除，如果违规量比这个值还大，就没有满足局部代价约束的解
        return -math.sqrt(2 * kl_limit / s) * w, "recovery" #沿降低代价最快的方向尽量恢复
    if q > eps: #奖励方向有效
        unconstrained = math.sqrt(2 * kl_limit / q) * v #计算仅考虑奖励和信赖域、不考虑代价约束
        if float(b.dot(unconstrained)) + violation <= 0: #检查这个奖励更新是否已经满足线性化代价约束
            return unconstrained, "reward_only"
    elif violation <= 0:
        return torch.zeros_like(g), "no_reward_gradient" #如果没有有效奖励方向，并且当前也没有违规，返回零更新
    # 活跃约束：先走到约束平面，再沿平面改善奖励。
    parallel = -(violation / s) * w #构造到达约束平面的基础位移
    remaining = max(2 * kl_limit - violation ** 2 / s, 0.0) #扣除基础位移消耗后，计算剩余的二次型预算
    q_perpendicular = max(q - r * r / s, 0.0) #计算奖励方向中，可以在不改变线性化代价的情况下利用的部分的大小
    if q_perpendicular <= eps:
        return parallel, "active_constraint"
    perpendicular = v - (r / s) * w #从奖励方向中去掉会改变线性化代价的分量
    return parallel + math.sqrt(remaining / q_perpendicular) * perpendicular, "active_constraint"

##一次策略网络更新
#确认开始更新时，当前策略确实就是采集这批数据的策略
def cpo_update(policy, batch, cost_limit=0.1, kl_limit=0.01,
               damping=0.01, cg_iterations=20, backtrack_iterations=25,
               backtrack_coefficient=0.8):
    if kl_limit <= 0 or damping <= 0 or not 0 < backtrack_coefficient < 1:
        raise ValueError("KL上限和阻尼必须为正，回溯系数必须在(0,1)内。")
    if cg_iterations < 1 or backtrack_iterations < 1:
        raise ValueError("共轭梯度和回溯次数必须至少为1。")
    data = batch["data"]
    states, actions = data["states"], data["raw_actions"]
    old_log_probs = data["old_log_probs"].detach() #取得旧策略对这些动作的对数概率密度
    old_distribution = Normal(data["old_means"].detach(), data["old_log_stds"].detach().exp()) #根据采样时保存的均值和对数标准差，重建旧策略分布
    reward_advantages = data["reward_advantages"].detach()
    cost_advantages = data["cost_advantages"].detach()
    weights = data["discount_weights"] / batch["num_episodes"] # 每条轨迹权重1/N，再按轨迹内的gamma^t折扣；
    kl_weights = weights / weights.sum()
    old_jr, old_jc = batch["J_R_estimate"], batch["J_C_estimate"]
    parameters = tuple(policy.parameters())
    old_parameters = parameters_to_vector(parameters).detach().clone()
    with torch.no_grad():
        current_mean, current_log_std = policy(states) #用当前策略重新计算这一批状态的分布参数
        torch.testing.assert_close(current_mean, data["old_means"], atol=1e-10, rtol=1e-10) #检查当前均值是否与采样时保存的旧均值一致
        torch.testing.assert_close(current_log_std, data["old_log_stds"], atol=1e-10, rtol=1e-10) #检查就对数标准差
        torch.testing.assert_close(policy.log_prob(states, actions), old_log_probs,
                                   atol=1e-10, rtol=1e-10) #检查当前策略对采样动作的对数概率密度是否与旧记录一致

    def objectives():
        mean, log_std = policy(states) #当前候选策略的均值和对数标准差
        distribution = Normal(mean, log_std.exp(), validate_args=False) #候选策略的高斯分布
        log_probs = distribution.log_prob(actions).sum(-1) #计算候选策略对原始采样动作的对数概率密度
        ratio = (log_probs - old_log_probs).exp() #计算新旧策略的概率密度比
        reward_surrogate = old_jr + (weights * (ratio - 1) * reward_advantages).sum()
        cost_surrogate = old_jc + (weights * (ratio - 1) * cost_advantages).sum()
        kl = (kl_weights * kl_divergence(old_distribution, distribution).sum(-1)).sum()
        return reward_surrogate, cost_surrogate, kl

    reward_surrogate, _, _ = objectives() #只保留奖励代理目标，其他返回值用 _ 忽略
    g = flat_gradient(reward_surrogate, parameters).detach()  #计算奖励目标对全部策略参数的梯度，之后把这个梯度作为固定数值使用
    _, cost_surrogate, _ = objectives() #重新计算目标，取得代价代理目标
    b = flat_gradient(cost_surrogate, parameters).detach() #计算代价梯度

    def hessian_vector_product(vector):
        _, _, kl = objectives()
        grad_kl = flat_gradient(kl, parameters, create_graph=True)
        return flat_gradient(grad_kl.dot(vector), parameters).detach() + damping * vector

    v, residual_g = conjugate_gradient(hessian_vector_product, g, cg_iterations)
    w, residual_b = conjugate_gradient(hessian_vector_product, b, cg_iterations)
    proposed_step, mode = solve_local_step(g, b, v, w, old_jc - cost_limit, kl_limit)
    if not torch.isfinite(proposed_step).all():
        raise FloatingPointError("CPO候选步长存在非有限数值。")
    result = {
        "mode": mode, "accepted": 0, "kl": 0.0,
        "reward_surrogate_after": float(old_jr), "cost_surrogate_after": float(old_jc),
        "step_fraction": 0.0, "parameter_change": 0.0,
        "reward_gradient_norm": float(g.norm()), "cost_gradient_norm": float(b.norm()),
        "cg_relative_residual_g": residual_g, "cg_relative_residual_b": residual_b,
    }
    if proposed_step.norm() <= 1e-15:
        return result

    accepted = False #记录当前是否已接受更新
    try:
        for index in range(backtrack_iterations):
            fraction = backtrack_coefficient ** index #把候选参数写入策略网络
            vector_to_parameters(old_parameters + fraction * proposed_step, parameters)
            with torch.no_grad():
                jr, jc, kl = objectives()
            jr, jc, kl = float(jr), float(jc), float(kl)
            finite = all(math.isfinite(x) for x in (jr, jc, kl))
            # 如果当前违规，优先保证代价下降；如果不违规，再保证奖励不降且代价不增
            if old_jc > cost_limit:
                # 允许牺牲奖励，只要代价有实质性下降即可
                reward_ok = True
                cost_ok = jc < old_jc - 1e-8  # 给一个极小的数值容忍度
            else:
                # 当前安全，要求奖励不降，且不要打破安全线
                reward_ok = jr >= old_jr - 1e-8
                cost_ok = jc <= cost_limit + 1e-8
            if finite and reward_ok and cost_ok and -1e-10 <= kl <= kl_limit:  #有限+奖励满足+代价满足+kl满足
                accepted = True
                result.update(accepted=1, kl=max(kl, 0.0), reward_surrogate_after=jr,
                              cost_surrogate_after=jc, step_fraction=fraction,
                              parameter_change=float((fraction * proposed_step).norm()))
                break
    finally:
        if not accepted:
            vector_to_parameters(old_parameters, parameters) #如果没有接受任何候选更新，恢复更新前的策略参数
    return result


##价值网络训练
def fit_value_network(network, optimizer, batch, epochs=20):
    if epochs < 1:
        raise ValueError("价值网络训练轮数必须至少为1。")
    data = batch["data"]
    targets = torch.stack([data["reward_returns"], data["cost_returns"]], dim=-1).detach()
    scales = targets.std(dim=0, unbiased=False).clamp_min(0.1) #对两个目标分别计算标准差
    for _ in range(epochs):
        vr, vc = network(data["states"]) #价值网络根据状态预测奖励价值和代价价值
        predictions = torch.stack([vr, vc], dim=-1)
        loss = ((predictions - targets) / scales).square().mean() #计算缩放后的均方误差
        if not torch.isfinite(loss):
            raise FloatingPointError("价值损失存在非有限数值。")
        optimizer.zero_grad() #清空上次训练留下的参数梯度
        loss.backward() #反向传播
        torch.nn.utils.clip_grad_norm_(network.parameters(), max_norm=10.0) #裁剪梯度整体长度，使其不超过 10，降低过大梯度引起训练不稳定的风险
        optimizer.step() #优化器根据梯度更新价值网络参数
    with torch.no_grad():
        vr, vc = network(data["states"])
        mse = (torch.stack([vr, vc], -1) - targets).square().mean(0)
    return {"value_reward_mse": float(mse[0]), "value_cost_mse": float(mse[1])}

#检查局部求解器和共轭梯度
def check_local_solver():
    h = torch.diag(torch.tensor([2.0, 1.0], dtype=torch.float64))
    g = torch.tensor([1.0, 1.0], dtype=torch.float64)
    b = torch.tensor([1.0, 0.0], dtype=torch.float64)
    v, w = torch.linalg.solve(h, g), torch.linalg.solve(h, b)
    for c, expected in [(-1.0, "reward_only"), (-0.02, "active_constraint"),
                        (0.02, "active_constraint"), (1.0, "recovery")]: #依次测试四种违规量和预期模式
        x, mode = solve_local_step(g, b, v, w, c, 0.01) #调用局部求解器，KL 上限设为0.01
        assert mode == expected
        assert float(x @ h @ x / 2) <= 0.01 + 1e-12 #检查更新满足二次型信赖域约束
        if mode == "recovery":
            assert b.dot(x) < 0 #只要求这个方向确实降低线性化代价
        else:
            assert float(b.dot(x)) + c <= 1e-12 #检查线性化代价约束成立
    x, residual = conjugate_gradient(lambda z: h @ z, g) #检查共轭梯度
    torch.testing.assert_close(x, v) #检查共轭梯度解是否接近前面直接求出的参考解v
    assert residual < 1e-8 #检查相对残差足够小
    print("CPO局部子问题与共轭梯度检查通过。")


if __name__ == "__main__":
    check_local_solver()
