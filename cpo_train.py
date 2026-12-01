import argparse
import csv
import hashlib
import json
import math
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = Path(r"D:\EV_CPO_Homework")
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from config import EVConfig
from networks import GaussianPolicy, ValueNetwork
from sampler import create_sampler, collect_episodes
from cpo import cpo_update, fit_value_network, check_local_solver
from cmdp_no_class import create_env
from validate_cpo import make_validation_scenarios as make_parking_scenarios
from validate_cpo import evaluate_method, summarize

def initialize_economic_policy(policy, gain=0.35, exploration_std=0.3):
    cfg = EVConfig()
    if gain <= 0 or not math.exp(-5) <= exploration_std <= math.exp(2):  #要求充电系数为正，标准差位于网络允许的范围内
        raise ValueError("Invalid initialization gain or standard deviation.")
    scale = float(policy.input_scale[0]) #读取电量输入的缩放系数
    charge, discharge = cfg.max_charge_energy, cfg.max_discharge_energy
    with torch.no_grad():
        first = policy.backbone[0] #取出策略网络的第一个全连接层
        if first.in_features != 25: #检查输入是否为25维
            raise ValueError("Expected the original 25-dimensional state.")
        first.weight[:4].zero_() #将第一层前4个神经元的所有输入权重清零
        first.weight[:4, 0] = -1 #让这4个神经元都以负权重接收第0个输入，即电量输入。此时它们不接收电价信息
        first.bias[:4].copy_(torch.tensor([ #为这4个神经元设置不同偏置
            (cfg.energy_target + discharge / gain) / scale,#第1个神经元的偏置，用于构造动作下限对应的折点
            (cfg.energy_target - charge / gain) / scale, #第2个神经元的偏置，用于构造动作上限对应的折点
            cfg.energy_target / scale, #第3个神经元的偏置，让它表示“还缺多少电量”的正值部分
            (cfg.energy_target - 6.0) / scale, #第4个神经元的偏置，让它在电量缺口超过6 kWh时起作用。
        ], dtype=first.bias.dtype, device=first.bias.device))
        for layer in (policy.backbone[2], policy.backbone[4]): #处理后面两个全连接层
            layer.weight[:4].zero_() #清除这些层前4个神经元原来的连接
            layer.weight[:4, :4].copy_(torch.eye(4, dtype=layer.weight.dtype,
                                                 device=layer.weight.device))  #复制四阶单位矩阵，前4个输出神经元原封不动接收前4个输入神经元的值
        layer.bias[:4].zero_()
        policy.mean_head.weight.zero_() #清空动作均值输出层的全部权重
        policy.mean_head.weight[0, 0] = gain * scale
        policy.mean_head.weight[0, 1] = -gain * scale
        policy.mean_head.bias.fill_(-discharge) #设置均值输出偏置，与前两项共同实现有上下限的充电规则。
        policy.log_std_head.weight.zero_()
        amplitude = (math.log(exploration_std) + 5) * scale / 6 #计算标准差从最小值逐渐增大到设定探索值时，需要的变化系数
        policy.log_std_head.weight[0, 2] = amplitude
        policy.log_std_head.weight[0, 3] = -amplitude
        policy.log_std_head.bias.fill_(-5)
    return policy


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def metrics(method, policy, prices, scenarios, cfg, seed):
    with torch.random.fork_rng():
        records = evaluate_method(method, policy, create_env(prices, cfg), scenarios, seed) #用指定电价创建环境，让指定方法在所有场景中运行，得到逐场景结果。
    result = summarize(records, cfg)
    costs = np.array([r["discounted_cost"] for r in records])
    result["JC_standard_error"] = float(costs.std(ddof=1) / math.sqrt(len(costs)))
    result["mean_net_grid_energy_kWh"] = float(np.mean([
        r["terminal_energy_kWh"] - r["initial_energy_kWh"] for r in records]))
    return result, records


def evaluate_test_once(model_file, test_prices, output_dir, repeats=5, seed=2026):
    model_file, test_prices, output_dir = map(Path, (model_file, test_prices, output_dir))
    digest = hashlib.sha256(model_file.read_bytes()).hexdigest()
    checkpoint = torch.load(model_file, map_location="cpu", weights_only=True)
    cfg = EVConfig(**checkpoint["env_config"])
    with torch.random.fork_rng():
        test_policy = GaussianPolicy().double() #创建一个新的双精度策略网络
    test_policy.load_state_dict(checkpoint["policy_state_dict"]) #将保存的训练参数装入测试网络
    test_policy.eval()
    before = {k: v.detach().clone() for k, v in test_policy.state_dict().items()}
    output_dir.mkdir(parents=True, exist_ok=False)
    plan = {"model": str(model_file.resolve()), "model_sha256": digest,
            "model_iteration": checkpoint["iteration"], "env_config": checkpoint["env_config"],
            "seed": seed, "repeats_per_date": repeats,
            "model_selected_before_test": True, "test_used_for_training_or_selection": False}
    write_json(output_dir / "test_plan.json", plan)
    scenarios, days = make_parking_scenarios(test_prices, cfg, repeats=repeats, seed=seed) #从测试集生成固定停车场景，返回场景列表和可用日期数
    print(f"\n最终测试：模型第 {checkpoint['iteration']} 轮；"
          f"{days} 个日期，{len(scenarios)} 组停车场景。", flush=True)
    print("测试模型：" + str(model_file.resolve()), flush=True)
    summaries, all_records = [], []
    with torch.no_grad(): #禁用梯度计算
        for method in ("CPO_stochastic", "CPO_mean", "SP_immediate"): #分别测试CPO随机策略、CPO均值策略、立即充电基线
            result, records = metrics(method, test_policy, test_prices, scenarios, cfg, seed) #各方法使用相同的测试电价、停车场景和场景设置
            summaries.append(result)
            all_records.extend(records)
    baseline_cost = summaries[-1]["mean_net_cost_USD"] #计算基线成本
    for result in summaries:
        result["savings_vs_immediate_percent"] = (
            100 * (baseline_cost - result["mean_net_cost_USD"]) / baseline_cost
            if abs(baseline_cost) > 1e-12 else None)
        print(f"{result['method']}: JC={result['J_C_estimate']:.6f}, "
              f"平均费用={result['mean_net_cost_USD']:.6f} USD, "
              f"离站误差={result['mean_terminal_error_kWh']:.6f} kWh, "
              f"平均预算检查={result['empirical_mean_cost_within_budget']}", flush=True)
    assert all(torch.equal(before[k], v) for k, v in test_policy.state_dict().items()) #完整性校验，证明策略网络参数测试前后一致
    assert hashlib.sha256(model_file.read_bytes()).hexdigest() == digest #计算模型文件的哈希值，并与之前记录的 digest 比较，确保模型文件没有被篡改或损坏
    for name, rows in [("test_summary.csv", summaries), ("test_episodes.csv", all_records)]:
        with (output_dir / name).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    report = dict(plan, split="test", test_set_used=True, training_parameters_changed=False,
                  test_prices=str(test_prices.resolve()),
                  test_prices_sha256=hashlib.sha256(test_prices.read_bytes()).hexdigest(),
                  num_days=days, num_scenarios=len(scenarios), summaries=summaries,
                  interpretation="Test sample means, not per-trajectory safety guarantees.")
    write_json(output_dir / "test_scenarios.json", scenarios)
    write_json(output_dir / "test_report.json", report)
    print("测试结果保存到：" + str(output_dir.resolve()), flush=True)
    return report

#准备训练参数、数据、网络和输出目录
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--value-epochs", type=int, default=20)
    parser.add_argument("--kl-limit", type=float, default=0.003)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--gain", type=float, default=0.35)
    parser.add_argument("--exploration-std", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-repeats", type=int, default=5)
    parser.add_argument("--test-seed", type=int, default=2026)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args(argv)
    if min(args.iterations,args.episodes,args.value_epochs,args.test_repeats)<1:
        raise ValueError("Iteration counts must be positive.")
    cfg=EVConfig()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    check_local_solver()
    out=Path(args.output_dir).resolve() if args.output_dir else (
        PROJECT_ROOT/"outputs"/"cpo_runs"/
        datetime.now().strftime("run_train40_test_%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True,exist_ok=False)
    prices=PROJECT_ROOT/"data/processed/train_prices.csv"
    sampler=create_sampler(prices,seed=args.seed)
    policy=initialize_economic_policy(GaussianPolicy().double(),args.gain,args.exploration_std)
    critic=ValueNetwork().double()
    optimizer=torch.optim.Adam(critic.parameters(),lr=0.001)
    metadata={"arguments":vars(args),"env_config":asdict(cfg),
              "state_dimension":25,"validation_set_used":False,"test_set_used":False,
              "selection":"fixed final iteration; no validation checkpoint selection",
              "train_prices_sha256":hashlib.sha256(prices.read_bytes()).hexdigest()}
    write_json(out/"run_config.json",metadata)
    print("训练输出目录："+str(out),flush=True)
    print(f"开始连续训练 {args.iterations} 轮；中途不运行验证或测试。",flush=True)
    with (out/"training_log.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=None
        for iteration in range(1,args.iterations+1):
            batch=collect_episodes(sampler,policy,critic,args.episodes,args.gae_lambda) #收集经验数据
            update=cpo_update(policy,batch,cost_limit=cfg.cost_limit,kl_limit=args.kl_limit) #更新策略网络
            value_stats=fit_value_network(critic,optimizer,batch,args.value_epochs) #更新价值网络
            row=dict(iteration=iteration,J_R_before=batch["J_R_estimate"], #整理当前轮次的数据
                     J_C_before=batch["J_C_estimate"],**update,**value_stats)
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
            writer.writerow(row);f.flush()
            torch.save({"policy_state_dict":policy.state_dict(),
                        "value_state_dict":critic.state_dict(),
                        "value_optimizer_state_dict":optimizer.state_dict(),
                        "iteration":iteration,"env_config":asdict(cfg),"settings":vars(args),
                        "torch_rng_state":torch.get_rng_state(),
                        "scenario_rng_state":sampler["rng"].bit_generator.state},out/"model_last.pt")
            print(f"训练 {iteration:03d}/{args.iterations} | "
                  f"JR={batch['J_R_estimate']:.6f} | JC={batch['J_C_estimate']:.6f} | "
                  f"{update['mode']} accepted={update['accepted']}",flush=True)
    model=out/"model_last.pt"
    completion={"iteration":args.iterations,"checkpoint":str(model.resolve()),
                "model_sha256":hashlib.sha256(model.read_bytes()).hexdigest(),
                "training_complete":True,"validation_set_used":False}
    write_json(out/"training_complete.json",completion)
    print("\n全部训练更新已完成。现在固定最终模型，开始一次测试。",flush=True)
    report=evaluate_test_once(model,PROJECT_ROOT/"data/processed/test_prices.csv",out/"test",
                              repeats=args.test_repeats,seed=args.test_seed)
    metadata.update(training_complete=True,test_set_used=True,
                    tested_model_iteration=report["model_iteration"],
                    test_used_for_training_or_selection=False)
    write_json(out/"run_config.json",metadata)
    write_json(out/"result_summary.json",dict(completion,test_report=str(out/"test/test_report.json"),
                                             test_set_used=True,test_used_for_training_or_selection=False))
    return out


if __name__=="__main__":
    main()
