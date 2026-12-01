import argparse
import csv
import hashlib
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = Path(r"D:\EV_CPO_Homework")
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from config import EVConfig
from cmdp_no_class import create_env, reset, step, episode_result
from networks import GaussianPolicy
from sampler import create_sampler, sample_scenario


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

#生成固定验证场景
def make_validation_scenarios(price_file, config, repeats, seed):
    sampler = create_sampler(price_file, seed=seed) #读取电价数据，找出可用停车日期，并创建带固定种子的随机数生成器
    sampler["env"] = create_env(price_file, config) #使用传入的模型环境配置创建环境，保证场景中的电池配置与被评估模型一致
    scenarios = []
    for day in sampler["valid_days"]:
        one_day_sampler = dict(sampler, valid_days=np.array([day]))
        for repeat in range(repeats):
            scenario = sample_scenario(one_day_sampler) #随机生成当前日期的一次停车条件
            scenario.update(
                scenario_id=len(scenarios), repeat=repeat,
                arrival_timestamp=str(sampler["timestamps"][scenario["arrival_index"]]),
                departure_timestamp=str(sampler["timestamps"][scenario["departure_index"]]),
            )
            scenarios.append(scenario)
    return scenarios, len(sampler["valid_days"])


@torch.no_grad() #装饰器：整个函数执行期间不记录梯度，减少评估开销
def evaluate_method(method, policy, env, scenarios, seed):
    torch.manual_seed(seed)
    records = []
    for scenario in scenarios:
        state = reset(env, scenario["arrival_index"], scenario["departure_index"],
                      scenario["initial_energy"]) #	按当前场景的到站、离站索引和初始电量重置环境，返回初始状态
        costs, rewards, energies = [], [], [float(state[0])]
        while not env["done"]: #只要车辆尚未离站，就继续执行动作
            if method == "SP_immediate":
                action = min(env["config"].max_charge_energy,
                             max(env["config"].energy_target - state[0], 0.0))
            else:
                states = torch.tensor(state, dtype=torch.float64).unsqueeze(0)
                raw_action, _, _, _ = policy.sample_action(
                    states, deterministic=(method == "CPO_mean")
                )
                action = raw_action.item()
            state, reward, cost, done, info = step(env, action)
            costs.append(cost)
            rewards.append(reward)
            energies.append(float(state[0]))
        result = episode_result(env)
        gamma = env["config"].gamma
        np.testing.assert_allclose(result["discounted_cost"],
                                   np.dot(gamma ** np.arange(1, len(costs) + 1), costs)) #检查折扣约束代价是否与环境累计结果一致
        np.testing.assert_allclose(result["discounted_reward"],
                                   np.dot(gamma ** np.arange(len(rewards)), rewards)) #折扣奖励与环境累计结果对比
        np.testing.assert_allclose(result["net_cost_USD"], -sum(rewards), atol=1e-12)
        if method == "SP_immediate":
            assert abs(result["terminal_energy_kWh"] - env["config"].energy_target) < 1e-10
            assert result["discounted_cost"] < 1e-10
        energy_array = np.asarray(energies)
        bound_error = np.maximum.reduce([
            env["config"].energy_min - energy_array,
            energy_array - env["config"].capacity,
            np.zeros_like(energy_array),
        ])
        records.append({
            "method": method, "scenario_id": scenario["scenario_id"],
            "arrival_timestamp": scenario["arrival_timestamp"],
            "departure_timestamp": scenario["departure_timestamp"],
            "initial_energy_kWh": scenario["initial_energy"],
            "num_steps": len(rewards), **result,
            "terminal_error_kWh": abs(result["terminal_energy_kWh"] - env["config"].energy_target),
            "max_energy_bound_violation_kWh": float(bound_error.max()),
        })
    return records


def summarize(records, config):
    jr = float(np.mean([r["discounted_reward"] for r in records])) #对各场景的折扣累计奖励取平均，得到jr的样本估计
    jc = float(np.mean([r["discounted_cost"] for r in records])) #对各场景的折扣累计约束代价取平均，得到jc的样本估计。
    return {
        "method": records[0]["method"], "episodes": len(records),
        "J_R_estimate": jr, "J_C_estimate": jc,
        "empirical_mean_cost_within_budget": jc <= config.cost_limit,
        "mean_net_cost_USD": float(np.mean([r["net_cost_USD"] for r in records])),
        "mean_terminal_error_kWh": float(np.mean([r["terminal_error_kWh"] for r in records])),
        "max_terminal_error_kWh": float(max(r["terminal_error_kWh"] for r in records)),
        "mean_max_energy_bound_violation_kWh": float(np.mean([
            r["max_energy_bound_violation_kWh"] for r in records
        ])),
    }

#画三种方法对比图
def draw_comparison(summaries, cost_limit, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [r["method"] for r in summaries]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, key, label in zip(axes,
                             ("J_C_estimate", "mean_terminal_error_kWh", "mean_net_cost_USD"),
                             ("Discounted constraint cost (kWh)", "Terminal energy error (kWh)",
                              "Net purchase cost (USD)")):
        values = [r[key] for r in summaries]
        ax.bar(labels, values, color=["#4776b4", "#e49a32", "#4d9b76"])
        ax.set_title(label, fontsize=10)
        ax.tick_params(axis="x", labelrotation=20)
        ax.grid(axis="y", alpha=0.2)
        for i, value in enumerate(values):
            ax.annotate(f"{value:.4f}", (i, value), xytext=(0, 4),
                        textcoords="offset points", ha="center", fontsize=8)
        ax.margins(y=0.2)
    axes[0].axhline(cost_limit, color="red", linestyle="--", label="Budget")
    axes[0].legend()
    fig.suptitle("Validation on identical parking scenarios; point estimates")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def validate(model_file, price_file, output_dir, repeats=5, seed=2026):
    if repeats < 1:
        raise ValueError("每个日期至少生成一组场景。")
    torch.set_num_threads(2)
    model_file, price_file, output_dir = map(Path, (model_file, price_file, output_dir))
    checkpoint = torch.load(model_file, map_location="cpu", weights_only=True)
    config = EVConfig(**checkpoint["env_config"])
    policy = GaussianPolicy().double()
    policy.load_state_dict(checkpoint["policy_state_dict"])
    policy.eval()
    original_parameters = [p.detach().clone() for p in policy.parameters()]
    scenarios, num_days = make_validation_scenarios(price_file, config, repeats, seed)
    print("评估模型：", model_file.resolve(), flush=True)
    print("模型训练轮数：", checkpoint["iteration"], flush=True)
    print(f"验证日期数：{num_days}；每种方法使用同样的{len(scenarios)}组停车场景。", flush=True)
    summaries, all_records = [], []
    for method in ("CPO_stochastic", "CPO_mean", "SP_immediate"):
        env = create_env(price_file, config)
        records = evaluate_method(method, policy, env, scenarios, seed)
        summary = summarize(records, config)
        summaries.append(summary)
        all_records.extend(records)
        print(f"{method}: JC={summary['J_C_estimate']:.6f}, "
              f"离站误差={summary['mean_terminal_error_kWh']:.6f} kWh, "
              f"净购电费用={summary['mean_net_cost_USD']:.6f} USD, "
              f"样本均值预算检查={summary['empirical_mean_cost_within_budget']}", flush=True)
    assert all(torch.equal(before, after) for before, after in zip(original_parameters, policy.parameters()))
    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(output_dir / "validation_episodes.csv", all_records)
    write_csv(output_dir / "validation_summary.csv", summaries)
    (output_dir / "validation_scenarios.json").write_text(
        json.dumps(scenarios, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = {
        "model": str(model_file.resolve()), "model_iteration": checkpoint["iteration"],
        "model_sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
        "prices": str(price_file.resolve()), "price_sha256": hashlib.sha256(price_file.read_bytes()).hexdigest(),
        "env_config": asdict(config), "seed": seed, "repeats_per_date": repeats,
        "num_days": num_days, "num_scenarios": len(scenarios), "summaries": summaries,
        "interpretation": "Finite validation sample point estimates; not a safety guarantee. Stochastic policy is the CPO constraint target; mean policy is evaluated separately.",
        "training_parameters_changed": False, "test_set_used": False,
    }
    (output_dir / "validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    draw_comparison(summaries, config.cost_limit, output_dir / "validation_comparison.png")
    print("\n验证完成，结果保存到：", output_dir.resolve(), flush=True)
    print("True只表示这批验证场景的均值满足预算；不能据此保证全部场景安全。", flush=True)
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",default=None)
    parser.add_argument("--repeats",type=int,default=5)
    parser.add_argument("--seed",type=int,default=2026)
    parser.add_argument("--output-dir",default=None)
    args=parser.parse_args(argv)
    if args.repeats<1:raise ValueError("repeats must be positive.")
    if args.model:
        model=Path(args.model).resolve()
    else:
        markers=list((PROJECT_ROOT/"outputs/cpo_runs").glob("run_train40_test_*/training_complete.json"))
        if not markers:
            raise FileNotFoundError("找不到已完成训练的新运行。请先运行新版训练脚本，或通过 --model 指定模型。")
        marker=max(markers,key=lambda p:p.stat().st_mtime_ns)
        completion=json.loads(marker.read_text(encoding="utf-8"))
        model=marker.parent/"model_last.pt"
        digest=hashlib.sha256(model.read_bytes()).hexdigest()
        if digest!=completion["model_sha256"]:
            raise ValueError("模型与训练完成记录不一致，请显式指定需要验证的检查点。")
    if not model.is_file():raise FileNotFoundError(str(model))
    digest=hashlib.sha256(model.read_bytes()).hexdigest()
    output=Path(args.output_dir).resolve() if args.output_dir else (
        model.parent/datetime.now().strftime("validation_after_training_%Y%m%d_%H%M%S_%f"))
    report=validate(model,PROJECT_ROOT/"data/processed/validation_prices.csv",output,
                    repeats=args.repeats,seed=args.seed)
    assert hashlib.sha256(model.read_bytes()).hexdigest()==digest
    return report


if __name__=="__main__":
    main()
