##环境验证：放电、越界、限幅、终端分支及输入边界
from pathlib import Path
import numpy as np
from cmdp_no_class import create_env, reset, step, get_state, episode_result


def check_boundaries(price_file):
    env = create_env(price_file)

    # 1. 正常放电：12-6=6；正电价下卖电产生正奖励。
    reset(env, 42, 56, 12.0)
    price = float(env["prices"][42])
    state, reward, cost, done, info = step(env, -6.0) #放电6度
    assert np.isclose(env["energy"], 6.0) #验证电量变为 6 度
    assert np.isclose(reward, 6.0 * price)
    assert cost == 0.0 and done is False
    print("1 正常放电通过：电量=6，约束代价=0。")

    # 2. 中间时刻过充：23+6=29，越界量29-24=5。
    reset(env, 42, 56, 23.0)
    state, reward, cost, done, info = step(env, 6.0)
    assert np.isclose(env["energy"], 29.0)
    assert np.isclose(cost, 5.0)
    assert np.isclose(env["cost_return"], env["config"].gamma * 5.0)
    print("2 电量上界检查通过：电量=29，约束代价=5。")

    # 3. 中间时刻过放：3-6=-3，下界偏差2.4-(-3)=5.4。
    reset(env, 42, 56, 3.0)
    state, reward, cost, done, info = step(env, -6.0)
    assert np.isclose(env["energy"], -3.0)
    assert np.isclose(cost, 5.4)
    print("3 电量下界检查通过：电量=-3，约束代价=5.4。")

    # 4. 超出动作范围时，实际动作分别限制为+6和-6。
    for proposed, executed in [(10.0, 6.0), (-10.0, -6.0)]: #想充/放6度，但限制充/放6度
        reset(env, 42, 56, 12.0)
        state, reward, cost, done, info = step(env, proposed)
        assert info["proposed_action"] == proposed
        assert info["executed_action"] == executed
        assert np.isclose(env["energy"], 12.0 + executed)
        assert np.isclose(reward, -executed * price)
    print("4 动作限幅检查通过：+10变为+6，-10变为-6。")

    # 5. 负电价测试
    original_prices = env["prices"]
    env["prices"] = original_prices.copy()
    try:
        env["prices"][42] = -0.1
        for action, expected_reward in [(6.0, 0.6), (-6.0, -0.6)]:
            reset(env, 42, 56, 12.0)
            state, reward, cost, done, info = step(env, action)
            assert np.isclose(reward, expected_reward)
    finally:
        env["prices"] = original_prices
    print("5 负电价检查通过：买入奖励+0.6，卖出奖励-0.6。")

    # 6. 检查终端代价
    reset(env, 42, 56, 3.0)

    for _ in range(13):
        state, reward, cost, done, info = step(env, 0.0)
        assert cost == 0.0 and done is False

    state, reward, cost, done, info = step(env, -6.0) #先等待13小时，最后1小时放电

    assert done is True
    assert np.isclose(env["energy"], -3.0)
    assert np.isclose(cost, 27.0)

    assert np.isclose(
        episode_result(env)["discounted_cost"],
        env["config"].gamma ** 14 * 27.0,
    )

    print("6 终端分支检查通过：离站电量=-3，终端代价=27。")

    # 7. 离站之后再次执行动作，应被拒绝。
    try:
        step(env, 0.0)
    except RuntimeError:
        print("7 结束保护检查通过：正确拒绝离站后的动作。")
    else:
        raise AssertionError("离站后仍接受动作。")

    # 8. 非法动作应报错，且不应推进状态。
    for bad_action in [np.nan, np.inf, [1.0, 2.0]]:
        reset(env, 42, 56, 12.0)
        try:
            step(env, bad_action)
        except ValueError:
            assert env["t"] == 0 and env["energy"] == 12.0
        else:
            raise AssertionError("非法动作没有被拒绝。")
    print("8 非法输入检查通过：拒绝NaN、无穷和多维动作。")


    # 9. 修改未来价格不应改变当前状态，确保智能体在当下绝对看不到未来的数据
    original_state = reset(env, 42, 56, 12.0)
    original_prices = env["prices"]
    env["prices"] = original_prices.copy()
    try:
        env["prices"][43:] = 9999.0  #修改未来店家
        np.testing.assert_allclose(get_state(env), original_state)
    finally:
        env["prices"] = original_prices
    print("9 信息窗口检查通过：当前状态不包含未来价格。")

    print("\n放电与边界情况检查全部通过。")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    check_boundaries(project_root / "data" / "processed" / "train_prices.csv")