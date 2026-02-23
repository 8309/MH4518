from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np

from _common import finalize_experiment, print_brief, save_plot
from mh4518_sim.continuous import simulate_gbm_exact
from mh4518_sim.core import begin_timer, build_parser, make_rng, record_check


EXPERIMENT_ID = "l1_e2_scenario_payoff"


def parse_args() -> argparse.Namespace:
    """用途: 解析 L1-E2 实验参数并返回命名空间(namespace).
    参数来源(Parameter source):
    - 无参数.
    返回流向(Return flow):
    - 返回 `argparse.Namespace`: 在本文件 `main()` 中赋值给 `args`, 用于场景与期权实验参数读取.
    """
    parser = build_parser("L1-E2: Scenario analysis and option payoff")  # 用法: build_parser(description: str) -> argparse.ArgumentParser. 返回解析器对象.
    parser.add_argument("--sell-price", type=float, default=2.0)  # 用法: add_argument(...) -> argparse.Action. 返回参数动作对象.
    parser.add_argument("--buy-cost", type=float, default=1.2)  # 用法同上.
    parser.add_argument("--salvage", type=float, default=0.2)  # 用法同上.
    parser.add_argument("--strike", type=float, default=100.0)  # 用法同上.
    parser.add_argument("--s0", type=float, default=100.0)  # 用法同上.
    parser.add_argument("--mu", type=float, default=0.08)  # 用法同上.
    parser.add_argument("--sigma", type=float, default=0.20)  # 用法同上.
    return parser.parse_args()  # 用法: parse_args(args=None) -> argparse.Namespace. 返回已解析参数.


def daily_profit(order_qty: np.ndarray, demand: np.ndarray, sell: float, cost: float, salvage: float) -> np.ndarray:
    """用途: 计算单日报童模型利润(news-vendor profit), 支持向量化输入.
    参数来源(Parameter source):
    - order_qty: 在本文件 `main()` 中由 `fixed_order` 或 `adaptive_order` 传入.
    - demand: 在本文件 `main()` 中由变量 `demands` 传入.
    - sell/cost/salvage: 在本文件 `main()` 中由 `args.sell_price/args.buy_cost/args.salvage` 传入.
    返回流向(Return flow):
    - 返回 `np.ndarray`: 在本文件 `main()` 中分别赋值给 `p_fixed` 和 `p_adapt`, 再聚合为总利润统计.
    """
    sold = np.minimum(order_qty, demand)  # 用法: np.minimum(x1, x2) -> np.ndarray. 返回逐元素最小值数组.
    leftover = np.maximum(order_qty - demand, 0.0)  # 用法: np.maximum(x1, x2) -> np.ndarray. 返回逐元素最大值数组.
    return sell * sold + salvage * leftover - cost * order_qty


def main() -> None:
    """用途: 执行情景分析与期权 payoff 对比, 输出指标与图表.
    参数来源(Parameter source):
    - 无参数.
    返回流向(Return flow):
    - 返回 `None`: 作为脚本入口执行实验, 通过 `practice/outputs` 和终端 JSON 摘要输出结果.
    """
    # 实验说明:
    # 即将做什么: 比较报童模型策略利润, 并验证欧式期权 payoff 的基本关系.
    # 预计产出: 策略利润分布、payoff 分布、parity/zero-sum 检查结果.
    args = parse_args()  # 用法: parse_args() -> argparse.Namespace. 返回实验参数.
    t0 = begin_timer()  # 用法: begin_timer() -> float. 返回计时起点.
    rng = make_rng(args.seed)  # 用法: make_rng(seed: int) -> np.random.Generator. 返回随机数生成器.

    # 阶段进度:
    # 已完成: 参数解析、计时器启动和随机源初始化.
    # 下一步: 生成需求场景和 GBM 终值, 计算策略利润与期权 payoff.

    n_scenarios = max(200, args.n_paths)  # 用法: max(a, b) -> int. 返回场景条数.
    n_days = max(20, args.n_steps)  # 用法: max(a, b) -> int. 返回天数.

    demand_levels = np.array([20, 21, 22, 23, 24, 25], dtype=float)  # 用法: np.array(obj, dtype=...) -> np.ndarray. 返回需求水平数组.
    demand_probs = np.array([0.06, 0.14, 0.30, 0.24, 0.16, 0.10], dtype=float)  # 用法同上, 返回概率数组.

    demands = rng.choice(demand_levels, size=(n_scenarios, n_days), p=demand_probs)  # 用法: Generator.choice(a, size=..., p=...) -> np.ndarray. 返回离散抽样矩阵.

    fixed_order = np.full((n_scenarios, n_days), 23.0)  # 用法: np.full(shape, fill_value) -> np.ndarray. 返回固定订货量矩阵.

    adaptive_order = np.empty((n_scenarios, n_days), dtype=float)  # 用法: np.empty(shape, dtype=...) -> np.ndarray. 返回未初始化数组.
    adaptive_order[:, 0] = 23.0
    adaptive_order[:, 1:] = demands[:, :-1]

    p_fixed = daily_profit(fixed_order, demands, args.sell_price, args.buy_cost, args.salvage)  # 用法: daily_profit(...) -> np.ndarray. 返回逐日利润矩阵.
    p_adapt = daily_profit(adaptive_order, demands, args.sell_price, args.buy_cost, args.salvage)  # 用法同上, 返回逐日利润矩阵.

    total_fixed = p_fixed.sum(axis=1)  # 用法: ndarray.sum(axis=...) -> np.ndarray. 返回每条场景的总利润.
    total_adapt = p_adapt.sum(axis=1)  # 用法同上, 返回每条场景的总利润.

    gbm_paths = simulate_gbm_exact(  # 用法: simulate_gbm_exact(...) -> np.ndarray. 返回 GBM 价格路径矩阵, 形状为(n_paths, n_steps+1).
        s0=args.s0,
        mu=args.mu,
        sigma=args.sigma,
        n_steps=max(1, args.n_steps),  # 用法: max(a, b) -> int.
        horizon=args.horizon,
        n_paths=n_scenarios,
        rng=rng,
    )
    st = gbm_paths[:, -1]
    k = args.strike

    call_long = np.maximum(st - k, 0.0)  # 用法: np.maximum(x1, x2) -> np.ndarray. 返回看涨多头 payoff.
    put_long = np.maximum(k - st, 0.0)  # 用法: np.maximum(x1, x2) -> np.ndarray. 返回看跌多头 payoff.
    call_short = -call_long
    put_short = -put_long

    parity_err = np.max(np.abs((call_long - put_long) - (st - k)))  # 用法: np.abs(x) -> np.ndarray, np.max(a) -> scalar. 返回 put-call parity 最大绝对误差.
    zero_sum_call = np.max(np.abs(call_long + call_short))  # 用法: np.max(np.abs(...)) -> scalar. 返回多空抵消误差.
    zero_sum_put = np.max(np.abs(put_long + put_short))  # 用法: np.max(np.abs(...)) -> scalar. 返回多空抵消误差.

    # 阶段进度:
    # 已完成: 场景模拟与 payoff 计算, 已得到核心误差指标.
    # 下一步: 构建 checks 和 summary_stats, 并写出统一结果文件.

    checks = [
        record_check(  # 用法: record_check(name, passed, detail, value, threshold) -> dict. 返回检查项字典.
            "scenario_policy_comparison_stable",
            float(total_fixed.mean()) >= float(total_adapt.mean()) - 0.2,
            "Fixed order strategy should be at least comparable to lag-adaptive strategy",
            value=float(total_fixed.mean() - total_adapt.mean()),
            threshold=">= -0.2",
        ),
        record_check(
            "put_call_payoff_parity",
            parity_err < 1e-10,
            "Pathwise payoff parity C-P = S_T-K should hold",
            value=float(parity_err),
            threshold="< 1e-10",
        ),
        record_check(
            "long_short_zero_sum",
            zero_sum_call < 1e-12 and zero_sum_put < 1e-12,
            "Long/short payoff should offset pathwise",
            value=float(max(zero_sum_call, zero_sum_put)),  # 用法: max(a, b) -> float.
            threshold="< 1e-12",
        ),
    ]

    summary_stats = {
        "scenario_mean_fixed": float(total_fixed.mean()),
        "scenario_mean_adaptive": float(total_adapt.mean()),
        "scenario_p10_fixed": float(np.quantile(total_fixed, 0.10)),  # 用法: np.quantile(a, q) -> scalar/ndarray. 返回分位数.
        "scenario_p10_adaptive": float(np.quantile(total_adapt, 0.10)),
        "call_payoff_mean": float(call_long.mean()),
        "put_payoff_mean": float(put_long.mean()),
        "put_call_parity_max_abs_error": float(parity_err),
    }

    rows = [
        {"metric": "scenario_total_profit_fixed_mean", "value": float(total_fixed.mean())},
        {"metric": "scenario_total_profit_adaptive_mean", "value": float(total_adapt.mean())},
        {"metric": "call_payoff_mean", "value": float(call_long.mean())},
        {"metric": "put_payoff_mean", "value": float(put_long.mean())},
        {"metric": "put_call_parity_max_abs_error", "value": float(parity_err)},
    ]

    config = {
        "seed": args.seed,
        "n_paths": args.n_paths,
        "n_steps": args.n_steps,
        "horizon": args.horizon,
        "sell_price": args.sell_price,
        "buy_cost": args.buy_cost,
        "salvage": args.salvage,
        "strike": args.strike,
        "s0": args.s0,
        "mu": args.mu,
        "sigma": args.sigma,
    }

    output_dir = finalize_experiment(  # 用法: finalize_experiment(...) -> Path. 返回输出目录路径.
        args=args,
        experiment_id=EXPERIMENT_ID,
        start_time=t0,
        config=config,
        summary_stats=summary_stats,
        concept_checks=checks,
        summary_rows=rows,
    )

    # 阶段进度:
    # 已完成: metrics.json 与 summary.csv 已落盘.
    # 下一步: 生成利润和 payoff 分布图, 最后打印实验简报.

    plt.figure(figsize=(7.2, 3.8))  # 用法: plt.figure(...) -> Figure. 返回图对象.
    plt.hist(total_fixed, bins=35, alpha=0.65, label="fixed order")  # 用法: plt.hist(x, ...) -> tuple[np.ndarray, np.ndarray, BarContainer].
    plt.hist(total_adapt, bins=35, alpha=0.55, label="adaptive order")  # 用法同上.
    plt.xlabel("total profit over scenario")  # 用法: plt.xlabel(str) -> Text.
    plt.ylabel("count")  # 用法: plt.ylabel(str) -> Text.
    plt.title("Scenario Analysis: Strategy Profit Distribution")  # 用法: plt.title(str) -> Text.
    plt.legend()  # 用法: plt.legend(...) -> Legend.
    save_plot(output_dir / "scenario_profit_hist.png", args.no_plot)  # 用法: save_plot(path: Path, no_plot: bool) -> None.

    plt.figure(figsize=(7.2, 3.8))
    plt.hist(call_long, bins=35, alpha=0.7, label="call long payoff")
    plt.hist(put_long, bins=35, alpha=0.7, label="put long payoff")
    plt.xlabel("payoff")
    plt.ylabel("count")
    plt.title("Option Payoff Distribution")
    plt.legend()
    save_plot(output_dir / "option_payoff_hist.png", args.no_plot)

    # 阶段进度:
    # 已完成: 诊断图输出完成.
    # 下一步: 汇总检查状态并输出 PASS/FAIL.
    all_passed = all(c["passed"] for c in checks)  # 用法: all(iterable) -> bool. 返回是否全部通过.
    print_brief(output_dir, all_passed)  # 用法: print_brief(output_dir: Path, overall: bool) -> None. 输出简报.


if __name__ == "__main__":
    main()  # 用法: main() -> None. 脚本入口.
