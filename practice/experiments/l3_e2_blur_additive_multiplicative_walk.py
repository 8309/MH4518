from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np

from _common import finalize_experiment, print_brief, save_plot
from mh4518_sim.core import begin_timer, build_parser, make_rng, record_check
from mh4518_sim.discrete import (
    simulate_additive_model,
    simulate_discrete_wiener,
    simulate_multiplicative_model,
)


EXPERIMENT_ID = "l3_e2_blur_additive_multiplicative_walk"


def parse_args() -> argparse.Namespace:
    """用途: 解析 L3-E2 参数, 控制 blur of history 与模型比较实验.
    参数来源(Parameter source):
    - 无参数.
    返回流向(Return flow):
    - 返回 `argparse.Namespace`: 在本文件 `main()` 中赋值给 `args`, 用于实验参数读取.
    """
    parser = build_parser("L3-E2: Blur of history, additive vs multiplicative, discrete Wiener")  # 用法: build_parser(description: str) -> argparse.ArgumentParser.
    parser.add_argument("--mu", type=float, default=0.10)  # 用法: add_argument(...) -> argparse.Action.
    parser.add_argument("--sigma", type=float, default=0.25)
    parser.add_argument("--s0", type=float, default=100.0)
    return parser.parse_args()  # 用法: parse_args(args=None) -> argparse.Namespace.


def annualized_mu_estimates(log_returns: np.ndarray, dt: float, block: int) -> np.ndarray:
    """用途: 将不同频率 block 的 log-return 聚合为年化漂移估计.
    参数来源(Parameter source):
    - log_returns: 在本文件 `main()` 中由变量 `log_r` 传入.
    - dt: 在本文件 `main()` 中由变量 `dt` 传入.
    - block: 在本文件 `main()` 中分别传入常量 `1`, `5`, `21`.
    返回流向(Return flow):
    - 返回 `np.ndarray`: 在本文件 `main()` 中分别赋值给 `mu_est_daily`、`mu_est_weekly`、`mu_est_monthly`.
    """
    n_hist, n_steps = log_returns.shape
    used = (n_steps // block) * block
    arr = log_returns[:, :used].reshape(n_hist, -1, block).sum(axis=2)  # 用法: ndarray.reshape(...) -> np.ndarray, ndarray.sum(axis=...) -> np.ndarray.
    dt_block = dt * block
    v_hat = arr.mean(axis=1) / dt_block  # 用法: ndarray.mean(axis=...) -> np.ndarray.
    sigma2_hat = arr.var(axis=1, ddof=1) / dt_block  # 用法: ndarray.var(axis=..., ddof=...) -> np.ndarray.
    return v_hat + 0.5 * sigma2_hat


def main() -> None:
    """用途: 同时验证漂移估计模糊性、加性/乘性模型差异和离散 Wiener 性质.
    参数来源(Parameter source):
    - 无参数.
    返回流向(Return flow):
    - 返回 `None`: 作为脚本入口执行实验, 输出统计文件、图像和终端简报.
    """
    # 实验说明:
    # 即将做什么: 同时验证 blur of history、加性/乘性价格模型差异和离散 Wiener 增量性质.
    # 预计产出: 漂移估计离散度对比、负价格概率对比、Wiener 路径和相关统计.
    args = parse_args()  # 用法: parse_args() -> argparse.Namespace.
    t0 = begin_timer()  # 用法: begin_timer() -> float.
    rng = make_rng(args.seed)  # 用法: make_rng(seed: int) -> np.random.Generator.

    # 阶段进度:
    # 已完成: 参数读取和随机源初始化.
    # 下一步: 生成 log-return 历史与三类核心模拟(additive/multiplicative/Wiener).

    n_hist = max(500, args.n_paths)  # 用法: max(a, b) -> int.
    n_steps = max(126, args.n_steps)
    horizon = float(args.horizon)  # 用法: float(x) -> float.
    dt = horizon / n_steps

    log_r = (args.mu - 0.5 * args.sigma * args.sigma) * dt + args.sigma * np.sqrt(dt) * rng.standard_normal(  # 用法: np.sqrt(x) -> np.ndarray|float, Generator.standard_normal(size=...) -> np.ndarray.
        size=(n_hist, n_steps)
    )

    mu_est_daily = annualized_mu_estimates(log_r, dt, block=1)  # 用法: annualized_mu_estimates(...) -> np.ndarray.
    mu_est_weekly = annualized_mu_estimates(log_r, dt, block=5)
    mu_est_monthly = annualized_mu_estimates(log_r, dt, block=21)

    std_daily = float(np.std(mu_est_daily, ddof=1))  # 用法: np.std(a, ddof=...) -> scalar.
    std_weekly = float(np.std(mu_est_weekly, ddof=1))
    std_monthly = float(np.std(mu_est_monthly, ddof=1))

    add_paths = simulate_additive_model(  # 用法: simulate_additive_model(...) -> np.ndarray. 返回加性模型路径.
        s0=1.0,
        mu=args.mu,
        sigma=1.2,
        n_steps=n_steps,
        horizon=horizon,
        n_paths=n_hist,
        rng=rng,
    )
    mul_paths = simulate_multiplicative_model(  # 用法: simulate_multiplicative_model(...) -> np.ndarray. 返回乘性模型路径.
        s0=1.0,
        mu=args.mu,
        sigma=1.2,
        n_steps=n_steps,
        horizon=horizon,
        n_paths=n_hist,
        rng=rng,
    )

    add_terminal = add_paths[:, -1]
    mul_terminal = mul_paths[:, -1]
    add_negative_rate = float(np.mean(add_terminal <= 0.0))  # 用法: np.mean(a) -> scalar.
    mul_negative_rate = float(np.mean(mul_terminal <= 0.0))

    w = simulate_discrete_wiener(n_steps=n_steps, horizon=horizon, n_paths=n_hist, rng=rng)  # 用法: simulate_discrete_wiener(...) -> np.ndarray. 返回 Wiener 路径.
    dw = np.diff(w, axis=1)  # 用法: np.diff(a, axis=...) -> np.ndarray. 返回相邻差分.
    dw_mean = float(dw.mean())
    dw_var = float(dw.var())
    target_dw_var = dt
    lag_corr = float(np.corrcoef(dw[:, :-1].ravel(), dw[:, 1:].ravel())[0, 1])  # 用法: ndarray.ravel() -> np.ndarray, np.corrcoef(...) -> np.ndarray.

    # 阶段进度:
    # 已完成: 核心统计量已计算, 包括漂移估计离散度与 Wiener 增量检验量.
    # 下一步: 构建 checks 与摘要结构并写入输出目录.

    checks = [
        record_check(  # 用法: record_check(...) -> dict.
            "blur_of_history_visible",
            std_monthly >= std_daily,
            "Drift estimation uncertainty should not improve by coarse sampling",
            value=float(std_monthly - std_daily),
            threshold=">= 0",
        ),
        record_check(
            "additive_can_be_negative",
            add_negative_rate > 0.03 and mul_negative_rate < 1e-12,
            "Additive model may produce negative prices while multiplicative remains positive",
            value=float(add_negative_rate),
            threshold="> 0.03 (additive)",
        ),
        record_check(
            "wiener_increment_properties",
            abs(dw_mean) < 0.01 and abs(dw_var - target_dw_var) < 0.01 and abs(lag_corr) < 0.05,
            "Discrete Wiener increments should be near iid N(0, dt)",
            value=float(max(abs(dw_mean), abs(dw_var - target_dw_var), abs(lag_corr))),
            threshold="small mean/var/correlation error",
        ),
    ]

    summary_stats = {
        "drift_est_std_daily": std_daily,
        "drift_est_std_weekly": std_weekly,
        "drift_est_std_monthly": std_monthly,
        "additive_negative_terminal_rate": add_negative_rate,
        "multiplicative_negative_terminal_rate": mul_negative_rate,
        "dw_mean": dw_mean,
        "dw_var": dw_var,
        "dw_target_var": target_dw_var,
        "dw_lag1_corr": lag_corr,
    }

    rows = [
        {"metric": "std_mu_hat_daily", "value": std_daily},
        {"metric": "std_mu_hat_weekly", "value": std_weekly},
        {"metric": "std_mu_hat_monthly", "value": std_monthly},
        {"metric": "additive_negative_rate", "value": add_negative_rate},
        {"metric": "multiplicative_negative_rate", "value": mul_negative_rate},
        {"metric": "dw_var", "value": dw_var, "target": target_dw_var},
    ]

    config = {
        "seed": args.seed,
        "n_paths": args.n_paths,
        "n_steps": args.n_steps,
        "horizon": args.horizon,
        "mu": args.mu,
        "sigma": args.sigma,
    }

    output_dir = finalize_experiment(  # 用法: finalize_experiment(...) -> Path.
        args=args,
        experiment_id=EXPERIMENT_ID,
        start_time=t0,
        config=config,
        summary_stats=summary_stats,
        concept_checks=checks,
        summary_rows=rows,
    )

    # 阶段进度:
    # 已完成: 结果文件(metrics/summary)已落盘.
    # 下一步: 绘制三类诊断图并输出终端简报.

    plt.figure(figsize=(7.4, 3.8))
    plt.boxplot([mu_est_daily, mu_est_weekly, mu_est_monthly], labels=["daily", "weekly", "monthly"])  # 用法: plt.boxplot(x, labels=...) -> dict. 返回箱线图图元字典.
    plt.axhline(args.mu, color="black", linestyle="--", label="true mu")  # 用法: plt.axhline(y, ...) -> Line2D.
    plt.ylabel("annualized mu estimate")
    plt.title("Blur of History: Drift Estimation by Sampling Frequency")
    plt.legend()
    save_plot(output_dir / "blur_of_history_boxplot.png", args.no_plot)  # 用法: save_plot(path: Path, no_plot: bool) -> None.

    plt.figure(figsize=(7.4, 3.8))
    plt.hist(add_terminal, bins=40, alpha=0.6, label="additive terminal")
    plt.hist(mul_terminal, bins=40, alpha=0.6, label="multiplicative terminal")
    plt.axvline(0.0, color="black", linestyle="--")
    plt.xlabel("terminal price")
    plt.ylabel("count")
    plt.title("Additive vs Multiplicative Terminal Price")
    plt.legend()
    save_plot(output_dir / "additive_vs_multiplicative_terminal.png", args.no_plot)

    plt.figure(figsize=(7.4, 3.8))
    for i in range(min(20, n_hist)):  # 用法: min(a, b) -> int.
        plt.plot(w[i], alpha=0.7, linewidth=0.8)
    plt.title("Discrete Wiener Paths")
    plt.xlabel("step")
    plt.ylabel("W_t")
    save_plot(output_dir / "discrete_wiener_paths.png", args.no_plot)

    # 阶段进度:
    # 已完成: 图像输出完成.
    # 下一步: 计算总体通过状态并打印 PASS/FAIL.
    all_passed = all(c["passed"] for c in checks)
    print_brief(output_dir, all_passed)


if __name__ == "__main__":
    main()
