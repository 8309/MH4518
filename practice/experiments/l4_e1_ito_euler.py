from __future__ import annotations

import argparse
import math

import matplotlib.pyplot as plt
import numpy as np

from _common import finalize_experiment, print_brief, save_plot
from mh4518_sim.core import begin_timer, build_parser, make_rng, record_check


EXPERIMENT_ID = "l4_e1_ito_euler"


def parse_args() -> argparse.Namespace:
    """用途: 解析 L4-E1 参数, 控制 Euler 误差阶实验设置.
    参数来源(Parameter source):
    - 无参数.
    返回流向(Return flow):
    - 返回 `argparse.Namespace`: 在本文件 `main()` 中赋值给 `args`, 用于误差阶实验配置.
    """
    parser = build_parser("L4-E1: Itô process Euler discretization errors")  # 用法: build_parser(description: str) -> argparse.ArgumentParser.
    parser.add_argument("--s0", type=float, default=100.0)  # 用法: add_argument(...) -> argparse.Action.
    parser.add_argument("--mu", type=float, default=0.08)
    parser.add_argument("--sigma", type=float, default=0.25)
    parser.add_argument("--grid-min", type=int, default=16)
    return parser.parse_args()  # 用法: parse_args(args=None) -> argparse.Namespace.


def simulate_euler_and_exact_terminal(
    s0: float,
    mu: float,
    sigma: float,
    n_steps: int,
    horizon: float,
    n_paths: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """用途: 在同一高斯噪声下同时生成 Euler 与 exact 终值, 返回强误差和弱误差代理.
    参数来源(Parameter source):
    - s0/mu/sigma: 在本文件 `main()` 的循环中由 `args.s0/args.mu/args.sigma` 传入.
    - n_steps: 在本文件 `main()` 中由循环变量 `n_steps` 传入.
    - horizon: 在本文件 `main()` 中由 `args.horizon` 传入.
    - n_paths: 在本文件 `main()` 中由局部变量 `n_paths` 传入.
    - rng: 在本文件 `main()` 中由变量 `rng` 传入.
    返回流向(Return flow):
    - 返回 `(s_euler, s_exact, strong, weak)`: 在本文件 `main()` 中解包, 其中误差进入 `strong_errors/weak_errors`, 终值在最粗网格时保存到 `coarse_euler/coarse_exact`.
    """
    dt = horizon / n_steps
    sdt = math.sqrt(dt)  # 用法: math.sqrt(x: float) -> float.

    z = rng.standard_normal(size=(n_paths, n_steps))  # 用法: Generator.standard_normal(size=...) -> np.ndarray.

    s_euler = np.full(n_paths, s0, dtype=float)  # 用法: np.full(shape, fill_value, dtype=...) -> np.ndarray.
    for k in range(n_steps):
        s_euler = s_euler + mu * s_euler * dt + sigma * s_euler * sdt * z[:, k]

    log_growth = ((mu - 0.5 * sigma * sigma) * dt + sigma * sdt * z).sum(axis=1)  # 用法: ndarray.sum(axis=...) -> np.ndarray.
    s_exact = s0 * np.exp(log_growth)  # 用法: np.exp(x) -> np.ndarray.

    strong = float(np.mean(np.abs(s_euler - s_exact)))  # 用法: np.abs(x) -> np.ndarray, np.mean(a) -> scalar.
    weak = float(abs(np.mean((s_euler * s_euler) - (s_exact * s_exact))))  # 用法: abs(x) -> float.
    return s_euler, s_exact, strong, weak


def main() -> None:
    """用途: 对多组 dt 估计 Euler 强/弱误差阶并可视化对比.
    参数来源(Parameter source):
    - 无参数.
    返回流向(Return flow):
    - 返回 `None`: 作为脚本入口执行实验, 生成误差阶结果和图像并打印摘要.
    """
    # 实验说明:
    # 即将做什么: 在多组 dt 下比较 Euler 与 exact 终值, 估计 strong/weak error 收敛阶.
    # 预计产出: strong/weak 斜率、误差曲线、coarse grid 下 Euler vs exact 终值对比图.
    args = parse_args()  # 用法: parse_args() -> argparse.Namespace.
    t0 = begin_timer()  # 用法: begin_timer() -> float.
    rng = make_rng(args.seed)  # 用法: make_rng(seed: int) -> np.random.Generator.

    # 阶段进度:
    # 已完成: 参数读取与随机源初始化.
    # 下一步: 构建时间步网格并逐网格运行 Euler/exact 终值比较.

    n_paths = max(2_000, args.n_paths)
    max_steps = max(32, args.n_steps)

    grid: list[int] = []
    g = max(4, args.grid_min)
    while g < max_steps:
        grid.append(g)  # 用法: list.append(x) -> None.
        g *= 2
    grid.append(max_steps)
    grid = sorted(set(grid))  # 用法: set(iterable) -> set, sorted(iterable) -> list.

    dts: list[float] = []
    strong_errors: list[float] = []
    weak_errors: list[float] = []
    coarse_euler = coarse_exact = None

    for n_steps in grid:
        s_euler, s_exact, strong, weak = simulate_euler_and_exact_terminal(  # 用法: simulate_euler_and_exact_terminal(...) -> tuple[np.ndarray, np.ndarray, float, float].
            s0=args.s0,
            mu=args.mu,
            sigma=args.sigma,
            n_steps=n_steps,
            horizon=args.horizon,
            n_paths=n_paths,
            rng=rng,
        )
        dts.append(args.horizon / n_steps)
        strong_errors.append(strong)
        weak_errors.append(weak)
        if n_steps == min(grid):  # 用法: min(iterable) -> int.
            coarse_euler = s_euler
            coarse_exact = s_exact

    dts_arr = np.asarray(dts)  # 用法: np.asarray(a) -> np.ndarray.
    strong_arr = np.asarray(strong_errors)
    weak_arr = np.asarray(weak_errors)

    strong_slope = float(np.polyfit(np.log(dts_arr), np.log(np.maximum(strong_arr, 1e-14)), 1)[0])  # 用法: np.polyfit(x, y, deg) -> np.ndarray.
    weak_slope = float(np.polyfit(np.log(dts_arr), np.log(np.maximum(weak_arr, 1e-14)), 1)[0])

    # 阶段进度:
    # 已完成: 误差序列和误差阶估计计算完成.
    # 下一步: 构建检查项并写入统一输出文件.

    checks = [
        record_check(  # 用法: record_check(...) -> dict.
            "strong_error_rate",
            0.30 <= strong_slope <= 0.80,
            "Euler strong error should decay approximately with order 1/2",
            value=strong_slope,
            threshold="[0.30, 0.80]",
        ),
        record_check(
            "weak_error_rate",
            0.40 <= weak_slope <= 1.40,
            "Euler weak error should decay approximately with order 1",
            value=weak_slope,
            threshold="[0.40, 1.40]",
        ),
        record_check(
            "error_decreases_with_refinement",
            (strong_arr[-1] < strong_arr[0]) and (weak_arr[-1] < weak_arr[0]),
            "Refining dt should reduce strong/weak errors",
            value=float(strong_arr[-1] / strong_arr[0]),
            threshold="< 1",
        ),
    ]

    summary_stats = {
        "grid_n_steps": grid,
        "dts": dts_arr.tolist(),  # 用法: ndarray.tolist() -> list.
        "strong_errors": strong_arr.tolist(),
        "weak_errors": weak_arr.tolist(),
        "strong_slope": strong_slope,
        "weak_slope": weak_slope,
    }

    rows = []
    for n_steps, dt, se, we in zip(grid, dts_arr, strong_arr, weak_arr):  # 用法: zip(*iterables) -> iterator.
        rows.append(
            {
                "n_steps": int(n_steps),
                "dt": float(dt),
                "strong_error": float(se),
                "weak_error": float(we),
            }
        )

    config = {
        "seed": args.seed,
        "n_paths": args.n_paths,
        "n_steps": args.n_steps,
        "horizon": args.horizon,
        "s0": args.s0,
        "mu": args.mu,
        "sigma": args.sigma,
        "grid_min": args.grid_min,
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
    # 已完成: 指标文件已写入输出目录.
    # 下一步: 绘制误差阶图和 coarse-grid 分布对比图, 最后打印简报.

    plt.figure(figsize=(7.4, 3.8))
    plt.loglog(dts_arr, strong_arr, "o-", label="strong error")  # 用法: plt.loglog(x, y, ...) -> list[Line2D].
    plt.loglog(dts_arr, weak_arr, "s-", label="weak error")
    plt.xlabel("dt")
    plt.ylabel("error")
    plt.title("Euler Error vs Time Step")
    plt.legend()
    save_plot(output_dir / "euler_error_rates.png", args.no_plot)

    if coarse_euler is not None and coarse_exact is not None:
        plt.figure(figsize=(7.4, 3.8))
        plt.hist(coarse_exact, bins=40, alpha=0.6, label="exact terminal")
        plt.hist(coarse_euler, bins=40, alpha=0.6, label="euler terminal")
        plt.xlabel("S_T")
        plt.ylabel("count")
        plt.title("Why Euler Is Not Exact (Coarse Grid)")
        plt.legend()
        save_plot(output_dir / "euler_vs_exact_terminal_hist.png", args.no_plot)

    # 阶段进度:
    # 已完成: 诊断图生成完成.
    # 下一步: 汇总通过状态并输出 PASS/FAIL.
    all_passed = all(c["passed"] for c in checks)
    print_brief(output_dir, all_passed)


if __name__ == "__main__":
    main()
