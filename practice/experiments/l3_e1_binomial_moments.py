from __future__ import annotations

import argparse
import math

import matplotlib.pyplot as plt
import numpy as np

from _common import finalize_experiment, print_brief, save_plot
from mh4518_sim.core import begin_timer, build_parser, make_rng, record_check
from mh4518_sim.discrete import calibrate_binomial_moments, simulate_binomial_paths


EXPERIMENT_ID = "l3_e1_binomial_moments"


def parse_args() -> argparse.Namespace:
    """用途: 解析 L3-E1 参数, 控制二叉树校准与路径实验设置.
    参数来源(Parameter source):
    - 无参数.
    返回流向(Return flow):
    - 返回 `argparse.Namespace`: 在本文件 `main()` 中赋值给 `args`, 用于校准和路径模拟参数读取.
    """
    parser = build_parser("L3-E1: Binomial lattice calibration by method of moments")  # 用法: build_parser(description: str) -> argparse.ArgumentParser.
    parser.add_argument("--mu", type=float, default=0.08)  # 用法: add_argument(...) -> argparse.Action.
    parser.add_argument("--sigma", type=float, default=0.20)
    parser.add_argument("--s0", type=float, default=100.0)
    parser.add_argument("--no-reciprocal", action="store_true", help="disable u=1/d style calibration")
    return parser.parse_args()  # 用法: parse_args(args=None) -> argparse.Namespace.


def main() -> None:
    """用途: 使用 method of moments 校准 binomial lattice, 并验证一步矩匹配.
    参数来源(Parameter source):
    - 无参数.
    返回流向(Return flow):
    - 返回 `None`: 作为脚本入口执行实验并输出结果文件与终端摘要.
    """
    # 实验说明:
    # 即将做什么: 用 method of moments 校准 binomial lattice, 验证一步收益矩匹配.
    # 预计产出: u/d/p 参数、矩误差统计、路径图和一步收益分布图.
    args = parse_args()  # 用法: parse_args() -> argparse.Namespace.
    t0 = begin_timer()  # 用法: begin_timer() -> float.
    rng = make_rng(args.seed)  # 用法: make_rng(seed: int) -> np.random.Generator.

    # 阶段进度:
    # 已完成: 参数解析与随机源初始化.
    # 下一步: 执行 binomial 参数校准并模拟路径.

    n_paths = max(2_000, args.n_paths)  # 用法: max(a, b) -> int.
    n_steps = max(10, args.n_steps)
    dt = args.horizon / n_steps

    u, d, p = calibrate_binomial_moments(  # 用法: calibrate_binomial_moments(mu: float, sigma: float, dt: float, reciprocal_ud: bool=True) -> tuple[float, float, float].
        mu=args.mu,
        sigma=args.sigma,
        dt=dt,
        reciprocal_ud=(not args.no_reciprocal),
    )
    paths = simulate_binomial_paths(  # 用法: simulate_binomial_paths(s0: float, u: float, d: float, p: float, n_steps: int, n_paths: int, rng: Generator) -> np.ndarray.
        s0=args.s0,
        u=u,
        d=d,
        p=p,
        n_steps=n_steps,
        n_paths=n_paths,
        rng=rng,
    )

    step_returns = paths[:, 1:] / paths[:, :-1] - 1.0
    emp_mean_step = float(step_returns.mean())  # 用法: ndarray.mean() -> scalar.
    emp_var_step = float(step_returns.var())  # 用法: ndarray.var() -> scalar.

    target_mean_step = float(math.exp(args.mu * dt) - 1.0)  # 用法: math.exp(x: float) -> float.
    target_var_step = float((args.sigma**2) * dt)

    mean_err = abs(emp_mean_step - target_mean_step)  # 用法: abs(x) -> float.
    var_err = abs(emp_var_step - target_var_step)

    # 阶段进度:
    # 已完成: 校准参数与一步矩统计计算.
    # 下一步: 构建 checks/summary 并输出结果文件.

    checks = [
        record_check(  # 用法: record_check(...) -> dict.
            "lattice_params_valid",
            (u > d > 0.0) and (0.0 < p < 1.0),
            "Binomial parameters must satisfy u>d>0 and p in (0,1)",
            value=float(p),
            threshold="0 < p < 1",
        ),
        record_check(
            "step_mean_match",
            mean_err < max(0.0025, 0.25 * abs(target_mean_step)),
            "Step return mean should match calibrated target",
            value=float(mean_err),
            threshold="abs error small",
        ),
        record_check(
            "step_var_match",
            var_err < max(0.0025, 0.30 * target_var_step),
            "Step return variance should match calibrated target",
            value=float(var_err),
            threshold="abs error small",
        ),
    ]

    summary_stats = {
        "u": float(u),
        "d": float(d),
        "p": float(p),
        "emp_mean_step_return": emp_mean_step,
        "target_mean_step_return": target_mean_step,
        "emp_var_step_return": emp_var_step,
        "target_var_step_return": target_var_step,
    }

    rows = [
        {"metric": "u", "value": float(u)},
        {"metric": "d", "value": float(d)},
        {"metric": "p", "value": float(p)},
        {"metric": "step_mean_emp", "value": emp_mean_step, "target": target_mean_step},
        {"metric": "step_var_emp", "value": emp_var_step, "target": target_var_step},
    ]

    config = {
        "seed": args.seed,
        "n_paths": args.n_paths,
        "n_steps": args.n_steps,
        "horizon": args.horizon,
        "mu": args.mu,
        "sigma": args.sigma,
        "s0": args.s0,
        "reciprocal_ud": not args.no_reciprocal,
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
    # 已完成: metrics 与 summary 已写入输出目录.
    # 下一步: 绘制路径图和收益分布图, 再输出简报.

    plt.figure(figsize=(7.2, 3.8))  # 用法: plt.figure(...) -> Figure.
    n_show = min(20, n_paths)  # 用法: min(a, b) -> int.
    for i in range(n_show):
        plt.plot(paths[i], alpha=0.7, linewidth=0.9)  # 用法: plt.plot(x, y=None, ...) -> list[Line2D].
    plt.xlabel("step")
    plt.ylabel("price")
    plt.title("Binomial Lattice Simulated Paths")
    save_plot(output_dir / "binomial_paths.png", args.no_plot)  # 用法: save_plot(path: Path, no_plot: bool) -> None.

    plt.figure(figsize=(7.2, 3.8))
    plt.hist(step_returns.ravel(), bins=40, alpha=0.8)  # 用法: ndarray.ravel() -> np.ndarray, plt.hist(...) -> tuple[np.ndarray, np.ndarray, BarContainer].
    plt.axvline(target_mean_step, color="black", linestyle="--", label="target mean")  # 用法: plt.axvline(x, ...) -> Line2D.
    plt.xlabel("step return")
    plt.ylabel("count")
    plt.title("Step Return Distribution")
    plt.legend()
    save_plot(output_dir / "step_return_hist.png", args.no_plot)

    # 阶段进度:
    # 已完成: 可视化输出结束.
    # 下一步: 汇总通过状态并打印 PASS/FAIL.
    all_passed = all(c["passed"] for c in checks)  # 用法: all(iterable) -> bool.
    print_brief(output_dir, all_passed)  # 用法: print_brief(output_dir: Path, overall: bool) -> None.


if __name__ == "__main__":
    main()
