from __future__ import annotations

import argparse
import math

import matplotlib.pyplot as plt
import numpy as np

from _common import finalize_experiment, print_brief, save_plot
from mh4518_sim.core import begin_timer, build_parser, ci_mean, make_rng, record_check


EXPERIMENT_ID = "l1_e1_mc_lln_clt"


def parse_args() -> argparse.Namespace:
    """用途: 构建并解析命令行参数, 返回参数命名空间(namespace).
    参数来源(Parameter source):
    - 无参数.
    返回流向(Return flow):
    - 返回 `argparse.Namespace`: 在本文件 `main()` 中赋值给变量 `args`, 后续用于全部实验配置取值.
    """
    parser = build_parser("L1-E1: Monte Carlo convergence under LLN/CLT")  # 用法: build_parser(description: str) -> argparse.ArgumentParser. 返回值: 参数解析器(parser)对象.
    parser.add_argument("--n-grid", type=int, default=7, help="number of sample sizes on log-grid")  # 用法: ArgumentParser.add_argument(...) -> argparse.Action. 返回值: 参数动作(action)描述对象.
    parser.add_argument("--n-rep", type=int, default=200, help="replications for CLT coverage")  # 用法: ArgumentParser.add_argument(...) -> argparse.Action. 返回值: 参数动作(action)描述对象.
    return parser.parse_args()  # 用法: ArgumentParser.parse_args(args=None) -> argparse.Namespace. 返回值: 已解析参数.


def main() -> None:
    """用途: 执行 L1-E1 实验, 输出统计结果、检查项和图表文件.
    参数来源(Parameter source):
    - 无参数.
    返回流向(Return flow):
    - 返回 `None`: 作为脚本入口执行完整实验流程, 通过文件输出和终端摘要返回结果.
    """
    # 实验说明:
    # 即将做什么: 用 Monte Carlo 估计积分, 验证 LLN/CLT 与误差阶 O(n^-1/2).
    # 预计产出: 收敛斜率、置信区间覆盖率、结果表格和诊断图像.
    args = parse_args()  # 用法: parse_args() -> argparse.Namespace. 返回值: 命令行参数命名空间.
    t0 = begin_timer()  # 用法: begin_timer() -> float. 返回值: 高精度计时起点(秒).
    rng = make_rng(args.seed)  # 用法: make_rng(seed: int) -> np.random.Generator. 返回值: 随机数生成器(random number generator).

    # 阶段进度:
    # 已完成: 参数解析、计时器启动和随机源初始化.
    # 下一步: 生成不同样本量下的 MC 估计并统计误差.

    max_n = max(200, int(args.n_paths))  # 用法: int(x) -> int, max(a, b) -> int. 返回值: 样本上限.

    # 先分解函数调用, 便于逐行标注用途和返回类型.
    n_min = max(50, max_n // 32)  # 用法: max(a, b) -> int. 返回值: 几何网格最小样本量.
    raw_grid = np.geomspace(n_min, max_n, num=max(4, args.n_grid))  # 用法: np.geomspace(start, stop, num=...) -> np.ndarray. 返回值: 几何间隔网格数组.
    int_grid = raw_grid.astype(int)  # 用法: ndarray.astype(dtype) -> np.ndarray. 返回值: 转换后的整型数组.
    sample_sizes = np.unique(int_grid)  # 用法: np.unique(ar) -> np.ndarray. 返回值: 去重并排序后的样本量数组.

    # Formula: I = E[f(U)] with U~Unif(0,1), f(u)=exp(-u^2).
    # true value I = integral_0^1 exp(-x^2) dx = sqrt(pi)/2 * erf(1).
    sqrt_pi = math.sqrt(math.pi)  # 用法: math.sqrt(x: float) -> float. 返回值: 平方根.
    erf_1 = math.erf(1.0)  # 用法: math.erf(x: float) -> float. 返回值: 误差函数(error function)值.
    true_value = 0.5 * sqrt_pi * erf_1

    estimates: list[float] = []
    errors: list[float] = []
    rows: list[dict] = []

    for n in sample_sizes:
        u = rng.uniform(size=n)  # 用法: Generator.uniform(low=0.0, high=1.0, size=n) -> np.ndarray. 返回值: U(0,1) 样本数组.
        f = np.exp(-(u * u))  # 用法: np.exp(x) -> np.ndarray. 返回值: 逐元素指数值.
        est = float(np.mean(f))  # 用法: np.mean(a) -> np.floating, float(x) -> float. 返回值: 样本均值的 Python 浮点数.
        err = abs(est - true_value)  # 用法: abs(x) -> float. 返回值: 绝对误差.

        estimates.append(est)  # 用法: list.append(x) -> None. 返回值: None, 副作用是将估计值追加到列表.
        errors.append(err)  # 用法: list.append(x) -> None. 返回值: None, 副作用是将误差追加到列表.
        rows.append(  # 用法: list.append(x) -> None. 返回值: None, 副作用是将输出行(dict)追加到列表.
            {
                "sample_size": int(n),  # 用法: int(x) -> int. 返回值: 可序列化整数.
                "estimate": est,
                "true_value": true_value,
                "abs_error": err,
            }
        )

    # MC error should scale roughly as O(n^-1/2).
    errors_arr = np.asarray(errors)  # 用法: np.asarray(a) -> np.ndarray. 返回值: 数组视图或拷贝.
    safe_errors = np.maximum(errors_arr, 1e-14)  # 用法: np.maximum(x1, x2) -> np.ndarray. 返回值: 逐元素最大值数组.

    log_n = np.log(sample_sizes)  # 用法: np.log(x) -> np.ndarray. 返回值: 自然对数数组.
    log_err = np.log(safe_errors)  # 用法: np.log(x) -> np.ndarray. 返回值: 自然对数数组.
    fit_coef = np.polyfit(log_n, log_err, deg=1)  # 用法: np.polyfit(x, y, deg) -> np.ndarray. 返回值: 多项式系数数组.
    slope = float(fit_coef[0])  # 用法: float(x) -> float. 返回值: 斜率.

    n_cov = min(max_n, 4_000)  # 用法: min(a, b) -> int. 返回值: 覆盖率实验使用的样本量.
    cover = 0
    rep_estimates: list[float] = []
    n_rep = max(20, args.n_rep)  # 用法: max(a, b) -> int. 返回值: 重复次数下限约束.

    for _ in range(n_rep):
        u = rng.uniform(size=n_cov)  # 用法: Generator.uniform(...) -> np.ndarray. 返回值: U(0,1) 样本.
        f = np.exp(-(u * u))  # 用法: np.exp(x) -> np.ndarray. 返回值: 函数值数组.
        m, low, high = ci_mean(f, alpha=0.05)  # 用法: ci_mean(x: np.ndarray, alpha: float) -> tuple[float, float, float]. 返回值: 均值和置信区间上下界.
        rep_estimates.append(m)  # 用法: list.append(x) -> None. 返回值: None, 副作用是将每次重复的估计均值加入列表.
        if low <= true_value <= high:
            cover += 1

    coverage = cover / n_rep

    # 阶段进度:
    # 已完成: 主模拟与覆盖率实验, 已得到核心统计量(slope, coverage, abs_error).
    # 下一步: 构建概念检查项并整理 summary_stats/rows.

    checks = [
        record_check(  # 用法: record_check(name: str, passed: bool, detail: str, value: float|None, threshold: str|None) -> dict. 返回值: 检查项字典.
            "mc_rate_close_to_half",
            -0.75 <= slope <= -0.25,
            "MC log-log error slope should be around -0.5",
            value=slope,
            threshold="[-0.75, -0.25]",
        ),
        record_check(  # 用法: record_check(name: str, passed: bool, detail: str, value: float|None, threshold: str|None) -> dict. 返回值: 检查项字典.
            "clt_ci_coverage",
            0.88 <= coverage <= 0.99,
            "95% CI empirical coverage should be close to nominal level",
            value=coverage,
            threshold="[0.88, 0.99]",
        ),
        record_check(  # 用法: record_check(name: str, passed: bool, detail: str, value: float|None, threshold: str|None) -> dict. 返回值: 检查项字典.
            "largest_n_accuracy",
            errors[-1] < 0.02,
            "Largest sample size estimate should be close to true integral",
            value=float(errors[-1]),  # 用法: float(x) -> float. 返回值: Python 浮点数.
            threshold="< 0.02",
        ),
    ]

    mean_rep = float(np.mean(rep_estimates))  # 用法: np.mean(a) -> np.floating, float(x) -> float. 返回值: 重复实验均值.

    summary_stats = {
        "true_value": true_value,
        "slope_log_error_vs_log_n": slope,
        "coverage_95ci": coverage,
        "largest_n_abs_error": float(errors[-1]),  # 用法: float(x) -> float. 返回值: Python 浮点数.
        "mean_rep_estimate": mean_rep,
    }

    config = {
        "seed": args.seed,
        "n_paths": args.n_paths,
        "n_steps": args.n_steps,
        "horizon": args.horizon,
        "n_grid": args.n_grid,
        "n_rep": args.n_rep,
    }

    output_dir = finalize_experiment(  # 用法: finalize_experiment(...) -> pathlib.Path. 返回值: 当前实验输出目录路径.
        args=args,
        experiment_id=EXPERIMENT_ID,
        start_time=t0,
        config=config,
        summary_stats=summary_stats,
        concept_checks=checks,
        summary_rows=rows,
    )

    # 阶段进度:
    # 已完成: metrics.json 与 summary.csv 已写入输出目录.
    # 下一步: 生成收敛图与 CLT 直方图, 再给出终端简报.

    plt.figure(figsize=(7.2, 3.8))  # 用法: plt.figure(...) -> matplotlib.figure.Figure. 返回值: 图对象.
    plt.loglog(sample_sizes, errors, marker="o", label="|estimate - truth|")  # 用法: plt.loglog(x, y, ...) -> list[Line2D]. 返回值: 折线对象列表.

    log_c = float(np.mean(np.log(safe_errors) + 0.5 * np.log(sample_sizes)))  # 用法: np.log(...) -> np.ndarray, np.mean(...) -> np.floating, float(...) -> float. 返回值: `log_c` 标量.
    c = math.exp(log_c)  # 用法: math.exp(x: float) -> float. 返回值: 指数值.
    ref_curve = c / np.sqrt(sample_sizes)  # 用法: np.sqrt(x) -> np.ndarray. 返回值: 平方根数组.

    plt.loglog(sample_sizes, ref_curve, "--", label="O(n^-1/2) reference")  # 用法: plt.loglog(...) -> list[Line2D]. 返回值: 折线对象列表.
    plt.xlabel("sample size n")  # 用法: plt.xlabel(str) -> Text. 返回值: 坐标轴标签对象.
    plt.ylabel("absolute error")  # 用法: plt.ylabel(str) -> Text. 返回值: 坐标轴标签对象.
    plt.title("L1-E1 Monte Carlo Convergence")  # 用法: plt.title(str) -> Text. 返回值: 标题对象.
    plt.legend()  # 用法: plt.legend(...) -> Legend. 返回值: 图例对象.
    save_plot(output_dir / "convergence.png", args.no_plot)  # 用法: save_plot(path: Path, no_plot: bool) -> None. 返回值: None, 根据开关保存或关闭图像.

    plt.figure(figsize=(6.5, 3.8))  # 用法: plt.figure(...) -> Figure. 返回值: 图对象.
    plt.hist(rep_estimates, bins=30, alpha=0.8, color="#1f77b4")  # 用法: plt.hist(x, ...) -> tuple[np.ndarray, np.ndarray, BarContainer]. 返回值: 直方图统计和图元.
    plt.axvline(true_value, color="black", linestyle="--", label="true value")  # 用法: plt.axvline(x, ...) -> Line2D. 返回值: 竖线对象.
    plt.xlabel("replicated estimator")  # 用法: plt.xlabel(str) -> Text. 返回值: 坐标轴标签对象.
    plt.ylabel("count")  # 用法: plt.ylabel(str) -> Text. 返回值: 坐标轴标签对象.
    plt.title("CLT View of MC Estimator")  # 用法: plt.title(str) -> Text. 返回值: 标题对象.
    plt.legend()  # 用法: plt.legend(...) -> Legend. 返回值: 图例对象.
    save_plot(output_dir / "clt_hist.png", args.no_plot)  # 用法: save_plot(path: Path, no_plot: bool) -> None. 返回值: None.

    # 阶段进度:
    # 已完成: 图像输出已结束.
    # 下一步: 汇总通过状态并打印 PASS/FAIL 简报.
    all_passed = all(c["passed"] for c in checks)  # 用法: all(iterable) -> bool. 返回值: 是否全部通过.
    print_brief(output_dir, all_passed)  # 用法: print_brief(output_dir: Path, overall: bool) -> None. 返回值: None, 副作用是打印简要状态.


if __name__ == "__main__":
    main()  # 用法: main() -> None. 返回值: None, 作为脚本入口执行实验.
