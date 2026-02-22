from __future__ import annotations

import argparse
import math

import matplotlib.pyplot as plt
import numpy as np

from _common import finalize_experiment, print_brief, save_plot
from mh4518_sim.core import begin_timer, build_parser, ci_mean, make_rng, record_check


EXPERIMENT_ID = "l1_e1_mc_lln_clt"


def parse_args() -> argparse.Namespace:
    """用途: 构建并解析命令行参数, 返回参数命名空间(namespace)."""
    parser = build_parser("L1-E1: Monte Carlo convergence under LLN/CLT")  # 用法: build_parser(description: str) -> argparse.ArgumentParser. 返回参数解析器(parser)对象.
    parser.add_argument("--n-grid", type=int, default=7, help="number of sample sizes on log-grid")  # 用法: ArgumentParser.add_argument(...) -> argparse.Action. 返回参数动作(action)描述对象.
    parser.add_argument("--n-rep", type=int, default=200, help="replications for CLT coverage")  # 用法: ArgumentParser.add_argument(...) -> argparse.Action. 返回参数动作(action)描述对象.
    return parser.parse_args()  # 用法: ArgumentParser.parse_args(args=None) -> argparse.Namespace. 返回已解析参数.


def main() -> None:
    """用途: 执行 L1-E1 实验, 输出统计结果、检查项和图表文件."""
    args = parse_args()  # 用法: parse_args() -> argparse.Namespace. 返回命令行参数命名空间.
    t0 = begin_timer()  # 用法: begin_timer() -> float. 返回高精度计时起点(秒).
    rng = make_rng(args.seed)  # 用法: make_rng(seed: int) -> np.random.Generator. 返回随机数生成器(random number generator).

    max_n = max(200, int(args.n_paths))  # 用法: int(x) -> int, max(a, b) -> int. 返回样本上限.

    # 先分解函数调用, 便于逐行标注用途和返回类型.
    n_min = max(50, max_n // 32)  # 用法: max(a, b) -> int. 返回几何网格最小样本量.
    raw_grid = np.geomspace(n_min, max_n, num=max(4, args.n_grid))  # 用法: np.geomspace(start, stop, num=...) -> np.ndarray. 返回几何间隔网格数组.
    int_grid = raw_grid.astype(int)  # 用法: ndarray.astype(dtype) -> np.ndarray. 返回转换后的整型数组.
    sample_sizes = np.unique(int_grid)  # 用法: np.unique(ar) -> np.ndarray. 返回去重并排序后的样本量数组.

    # Formula: I = E[f(U)] with U~Unif(0,1), f(u)=exp(-u^2).
    # true value I = integral_0^1 exp(-x^2) dx = sqrt(pi)/2 * erf(1).
    sqrt_pi = math.sqrt(math.pi)  # 用法: math.sqrt(x: float) -> float. 返回平方根.
    erf_1 = math.erf(1.0)  # 用法: math.erf(x: float) -> float. 返回误差函数(error function)值.
    true_value = 0.5 * sqrt_pi * erf_1

    estimates: list[float] = []
    errors: list[float] = []
    rows: list[dict] = []

    for n in sample_sizes:
        u = rng.uniform(size=n)  # 用法: Generator.uniform(low=0.0, high=1.0, size=n) -> np.ndarray. 返回 U(0,1) 样本数组.
        f = np.exp(-(u * u))  # 用法: np.exp(x) -> np.ndarray. 返回逐元素指数值.
        est = float(np.mean(f))  # 用法: np.mean(a) -> np.floating, float(x) -> float. 返回样本均值的 Python 浮点数.
        err = abs(est - true_value)  # 用法: abs(x) -> float. 返回绝对误差.

        estimates.append(est)  # 用法: list.append(x) -> None. 将估计值追加到列表.
        errors.append(err)  # 用法: list.append(x) -> None. 将误差追加到列表.
        rows.append(  # 用法: list.append(x) -> None. 将输出行(dict)追加到列表.
            {
                "sample_size": int(n),  # 用法: int(x) -> int. 转为可序列化整数.
                "estimate": est,
                "true_value": true_value,
                "abs_error": err,
            }
        )

    # MC error should scale roughly as O(n^-1/2).
    errors_arr = np.asarray(errors)  # 用法: np.asarray(a) -> np.ndarray. 返回数组视图或拷贝.
    safe_errors = np.maximum(errors_arr, 1e-14)  # 用法: np.maximum(x1, x2) -> np.ndarray. 返回逐元素最大值数组.

    log_n = np.log(sample_sizes)  # 用法: np.log(x) -> np.ndarray. 返回自然对数数组.
    log_err = np.log(safe_errors)  # 用法: np.log(x) -> np.ndarray. 返回自然对数数组.
    fit_coef = np.polyfit(log_n, log_err, deg=1)  # 用法: np.polyfit(x, y, deg) -> np.ndarray. 返回多项式系数数组.
    slope = float(fit_coef[0])  # 用法: float(x) -> float. 返回斜率.

    n_cov = min(max_n, 4_000)  # 用法: min(a, b) -> int. 返回覆盖率实验使用的样本量.
    cover = 0
    rep_estimates: list[float] = []
    n_rep = max(20, args.n_rep)  # 用法: max(a, b) -> int. 返回重复次数下限约束.

    for _ in range(n_rep):
        u = rng.uniform(size=n_cov)  # 用法: Generator.uniform(...) -> np.ndarray. 返回 U(0,1) 样本.
        f = np.exp(-(u * u))  # 用法: np.exp(x) -> np.ndarray. 返回函数值数组.
        m, low, high = ci_mean(f, alpha=0.05)  # 用法: ci_mean(x: np.ndarray, alpha: float) -> tuple[float, float, float]. 返回均值和置信区间上下界.
        rep_estimates.append(m)  # 用法: list.append(x) -> None. 将每次重复的估计均值加入列表.
        if low <= true_value <= high:
            cover += 1

    coverage = cover / n_rep

    checks = [
        record_check(  # 用法: record_check(name: str, passed: bool, detail: str, value: float|None, threshold: str|None) -> dict. 返回检查项字典.
            "mc_rate_close_to_half",
            -0.75 <= slope <= -0.25,
            "MC log-log error slope should be around -0.5",
            value=slope,
            threshold="[-0.75, -0.25]",
        ),
        record_check(  # 用法同上, 返回 dict.
            "clt_ci_coverage",
            0.88 <= coverage <= 0.99,
            "95% CI empirical coverage should be close to nominal level",
            value=coverage,
            threshold="[0.88, 0.99]",
        ),
        record_check(  # 用法同上, 返回 dict.
            "largest_n_accuracy",
            errors[-1] < 0.02,
            "Largest sample size estimate should be close to true integral",
            value=float(errors[-1]),  # 用法: float(x) -> float.
            threshold="< 0.02",
        ),
    ]

    mean_rep = float(np.mean(rep_estimates))  # 用法: np.mean(a) -> np.floating, float(x) -> float. 返回重复实验均值.

    summary_stats = {
        "true_value": true_value,
        "slope_log_error_vs_log_n": slope,
        "coverage_95ci": coverage,
        "largest_n_abs_error": float(errors[-1]),  # 用法: float(x) -> float.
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

    output_dir = finalize_experiment(  # 用法: finalize_experiment(...) -> pathlib.Path. 返回当前实验输出目录路径.
        args=args,
        experiment_id=EXPERIMENT_ID,
        start_time=t0,
        config=config,
        summary_stats=summary_stats,
        concept_checks=checks,
        summary_rows=rows,
    )

    plt.figure(figsize=(7.2, 3.8))  # 用法: plt.figure(...) -> matplotlib.figure.Figure. 返回图对象.
    plt.loglog(sample_sizes, errors, marker="o", label="|estimate - truth|")  # 用法: plt.loglog(x, y, ...) -> list[Line2D]. 返回折线对象列表.

    log_c = float(np.mean(np.log(safe_errors) + 0.5 * np.log(sample_sizes)))  # 用法: np.log(...) -> np.ndarray, np.mean(...) -> np.floating, float(...) -> float.
    c = math.exp(log_c)  # 用法: math.exp(x: float) -> float. 返回指数值.
    ref_curve = c / np.sqrt(sample_sizes)  # 用法: np.sqrt(x) -> np.ndarray. 返回平方根数组.

    plt.loglog(sample_sizes, ref_curve, "--", label="O(n^-1/2) reference")  # 用法: plt.loglog(...) -> list[Line2D].
    plt.xlabel("sample size n")  # 用法: plt.xlabel(str) -> Text. 返回坐标轴标签对象.
    plt.ylabel("absolute error")  # 用法: plt.ylabel(str) -> Text. 返回坐标轴标签对象.
    plt.title("L1-E1 Monte Carlo Convergence")  # 用法: plt.title(str) -> Text. 返回标题对象.
    plt.legend()  # 用法: plt.legend(...) -> Legend. 返回图例对象.
    save_plot(output_dir / "convergence.png", args.no_plot)  # 用法: save_plot(path: Path, no_plot: bool) -> None. 根据开关保存或关闭图像.

    plt.figure(figsize=(6.5, 3.8))  # 用法: plt.figure(...) -> Figure.
    plt.hist(rep_estimates, bins=30, alpha=0.8, color="#1f77b4")  # 用法: plt.hist(x, ...) -> tuple[np.ndarray, np.ndarray, BarContainer]. 返回直方图统计和图元.
    plt.axvline(true_value, color="black", linestyle="--", label="true value")  # 用法: plt.axvline(x, ...) -> Line2D. 返回竖线对象.
    plt.xlabel("replicated estimator")  # 用法: plt.xlabel(str) -> Text.
    plt.ylabel("count")  # 用法: plt.ylabel(str) -> Text.
    plt.title("CLT View of MC Estimator")  # 用法: plt.title(str) -> Text.
    plt.legend()  # 用法: plt.legend(...) -> Legend.
    save_plot(output_dir / "clt_hist.png", args.no_plot)  # 用法: save_plot(path: Path, no_plot: bool) -> None.

    all_passed = all(c["passed"] for c in checks)  # 用法: all(iterable) -> bool. 返回是否全部通过.
    print_brief(output_dir, all_passed)  # 用法: print_brief(output_dir: Path, overall: bool) -> None. 打印简要状态.


if __name__ == "__main__":
    main()  # 用法: main() -> None. 作为脚本入口执行实验.
