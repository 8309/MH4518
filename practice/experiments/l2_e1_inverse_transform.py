from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from _common import finalize_experiment, print_brief, save_plot
from mh4518_sim.core import begin_timer, build_parser, make_rng, record_check
from mh4518_sim.rng import inverse_binomial, inverse_exponential, lcg_uniform


EXPERIMENT_ID = "l2_e1_inverse_transform"


def parse_args() -> argparse.Namespace:
    """用途: 解析 L2-E1 参数, 控制 inverse transform 的目标分布参数.
    参数来源(Parameter source):
    - 无参数.
    返回流向(Return flow):
    - 返回 `argparse.Namespace`: 在本文件 `main()` 中赋值给 `args`, 用于 inverse transform 相关参数读取.
    """
    parser = build_parser("L2-E1: Inverse transform for exponential/binomial")  # 用法: build_parser(description: str) -> argparse.ArgumentParser. 返回解析器.
    parser.add_argument("--lam", type=float, default=1.5)  # 用法: add_argument(...) -> argparse.Action. 返回参数动作.
    parser.add_argument("--binom-n", type=int, default=20)  # 用法同上.
    parser.add_argument("--binom-p", type=float, default=0.35)  # 用法同上.
    return parser.parse_args()  # 用法: parse_args(args=None) -> argparse.Namespace. 返回命名空间.


def main() -> None:
    """用途: 验证 inverse transform 在连续/离散分布下的统计正确性.
    参数来源(Parameter source):
    - 无参数.
    返回流向(Return flow):
    - 返回 `None`: 作为脚本入口执行实验, 输出指标文件、图像文件和终端简报.
    """
    # 实验说明:
    # 即将做什么: 用 inverse transform 生成指数/二项分布样本, 并验证统计正确性.
    # 预计产出: 矩统计、KS/Chi-square 检验结果和两张分布对比图.
    args = parse_args()  # 用法: parse_args() -> argparse.Namespace. 返回参数对象.
    t0 = begin_timer()  # 用法: begin_timer() -> float. 返回计时起点.
    rng = make_rng(args.seed)  # 用法: make_rng(seed: int) -> np.random.Generator. 返回随机数生成器.

    # 阶段进度:
    # 已完成: 参数解析和随机源准备.
    # 下一步: 采样 Uniform, 再转换为目标分布并计算检验统计量.

    n = max(2_000, args.n_paths)  # 用法: max(a, b) -> int. 返回样本数.

    u_lcg = lcg_uniform(n, seed=args.seed)  # 用法: lcg_uniform(n: int, seed: int, ...) -> np.ndarray. 返回 LCG 均匀样本.
    u_np = rng.uniform(size=n)  # 用法: Generator.uniform(size=...) -> np.ndarray. 返回 NumPy 均匀样本.

    lcg_mean = float(u_lcg.mean())  # 用法: ndarray.mean() -> scalar, float(x) -> float. 返回均值.
    lcg_var = float(u_lcg.var())  # 用法: ndarray.var() -> scalar, float(x) -> float. 返回方差.

    x_exp = inverse_exponential(u_np, lam=args.lam)  # 用法: inverse_exponential(u: np.ndarray, lam: float) -> np.ndarray. 返回指数样本.
    exp_mean_theory = 1.0 / args.lam
    exp_var_theory = 1.0 / (args.lam * args.lam)
    exp_mean = float(np.mean(x_exp))  # 用法: np.mean(a) -> scalar. 返回样本均值.
    exp_var = float(np.var(x_exp))  # 用法: np.var(a) -> scalar. 返回样本方差.
    exp_ks = stats.kstest(x_exp, "expon", args=(0.0, 1.0 / args.lam))  # 用法: stats.kstest(rvs, cdf, args=...) -> KstestResult. 返回 KS 检验结果对象.

    x_bin = inverse_binomial(args.binom_n, args.binom_p, rng.uniform(size=n))  # 用法: inverse_binomial(n_trials: int, p: float, u: np.ndarray) -> np.ndarray. 返回二项样本.
    values = np.arange(args.binom_n + 1)  # 用法: np.arange(stop) -> np.ndarray. 返回取值网格.
    obs_counts = np.bincount(x_bin, minlength=args.binom_n + 1)  # 用法: np.bincount(x, minlength=...) -> np.ndarray. 返回频数统计.
    exp_probs = stats.binom.pmf(values, args.binom_n, args.binom_p)  # 用法: stats.binom.pmf(k, n, p) -> np.ndarray. 返回理论 pmf.
    exp_counts = np.maximum(exp_probs * n, 1e-12)  # 用法: np.maximum(x1, x2) -> np.ndarray. 返回期望频数下界保护.
    chi2 = float(np.sum((obs_counts - exp_counts) ** 2 / exp_counts))  # 用法: np.sum(a) -> scalar. 返回卡方统计量.
    df = args.binom_n
    chi2_p = float(stats.chi2.sf(chi2, df=df))  # 用法: stats.chi2.sf(x, df=...) -> float. 返回右尾 p-value.

    bin_mean = float(np.mean(x_bin))
    bin_var = float(np.var(x_bin))
    bin_mean_theory = args.binom_n * args.binom_p
    bin_var_theory = args.binom_n * args.binom_p * (1.0 - args.binom_p)

    # 阶段进度:
    # 已完成: inverse transform 与分布检验统计量计算.
    # 下一步: 构建 checks 与摘要结构, 并写入统一输出文件.

    checks = [
        record_check(  # 用法: record_check(...) -> dict. 返回检查项字典.
            "lcg_uniform_moment",
            abs(lcg_mean - 0.5) < 0.02 and abs(lcg_var - 1.0 / 12.0) < 0.02,
            "LCG uniforms should have near-theoretical mean/variance",
            value=float(max(abs(lcg_mean - 0.5), abs(lcg_var - 1.0 / 12.0))),
            threshold="max error < 0.02",
        ),
        record_check(
            "exp_inverse_transform_distribution",
            exp_ks.pvalue > 0.01,
            "Exponential inverse-transform sample should pass KS test",
            value=float(exp_ks.pvalue),
            threshold="> 0.01",
        ),
        record_check(
            "binomial_inverse_transform_distribution",
            chi2_p > 0.01,
            "Binomial inverse-transform sample should pass chi-square GOF",
            value=chi2_p,
            threshold="> 0.01",
        ),
    ]

    summary_stats = {
        "lcg_mean": lcg_mean,
        "lcg_var": lcg_var,
        "exp_sample_mean": exp_mean,
        "exp_theory_mean": exp_mean_theory,
        "exp_sample_var": exp_var,
        "exp_theory_var": exp_var_theory,
        "exp_ks_pvalue": float(exp_ks.pvalue),
        "bin_sample_mean": bin_mean,
        "bin_theory_mean": float(bin_mean_theory),
        "bin_sample_var": bin_var,
        "bin_theory_var": float(bin_var_theory),
        "bin_chi2_pvalue": chi2_p,
    }

    rows = [
        {"metric": "lcg_mean", "value": lcg_mean, "target": 0.5},
        {"metric": "lcg_var", "value": lcg_var, "target": 1.0 / 12.0},
        {"metric": "exp_mean", "value": exp_mean, "target": exp_mean_theory},
        {"metric": "exp_var", "value": exp_var, "target": exp_var_theory},
        {"metric": "exp_ks_pvalue", "value": float(exp_ks.pvalue), "target": 0.01},
        {"metric": "bin_mean", "value": bin_mean, "target": float(bin_mean_theory)},
        {"metric": "bin_var", "value": bin_var, "target": float(bin_var_theory)},
        {"metric": "bin_chi2_pvalue", "value": chi2_p, "target": 0.01},
    ]

    config = {
        "seed": args.seed,
        "n_paths": args.n_paths,
        "n_steps": args.n_steps,
        "horizon": args.horizon,
        "lam": args.lam,
        "binom_n": args.binom_n,
        "binom_p": args.binom_p,
    }

    output_dir = finalize_experiment(  # 用法: finalize_experiment(...) -> Path. 返回输出目录.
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
    # 下一步: 生成指数与二项分布可视化, 然后输出简报.

    plt.figure(figsize=(7.2, 3.8))  # 用法: plt.figure(...) -> Figure. 返回图对象.
    plt.hist(x_exp, bins=50, density=True, alpha=0.7, label="inverse-transform samples")  # 用法: plt.hist(x, ...) -> tuple[np.ndarray, np.ndarray, BarContainer].
    grid = np.linspace(0.0, np.quantile(x_exp, 0.995), 300)  # 用法: np.quantile(a, q) -> scalar, np.linspace(start, stop, num) -> np.ndarray.
    plt.plot(grid, stats.expon.pdf(grid, scale=1.0 / args.lam), "k--", label="theoretical pdf")  # 用法: stats.expon.pdf(x, scale=...) -> np.ndarray, plt.plot(x, y, ...) -> list[Line2D].
    plt.xlabel("x")
    plt.ylabel("density")
    plt.title("Exponential Sampling by Inverse Transform")
    plt.legend()
    save_plot(output_dir / "exp_inverse_transform.png", args.no_plot)  # 用法: save_plot(path: Path, no_plot: bool) -> None.

    plt.figure(figsize=(7.2, 3.8))
    plt.bar(values, obs_counts / n, alpha=0.7, label="empirical pmf")  # 用法: plt.bar(x, height, ...) -> BarContainer. 返回柱状图容器.
    plt.plot(values, exp_probs, "o--", color="black", label="theoretical pmf")
    plt.xlabel("k")
    plt.ylabel("probability")
    plt.title("Binomial Sampling by Inverse Transform")
    plt.legend()
    save_plot(output_dir / "binom_inverse_transform.png", args.no_plot)

    # 阶段进度:
    # 已完成: 图像生成完成.
    # 下一步: 汇总检查通过状态并打印 PASS/FAIL.
    all_passed = all(c["passed"] for c in checks)  # 用法: all(iterable) -> bool. 返回是否全部通过.
    print_brief(output_dir, all_passed)  # 用法: print_brief(output_dir: Path, overall: bool) -> None.


if __name__ == "__main__":
    main()  # 用法: main() -> None. 脚本入口.
