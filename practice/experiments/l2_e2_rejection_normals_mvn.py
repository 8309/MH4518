from __future__ import annotations

import argparse
import math

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from _common import finalize_experiment, print_brief, save_plot
from mh4518_sim.core import begin_timer, build_parser, make_rng, record_check
from mh4518_sim.rng import (
    box_muller,
    covariance_factor,
    marsaglia_bray,
    mvn_samples,
    rejection_normal_from_laplace,
)


EXPERIMENT_ID = "l2_e2_rejection_normals_mvn"


def parse_args() -> argparse.Namespace:
    """用途: 解析 L2-E2 参数, 控制正态生成与多元正态实验规模.
    参数来源(Parameter source):
    - 无参数.
    返回流向(Return flow):
    - 返回 `argparse.Namespace`: 在本文件 `main()` 中赋值给 `args`, 用于样本规模等配置读取.
    """
    parser = build_parser("L2-E2: Rejection sampling, Box-Muller, Marsaglia-Bray, MVN")  # 用法: build_parser(description: str) -> argparse.ArgumentParser. 返回解析器.
    parser.add_argument("--dim", type=int, default=3)  # 用法: add_argument(...) -> argparse.Action. 返回参数动作.
    return parser.parse_args()  # 用法: parse_args(args=None) -> argparse.Namespace. 返回命名空间.


def main() -> None:
    """用途: 比较三种正态采样方法, 并验证多元正态协方差结构.
    参数来源(Parameter source):
    - 无参数.
    返回流向(Return flow):
    - 返回 `None`: 作为脚本入口执行实验, 将统计结果写入输出目录并打印状态摘要.
    """
    # 实验说明:
    # 即将做什么: 比较三种标准正态采样器, 并验证多元正态协方差结构保持.
    # 预计产出: 接受率、矩与正态性统计、MVN 协方差误差和相关误差图.
    args = parse_args()  # 用法: parse_args() -> argparse.Namespace. 返回参数.
    t0 = begin_timer()  # 用法: begin_timer() -> float. 返回计时起点.
    rng = make_rng(args.seed)  # 用法: make_rng(seed: int) -> np.random.Generator. 返回随机数生成器.

    # 阶段进度:
    # 已完成: 参数读取和随机源初始化.
    # 下一步: 运行三种正态采样器与 MVN 采样, 计算关键统计量.

    n = max(4_000, args.n_paths)  # 用法: max(a, b) -> int. 返回样本数.

    x_rej, acc_rate = rejection_normal_from_laplace(n, rng)  # 用法: rejection_normal_from_laplace(n: int, rng: Generator) -> tuple[np.ndarray, float]. 返回样本和接受率.
    x_bm = box_muller(n, rng)  # 用法: box_muller(n: int, rng: Generator) -> np.ndarray. 返回标准正态样本.
    x_mb = marsaglia_bray(n, rng)  # 用法: marsaglia_bray(n: int, rng: Generator) -> np.ndarray. 返回标准正态样本.

    def describe(x: np.ndarray) -> dict:
        """用途: 汇总样本均值、方差与正态性检验 p-value.
        参数来源(Parameter source):
        - x: 在本函数 `main()` 中由 `x_rej`、`x_bm`、`x_mb` 分别传入.
        返回流向(Return flow):
        - 返回 `dict`: 在本函数 `main()` 中赋值给 `d_rej`、`d_bm`、`d_mb`, 用于检查项和摘要统计.
        """
        return {
            "mean": float(np.mean(x)),  # 用法: np.mean(a) -> scalar, float(x) -> float.
            "var": float(np.var(x)),  # 用法: np.var(a) -> scalar, float(x) -> float.
            "normaltest_p": float(stats.normaltest(x).pvalue),  # 用法: stats.normaltest(a) -> NormaltestResult. 返回正态检验结果对象.
        }

    d_rej = describe(x_rej)  # 用法: describe(x: np.ndarray) -> dict. 返回统计摘要字典.
    d_bm = describe(x_bm)  # 用法同上.
    d_mb = describe(x_mb)  # 用法同上.

    mu = np.array([0.5, -0.3, 1.0], dtype=float)  # 用法: np.array(obj, dtype=...) -> np.ndarray. 返回均值向量.
    cov = np.array(
        [
            [1.0, 0.4, 0.2],
            [0.4, 1.2, 0.5],
            [0.2, 0.5, 1.5],
        ],
        dtype=float,
    )  # 用法: np.array(obj, dtype=...) -> np.ndarray. 返回协方差矩阵.

    x_mvn = mvn_samples(mu, cov, n=n, method="cholesky_auto", rng=rng)  # 用法: mvn_samples(mean: np.ndarray, cov: np.ndarray, n: int, method: str, rng: Generator) -> np.ndarray. 返回多元正态样本矩阵.
    emp_mu = x_mvn.mean(axis=0)  # 用法: ndarray.mean(axis=...) -> np.ndarray. 返回样本均值向量.
    emp_cov = np.cov(x_mvn.T, ddof=1)  # 用法: np.cov(m, ddof=...) -> np.ndarray. 返回样本协方差矩阵.
    cov_rel_err = float(np.linalg.norm(emp_cov - cov, ord="fro") / np.linalg.norm(cov, ord="fro"))  # 用法: np.linalg.norm(x, ord=...) -> float. 返回 Frobenius 范数.

    cov_psd = np.array(
        [
            [1.0, 0.9, 0.9],
            [0.9, 0.81, 0.81],
            [0.9, 0.81, 0.81],
        ],
        dtype=float,
    )
    _, factor_method, factor_warn = covariance_factor(cov_psd, method="cholesky_auto")  # 用法: covariance_factor(cov: np.ndarray, method: str) -> tuple[np.ndarray, str, str|None]. 返回分解矩阵、方法名和告警信息.

    target_acc = 1.0 / math.sqrt(2.0 * math.e / math.pi)  # 用法: math.sqrt(x: float) -> float. 返回理论接受率分母的根号项.

    # 阶段进度:
    # 已完成: 核心模拟与统计量计算, 包括 fallback 行为检测.
    # 下一步: 构造 checks 与 summary, 并统一落盘.

    checks = [
        record_check(  # 用法: record_check(...) -> dict. 返回检查项字典.
            "rejection_acceptance_rate",
            0.65 <= acc_rate <= 0.85,
            "Acceptance rate should be close to 1/c for Laplace proposal",
            value=float(acc_rate),
            threshold="[0.65, 0.85]",
        ),
        record_check(
            "normal_generators_moments",
            all(abs(d["mean"]) < 0.07 and abs(d["var"] - 1.0) < 0.08 for d in (d_rej, d_bm, d_mb)),  # 用法: all(iterable) -> bool. 返回是否全部满足条件.
            "All three normal generators should match N(0,1) moments",
            value=float(max(abs(d_rej["mean"]), abs(d_bm["mean"]), abs(d_mb["mean"]))),
            threshold="|mean|<0.07 and |var-1|<0.08",
        ),
        record_check(
            "mvn_covariance_fit",
            cov_rel_err < 0.12,
            "MVN empirical covariance should match target covariance",
            value=cov_rel_err,
            threshold="< 0.12",
        ),
        record_check(
            "eigen_fallback_for_psd",
            factor_method == "eigen",
            "Semi-definite covariance should trigger eigen fallback",
            value=1.0 if factor_method == "eigen" else 0.0,
            threshold='method == "eigen"',
        ),
    ]

    summary_stats = {
        "target_acceptance": target_acc,
        "acceptance_rate": float(acc_rate),
        "rejection_stats": d_rej,
        "box_muller_stats": d_bm,
        "marsaglia_bray_stats": d_mb,
        "mvn_empirical_mean": emp_mu.tolist(),  # 用法: ndarray.tolist() -> list. 返回可 JSON 序列化列表.
        "mvn_cov_relative_error": cov_rel_err,
        "psd_factor_method": factor_method,
        "psd_factor_warning": factor_warn,
    }

    rows = [
        {"metric": "acceptance_rate", "value": float(acc_rate), "target": float(target_acc)},
        {"metric": "rejection_mean", "value": d_rej["mean"], "target": 0.0},
        {"metric": "box_muller_mean", "value": d_bm["mean"], "target": 0.0},
        {"metric": "marsaglia_mean", "value": d_mb["mean"], "target": 0.0},
        {"metric": "mvn_cov_relative_error", "value": cov_rel_err, "target": 0.12},
        {"metric": "psd_factor_method", "value": factor_method, "target": "eigen"},
    ]

    config = {
        "seed": args.seed,
        "n_paths": args.n_paths,
        "n_steps": args.n_steps,
        "horizon": args.horizon,
        "dim": args.dim,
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
    # 已完成: 结构化指标文件已输出.
    # 下一步: 绘制分布与相关误差图, 再打印终端简报.

    plt.figure(figsize=(7.4, 3.8))
    bins = np.linspace(-4, 4, 80)  # 用法: np.linspace(start, stop, num) -> np.ndarray. 返回等距网格.
    plt.hist(x_rej, bins=bins, density=True, alpha=0.45, label="rejection")
    plt.hist(x_bm, bins=bins, density=True, alpha=0.40, label="box-muller")
    plt.hist(x_mb, bins=bins, density=True, alpha=0.40, label="marsaglia-bray")
    grid = np.linspace(-4, 4, 300)
    plt.plot(grid, stats.norm.pdf(grid), "k--", label="N(0,1) pdf")  # 用法: stats.norm.pdf(x) -> np.ndarray, plt.plot(x, y, ...) -> list[Line2D].
    plt.xlabel("x")
    plt.ylabel("density")
    plt.title("Normal Variate Generators")
    plt.legend()
    save_plot(output_dir / "normal_generators.png", args.no_plot)  # 用法: save_plot(path: Path, no_plot: bool) -> None.

    plt.figure(figsize=(7.0, 3.8))
    target_corr = cov / np.outer(np.sqrt(np.diag(cov)), np.sqrt(np.diag(cov)))  # 用法: np.diag(v) -> np.ndarray, np.sqrt(x) -> np.ndarray, np.outer(a, b) -> np.ndarray.
    sample_corr = np.corrcoef(x_mvn.T)  # 用法: np.corrcoef(x) -> np.ndarray. 返回相关系数矩阵.
    diff = sample_corr - target_corr
    im = plt.imshow(diff, cmap="coolwarm", vmin=-0.2, vmax=0.2)  # 用法: plt.imshow(X, ...) -> AxesImage. 返回图像对象.
    plt.colorbar(im, shrink=0.8)  # 用法: plt.colorbar(mappable, ...) -> Colorbar. 返回色条对象.
    plt.title("MVN Correlation Error (sample - target)")
    plt.xticks(range(3))  # 用法: plt.xticks(ticks) -> tuple[list[Text], list[Text]]. 返回刻度对象.
    plt.yticks(range(3))  # 用法: plt.yticks(ticks) -> tuple[list[Text], list[Text]]. 返回刻度对象.
    save_plot(output_dir / "mvn_corr_error.png", args.no_plot)

    # 阶段进度:
    # 已完成: 可视化诊断完成.
    # 下一步: 汇总检查结论并输出 PASS/FAIL.
    all_passed = all(c["passed"] for c in checks)
    print_brief(output_dir, all_passed)


if __name__ == "__main__":
    main()
