from __future__ import annotations

import argparse
import math

import matplotlib.pyplot as plt
import numpy as np

from _common import finalize_experiment, print_brief, save_plot
from mh4518_sim.continuous import simulate_gbm_euler, simulate_gbm_exact, simulate_gbm_multid_exact
from mh4518_sim.core import begin_timer, build_parser, make_rng, record_check


EXPERIMENT_ID = "l4_e2_gbm_exact_multid"


def parse_args() -> argparse.Namespace:
    """用途: 解析 L4-E2 参数, 控制单维和多维 GBM 验证实验.
    参数来源(Parameter source):
    - 无参数.
    返回流向(Return flow):
    - 返回 `argparse.Namespace`: 在本文件 `main()` 中赋值给 `args`, 用于 GBM 实验配置读取.
    """
    parser = build_parser("L4-E2: GBM exact (single + multidimensional)")  # 用法: build_parser(description: str) -> argparse.ArgumentParser.
    parser.add_argument("--s0", type=float, default=100.0)  # 用法: add_argument(...) -> argparse.Action.
    parser.add_argument("--mu", type=float, default=0.08)
    parser.add_argument("--sigma", type=float, default=0.22)
    return parser.parse_args()  # 用法: parse_args(args=None) -> argparse.Namespace.


def main() -> None:
    """用途: 验证 GBM exact 与 Euler 差异, 并校验多维相关结构保持性.
    参数来源(Parameter source):
    - 无参数.
    返回流向(Return flow):
    - 返回 `None`: 作为脚本入口执行实验, 生成统计与图像文件并打印状态摘要.
    """
    # 实验说明:
    # 即将做什么: 验证单维 GBM exact 与 Euler 差异, 并检查多维 GBM 相关结构保持.
    # 预计产出: 单维理论矩误差、exact-euler 差距、multid covariance/correlation 误差图.
    args = parse_args()  # 用法: parse_args() -> argparse.Namespace.
    t0 = begin_timer()  # 用法: begin_timer() -> float.
    rng = make_rng(args.seed)  # 用法: make_rng(seed: int) -> np.random.Generator.

    # 阶段进度:
    # 已完成: 参数解析和随机源初始化.
    # 下一步: 分别完成单维 exact/euler 与多维 exact 路径模拟.

    n_paths = max(3_000, args.n_paths)
    n_steps = max(16, args.n_steps)

    exact_paths = simulate_gbm_exact(  # 用法: simulate_gbm_exact(...) -> np.ndarray. 返回单维 GBM exact 路径矩阵.
        s0=args.s0,
        mu=args.mu,
        sigma=args.sigma,
        n_steps=n_steps,
        horizon=args.horizon,
        n_paths=n_paths,
        rng=rng,
    )

    coarse_steps = max(8, min(32, n_steps // 8 if n_steps >= 32 else n_steps))  # 用法: min(a, b) -> int, max(a, b) -> int.
    euler_paths = simulate_gbm_euler(  # 用法: simulate_gbm_euler(...) -> np.ndarray. 返回 Euler 路径矩阵.
        s0=args.s0,
        mu=args.mu,
        sigma=args.sigma,
        n_steps=coarse_steps,
        horizon=args.horizon,
        n_paths=n_paths,
        rng=rng,
    )

    st_exact = exact_paths[:, -1]
    st_euler = euler_paths[:, -1]

    theo_mean = args.s0 * math.exp(args.mu * args.horizon)  # 用法: math.exp(x: float) -> float.
    theo_var = (args.s0**2) * math.exp(2 * args.mu * args.horizon) * (
        math.exp(args.sigma * args.sigma * args.horizon) - 1.0
    )

    exact_mean = float(np.mean(st_exact))
    exact_var = float(np.var(st_exact))
    euler_mean = float(np.mean(st_euler))
    euler_var = float(np.var(st_euler))

    exact_mean_rel_err = abs(exact_mean - theo_mean) / max(1e-12, abs(theo_mean))
    exact_var_rel_err = abs(exact_var - theo_var) / max(1e-12, abs(theo_var))
    exact_euler_mean_gap = abs(exact_mean - euler_mean)

    s0_vec = np.array([100.0, 80.0, 120.0], dtype=float)  # 用法: np.array(obj, dtype=...) -> np.ndarray.
    mu_vec = np.array([0.08, 0.06, 0.10], dtype=float)
    vol = np.array([0.20, 0.25, 0.18], dtype=float)
    corr = np.array(
        [
            [1.0, 0.35, 0.25],
            [0.35, 1.0, 0.40],
            [0.25, 0.40, 1.0],
        ],
        dtype=float,
    )
    cov = np.diag(vol) @ corr @ np.diag(vol)  # 用法: np.diag(v) -> np.ndarray. 返回对角矩阵.

    multi_paths = simulate_gbm_multid_exact(  # 用法: simulate_gbm_multid_exact(...) -> np.ndarray. 返回多维 GBM 路径张量.
        s0=s0_vec,
        mu=mu_vec,
        cov=cov,
        n_steps=n_steps,
        horizon=args.horizon,
        n_paths=n_paths,
        rng=rng,
    )
    st_multi = multi_paths[:, -1, :]
    log_ret = np.log(st_multi / s0_vec)  # 用法: np.log(x) -> np.ndarray.

    theo_log_mean = (mu_vec - 0.5 * np.diag(cov)) * args.horizon
    theo_log_cov = cov * args.horizon
    emp_log_mean = log_ret.mean(axis=0)
    emp_log_cov = np.cov(log_ret.T, ddof=1)  # 用法: np.cov(m, ddof=...) -> np.ndarray.

    mean_rel_err = float(np.linalg.norm(emp_log_mean - theo_log_mean) / max(1e-12, np.linalg.norm(theo_log_mean)))  # 用法: np.linalg.norm(x) -> float.
    cov_rel_err = float(np.linalg.norm(emp_log_cov - theo_log_cov, ord="fro") / np.linalg.norm(theo_log_cov, ord="fro"))

    target_corr = theo_log_cov / np.outer(np.sqrt(np.diag(theo_log_cov)), np.sqrt(np.diag(theo_log_cov)))  # 用法: np.outer(a, b) -> np.ndarray.
    sample_corr = emp_log_cov / np.outer(np.sqrt(np.diag(emp_log_cov)), np.sqrt(np.diag(emp_log_cov)))
    corr_max_abs_err = float(np.max(np.abs(sample_corr - target_corr)))  # 用法: np.abs(x) -> np.ndarray, np.max(a) -> scalar.

    # 阶段进度:
    # 已完成: 单维/多维核心统计量计算完成.
    # 下一步: 构建 checks 与 summary, 并输出统一指标文件.

    checks = [
        record_check(  # 用法: record_check(...) -> dict.
            "single_gbm_exact_matches_theory",
            exact_mean_rel_err < 0.03 and exact_var_rel_err < 0.10,
            "Exact GBM terminal moments should match theoretical moments",
            value=float(max(exact_mean_rel_err, exact_var_rel_err)),
            threshold="mean err <3%, var err <10%",
        ),
        record_check(
            "single_euler_not_exact_demo",
            exact_euler_mean_gap > 0.02,
            "Euler and exact terminal means should differ on coarse discretization",
            value=float(exact_euler_mean_gap),
            threshold="> 0.02",
        ),
        record_check(
            "multid_logreturn_covariance",
            cov_rel_err < 0.18 and corr_max_abs_err < 0.08,
            "Multidimensional GBM should preserve target covariance/correlation structure",
            value=float(max(cov_rel_err, corr_max_abs_err)),
            threshold="cov err <0.18 and corr err <0.08",
        ),
    ]

    summary_stats = {
        "single_exact_mean": exact_mean,
        "single_exact_var": exact_var,
        "single_theoretical_mean": theo_mean,
        "single_theoretical_var": theo_var,
        "single_exact_mean_rel_error": exact_mean_rel_err,
        "single_exact_var_rel_error": exact_var_rel_err,
        "single_euler_mean": euler_mean,
        "single_euler_var": euler_var,
        "single_exact_euler_mean_gap": exact_euler_mean_gap,
        "multid_emp_log_mean": emp_log_mean.tolist(),  # 用法: ndarray.tolist() -> list.
        "multid_theo_log_mean": theo_log_mean.tolist(),
        "multid_cov_rel_error": cov_rel_err,
        "multid_corr_max_abs_error": corr_max_abs_err,
    }

    rows = [
        {"metric": "single_exact_mean", "value": exact_mean, "target": theo_mean},
        {"metric": "single_exact_var", "value": exact_var, "target": theo_var},
        {"metric": "single_exact_euler_mean_gap", "value": exact_euler_mean_gap},
        {"metric": "multid_cov_rel_error", "value": cov_rel_err, "target": 0.18},
        {"metric": "multid_corr_max_abs_error", "value": corr_max_abs_err, "target": 0.08},
    ]

    config = {
        "seed": args.seed,
        "n_paths": args.n_paths,
        "n_steps": args.n_steps,
        "horizon": args.horizon,
        "s0": args.s0,
        "mu": args.mu,
        "sigma": args.sigma,
        "coarse_steps": coarse_steps,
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
    # 已完成: metrics 和 summary 已写入输出目录.
    # 下一步: 生成单维分布对比图与多维相关误差图, 再打印简报.

    plt.figure(figsize=(7.4, 3.8))
    plt.hist(st_exact, bins=40, alpha=0.6, label="exact")  # 用法: plt.hist(x, ...) -> tuple[np.ndarray, np.ndarray, BarContainer].
    plt.hist(st_euler, bins=40, alpha=0.6, label=f"euler ({coarse_steps} steps)")
    plt.axvline(theo_mean, color="black", linestyle="--", label="theoretical mean")  # 用法: plt.axvline(x, ...) -> Line2D.
    plt.xlabel("S_T")
    plt.ylabel("count")
    plt.title("GBM Exact vs Euler Terminal Distribution")
    plt.legend()
    save_plot(output_dir / "single_gbm_exact_vs_euler.png", args.no_plot)  # 用法: save_plot(path: Path, no_plot: bool) -> None.

    plt.figure(figsize=(6.2, 4.2))
    diff = sample_corr - target_corr
    im = plt.imshow(diff, cmap="coolwarm", vmin=-0.12, vmax=0.12)  # 用法: plt.imshow(X, ...) -> AxesImage.
    plt.colorbar(im, shrink=0.8)  # 用法: plt.colorbar(mappable, ...) -> Colorbar.
    plt.title("Multidimensional GBM Correlation Error")
    plt.xticks(range(3))
    plt.yticks(range(3))
    save_plot(output_dir / "multid_corr_error.png", args.no_plot)

    # 阶段进度:
    # 已完成: 图像输出完成.
    # 下一步: 汇总 checks 结果并输出 PASS/FAIL.
    all_passed = all(c["passed"] for c in checks)
    print_brief(output_dir, all_passed)


if __name__ == "__main__":
    main()
