from __future__ import annotations

import math
import warnings

import numpy as np


def lcg_uniform(
    n: int,
    seed: int,
    a: int = 1_103_515_245,
    c: int = 12_345,
    m: int = 2**31,
) -> np.ndarray:
    """用途: 生成线性同余发生器(LCG, linear congruential generator)均匀样本.
    参数来源(Parameter source):
    - n: 在 `practice/experiments/l2_e1_inverse_transform.py` 的 `main()` 中由变量 `n` 传入.
    - seed: 在 `l2_e1` 的 `main()` 中由 `args.seed` 传入.
    - a/c/m: 使用默认参数, 未在实验脚本中覆写.
    返回流向(Return flow):
    - 返回 `np.ndarray`: 在 `l2_e1` 的 `main()` 中赋值给 `u_lcg`, 用于均匀分布矩检验.
    """
    if n <= 0:
        return np.array([], dtype=float)  # 用法: np.array(obj, dtype=...) -> np.ndarray.

    x = int(seed) % m  # 用法: int(x) -> int.
    out = np.empty(n, dtype=float)  # 用法: np.empty(shape, dtype=...) -> np.ndarray.
    for i in range(n):
        x = (a * x + c) % m
        out[i] = x / m
    return out


def inverse_exponential(u: np.ndarray, lam: float) -> np.ndarray:
    """用途: 对 Uniform 样本执行指数分布 inverse transform 采样.
    参数来源(Parameter source):
    - u: 在 `l2_e1` 的 `main()` 中由 `u_np = rng.uniform(size=n)` 传入.
    - lam: 在 `l2_e1` 的 `main()` 中由 `args.lam` 传入.
    返回流向(Return flow):
    - 返回 `np.ndarray`: 在 `l2_e1` 的 `main()` 中赋值给 `x_exp`, 用于均值/方差和 KS 检验.
    """
    if lam <= 0:
        raise ValueError("lam must be positive")

    uu = np.clip(np.asarray(u, dtype=float), 1e-12, 1.0 - 1e-12)  # 用法: np.asarray(a, dtype=...) -> np.ndarray, np.clip(a, a_min, a_max) -> np.ndarray.
    return -np.log1p(-uu) / lam  # 用法: np.log1p(x) -> np.ndarray. 返回 log(1+x).


def inverse_binomial(n_trials: int, p: float, u: np.ndarray) -> np.ndarray:
    """用途: 对 Binomial(n,p) 使用 cdf 反解(min{k:F(k)>=u})进行逆变换采样.
    参数来源(Parameter source):
    - n_trials: 在 `l2_e1` 的 `main()` 中由 `args.binom_n` 传入.
    - p: 在 `l2_e1` 的 `main()` 中由 `args.binom_p` 传入.
    - u: 在 `l2_e1` 的 `main()` 中由 `rng.uniform(size=n)` 传入.
    返回流向(Return flow):
    - 返回 `np.ndarray`: 在 `l2_e1` 的 `main()` 中赋值给 `x_bin`, 用于卡方拟合优度检验和矩统计.
    """
    if n_trials < 0:
        raise ValueError("n_trials must be nonnegative")
    if not (0.0 <= p <= 1.0):
        raise ValueError("p must be in [0,1]")

    uu = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    if n_trials == 0:
        return np.zeros_like(uu, dtype=int)  # 用法: np.zeros_like(a, dtype=...) -> np.ndarray.
    if p == 0.0:
        return np.zeros_like(uu, dtype=int)
    if p == 1.0:
        return np.full_like(uu, fill_value=n_trials, dtype=int)  # 用法: np.full_like(a, fill_value, dtype=...) -> np.ndarray.

    pmf = np.empty(n_trials + 1, dtype=float)
    pmf[0] = (1.0 - p) ** n_trials
    ratio = p / (1.0 - p)
    for k in range(n_trials):
        pmf[k + 1] = pmf[k] * (n_trials - k) / (k + 1) * ratio

    cdf = np.cumsum(pmf)  # 用法: np.cumsum(a) -> np.ndarray.
    cdf[-1] = 1.0
    return np.searchsorted(cdf, uu, side="left")  # 用法: np.searchsorted(a, v, side=...) -> np.ndarray|int.


def rejection_normal_from_laplace(
    n: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """用途: 使用 Laplace proposal 做 acceptance-rejection 生成标准正态样本.
    参数来源(Parameter source):
    - n: 在 `practice/experiments/l2_e2_rejection_normals_mvn.py` 的 `main()` 中由变量 `n` 传入.
    - rng: 在 `l2_e2` 的 `main()` 中由 `make_rng(args.seed)` 结果变量 `rng` 传入.
    返回流向(Return flow):
    - 返回 `(samples, acceptance_rate)`: 在 `l2_e2` 的 `main()` 中解包为 `x_rej, acc_rate`, 分别用于分布检验和接受率检查.
    """
    if n <= 0:
        return np.array([], dtype=float), float("nan")

    c_const = math.sqrt(2.0 * math.e / math.pi)  # 用法: math.sqrt(x: float) -> float.
    accepted: list[float] = []
    proposed = 0

    while len(accepted) < n:
        x = rng.laplace(loc=0.0, scale=1.0)  # 用法: Generator.laplace(loc=..., scale=..., size=None) -> float|np.ndarray.
        u = rng.uniform()  # 用法: Generator.uniform(...) -> float|np.ndarray.
        fx = (1.0 / math.sqrt(2.0 * math.pi)) * math.exp(-(x * x) / 2.0)  # 用法: math.exp(x: float) -> float.
        gx = 0.5 * math.exp(-abs(x))  # 用法: abs(x) -> float.
        if u <= fx / (c_const * gx):
            accepted.append(x)  # 用法: list.append(x) -> None.
        proposed += 1

    return np.asarray(accepted, dtype=float), len(accepted) / proposed  # 用法: np.asarray(a, dtype=...) -> np.ndarray.


def box_muller(n: int, rng: np.random.Generator) -> np.ndarray:
    """用途: 使用 Box-Muller 变换生成标准正态样本.
    参数来源(Parameter source):
    - n: 在 `l2_e2` 的 `main()` 中由变量 `n` 传入.
    - rng: 在 `l2_e2` 的 `main()` 中由变量 `rng` 传入.
    返回流向(Return flow):
    - 返回 `np.ndarray`: 在 `l2_e2` 的 `main()` 中赋值给 `x_bm`, 用于矩统计和正态性检验.
    """
    if n <= 0:
        return np.array([], dtype=float)

    m = (n + 1) // 2
    u1 = np.clip(rng.uniform(size=m), 1e-12, 1.0 - 1e-12)
    u2 = rng.uniform(size=m)
    r = np.sqrt(-2.0 * np.log(u1))  # 用法: np.log(x) -> np.ndarray, np.sqrt(x) -> np.ndarray.
    z1 = r * np.cos(2.0 * np.pi * u2)  # 用法: np.cos(x) -> np.ndarray.
    z2 = r * np.sin(2.0 * np.pi * u2)  # 用法: np.sin(x) -> np.ndarray.

    z = np.empty(2 * m, dtype=float)
    z[0::2] = z1
    z[1::2] = z2
    return z[:n]


def marsaglia_bray(n: int, rng: np.random.Generator) -> np.ndarray:
    """用途: 使用 Marsaglia-Bray(polar Box-Muller)生成标准正态样本.
    参数来源(Parameter source):
    - n: 在 `l2_e2` 的 `main()` 中由变量 `n` 传入.
    - rng: 在 `l2_e2` 的 `main()` 中由变量 `rng` 传入.
    返回流向(Return flow):
    - 返回 `np.ndarray`: 在 `l2_e2` 的 `main()` 中赋值给 `x_mb`, 用于矩统计和正态性检验.
    """
    if n <= 0:
        return np.array([], dtype=float)

    out = np.empty(n, dtype=float)
    idx = 0
    while idx < n:
        uv = rng.uniform(-1.0, 1.0, size=2)  # 用法: Generator.uniform(low, high, size=...) -> np.ndarray.
        s = float(uv[0] * uv[0] + uv[1] * uv[1])
        if s <= 0.0 or s >= 1.0:
            continue

        fac = math.sqrt(-2.0 * math.log(s) / s)
        out[idx] = uv[0] * fac
        idx += 1
        if idx < n:
            out[idx] = uv[1] * fac
            idx += 1
    return out


def covariance_factor(
    cov: np.ndarray,
    method: str = "cholesky",
) -> tuple[np.ndarray, str, str | None]:
    """用途: 计算协方差分解矩阵 A, 满足 A A^T 近似 cov.
    参数来源(Parameter source):
    - cov: 在 `mvn_samples()` 内部由其参数 `cov` 传入, 以及在 `l2_e2` 的 `main()` 中由 `cov_psd` 直接传入.
    - method: 在 `mvn_samples()` 中由参数 `method` 转传, 或在 `l2_e2` 中固定传入 `"cholesky_auto"`.
    返回流向(Return flow):
    - 返回 `(A, method_name, warning_msg)`: 在 `mvn_samples()` 中取 `A` 生成相关噪声; 在 `l2_e2` 中解包为 `factor_method/factor_warn` 写入统计结果.
    """
    mat = np.asarray(cov, dtype=float)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError("cov must be a square matrix")

    if method not in {"cholesky", "eigen", "cholesky_auto"}:
        raise ValueError("method must be one of cholesky/eigen/cholesky_auto")

    if method == "cholesky":
        a = np.linalg.cholesky(mat)  # 用法: np.linalg.cholesky(a) -> np.ndarray.
        return a, "cholesky", None

    if method == "eigen":
        vals, vecs = np.linalg.eigh(mat)  # 用法: np.linalg.eigh(a) -> tuple[np.ndarray, np.ndarray].
        vals = np.clip(vals, 0.0, None)
        a = vecs @ np.diag(np.sqrt(vals))  # 用法: np.diag(v) -> np.ndarray.
        return a, "eigen", None

    try:
        a = np.linalg.cholesky(mat)
        return a, "cholesky", None
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(mat)
        vals = np.clip(vals, 0.0, None)
        a = vecs @ np.diag(np.sqrt(vals))
        msg = "Cholesky failed; fallback to eigen decomposition."
        warnings.warn(msg, RuntimeWarning)  # 用法: warnings.warn(message, category=...) -> None.
        return a, "eigen", msg


def mvn_samples(
    mean: np.ndarray,
    cov: np.ndarray,
    n: int,
    method: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """用途: 根据给定均值和协方差生成多元正态样本(multivariate normal samples).
    参数来源(Parameter source):
    - mean: 在 `l2_e2` 的 `main()` 中由变量 `mu` 传入.
    - cov: 在 `l2_e2` 的 `main()` 中由变量 `cov` 传入.
    - n: 在 `l2_e2` 的 `main()` 中由变量 `n` 传入.
    - method: 在 `l2_e2` 的 `main()` 中固定传入 `"cholesky_auto"`.
    - rng: 在 `l2_e2` 的 `main()` 中由变量 `rng` 传入.
    返回流向(Return flow):
    - 返回 `np.ndarray`: 在 `l2_e2` 的 `main()` 中赋值给 `x_mvn`, 用于样本均值/协方差/相关结构误差计算.
    """
    mu = np.asarray(mean, dtype=float)
    if mu.ndim != 1:
        raise ValueError("mean must be 1D")
    if n <= 0:
        return np.empty((0, mu.size), dtype=float)

    a, _, _ = covariance_factor(cov, method=method)  # 用法: covariance_factor(cov: np.ndarray, method: str) -> tuple[np.ndarray, str, str|None].
    z = rng.standard_normal(size=(n, mu.size))  # 用法: Generator.standard_normal(size=...) -> np.ndarray.
    return mu + z @ a.T
