from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .rng import covariance_factor


def _as_vector(value: np.ndarray | float, size: int) -> np.ndarray:
    """用途: 将标量或向量输入统一转换为长度 size 的向量.
    参数来源(Parameter source):
    - value: 在 `simulate_ito_euler()` 内部由 `mu_fn(x, t)` 或 `sigma_fn(x, t)` 的输出传入.
    - size: 在 `simulate_ito_euler()` 内部由 `n_paths` 传入.
    返回流向(Return flow):
    - 返回 `np.ndarray`: 在 `simulate_ito_euler()` 内部赋值给 `mu` 或 `sigma`, 用于 Euler 更新.
    """
    arr = np.asarray(value, dtype=float)  # 用法: np.asarray(a, dtype=...) -> np.ndarray.
    if arr.ndim == 0:
        return np.full(size, float(arr), dtype=float)  # 用法: np.full(shape, fill_value, dtype=...) -> np.ndarray.
    if arr.shape == (size,):
        return arr
    raise ValueError(f"function output shape mismatch, expected scalar or ({size},)")


def simulate_ito_euler(
    mu_fn: Callable[[np.ndarray, float], np.ndarray | float],
    sigma_fn: Callable[[np.ndarray, float], np.ndarray | float],
    x0: float,
    n_steps: int,
    horizon: float,
    n_paths: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """用途: 使用 Euler scheme 模拟一般 Itô process 路径.
    参数来源(Parameter source):
    - mu_fn/sigma_fn/x0/n_steps/horizon/n_paths/rng: 作为通用接口由调用方传入, 当前实验中未直接调用该函数.
    返回流向(Return flow):
    - 返回 `np.ndarray`: 作为 Itô 过程路径结果回传给调用方, 供后续统计或可视化使用.
    """
    if n_steps <= 0 or n_paths <= 0:
        raise ValueError("n_steps and n_paths must be positive")
    if horizon <= 0:
        raise ValueError("horizon must be positive")

    dt = horizon / n_steps
    sdt = math.sqrt(dt)  # 用法: math.sqrt(x: float) -> float.

    paths = np.empty((n_paths, n_steps + 1), dtype=float)  # 用法: np.empty(shape, dtype=...) -> np.ndarray.
    paths[:, 0] = x0

    x = np.full(n_paths, x0, dtype=float)
    for k in range(n_steps):
        t = k * dt
        z = rng.standard_normal(size=n_paths)  # 用法: Generator.standard_normal(size=...) -> np.ndarray.
        mu = _as_vector(mu_fn(x, t), n_paths)  # 用法: mu_fn(x: np.ndarray, t: float) -> np.ndarray|float, _as_vector(...) -> np.ndarray.
        sigma = _as_vector(sigma_fn(x, t), n_paths)  # 用法: sigma_fn(x: np.ndarray, t: float) -> np.ndarray|float.
        x = x + mu * dt + sigma * sdt * z
        paths[:, k + 1] = x
    return paths


def simulate_gbm_exact(
    s0: float,
    mu: float,
    sigma: float,
    n_steps: int,
    horizon: float,
    n_paths: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """用途: 使用解析增量(exact increment)模拟单维 GBM 路径.
    参数来源(Parameter source):
    - s0/mu/sigma/n_steps/horizon/n_paths/rng: 在 `l1_e2` 和 `l4_e2` 的 `main()` 中由 `args` 与局部变量传入.
    返回流向(Return flow):
    - 返回 `np.ndarray`: 在 `l1_e2` 的 `main()` 中赋值给 `gbm_paths`, 在 `l4_e2` 的 `main()` 中赋值给 `exact_paths`.
    """
    if s0 <= 0:
        raise ValueError("s0 must be positive")
    if sigma < 0:
        raise ValueError("sigma must be nonnegative")
    if n_steps <= 0 or n_paths <= 0 or horizon <= 0:
        raise ValueError("n_steps, n_paths, horizon must be positive")

    dt = horizon / n_steps
    drift = (mu - 0.5 * sigma * sigma) * dt
    diffusion = sigma * math.sqrt(dt) * rng.standard_normal(size=(n_paths, n_steps))
    log_growth = drift + diffusion

    paths = np.empty((n_paths, n_steps + 1), dtype=float)
    paths[:, 0] = s0
    paths[:, 1:] = s0 * np.exp(np.cumsum(log_growth, axis=1))  # 用法: np.cumsum(a, axis=...) -> np.ndarray, np.exp(x) -> np.ndarray.
    return paths


def simulate_gbm_euler(
    s0: float,
    mu: float,
    sigma: float,
    n_steps: int,
    horizon: float,
    n_paths: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """用途: 使用 Euler scheme 模拟单维 GBM 路径.
    参数来源(Parameter source):
    - s0/mu/sigma/n_steps/horizon/n_paths/rng: 在 `practice/experiments/l4_e2_gbm_exact_multid.py` 的 `main()` 中由 `args` 和局部变量传入.
    返回流向(Return flow):
    - 返回 `np.ndarray`: 在 `l4_e2` 的 `main()` 中赋值给 `euler_paths`, 用于与 exact 路径对比.
    """
    if s0 <= 0:
        raise ValueError("s0 must be positive")
    if sigma < 0:
        raise ValueError("sigma must be nonnegative")
    if n_steps <= 0 or n_paths <= 0 or horizon <= 0:
        raise ValueError("n_steps, n_paths, horizon must be positive")

    dt = horizon / n_steps
    sdt = math.sqrt(dt)

    paths = np.empty((n_paths, n_steps + 1), dtype=float)
    paths[:, 0] = s0
    s = np.full(n_paths, s0, dtype=float)
    for k in range(n_steps):
        z = rng.standard_normal(size=n_paths)
        s = s + mu * s * dt + sigma * s * sdt * z
        paths[:, k + 1] = s
    return paths


def simulate_gbm_multid_exact(
    s0: np.ndarray,
    mu: np.ndarray,
    cov: np.ndarray,
    n_steps: int,
    horizon: float,
    n_paths: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """用途: 使用解析增量模拟多维 GBM 路径, 保持目标协方差结构.
    参数来源(Parameter source):
    - s0/mu/cov: 在 `l4_e2` 的 `main()` 中由 `s0_vec/mu_vec/cov` 传入.
    - n_steps/horizon/n_paths/rng: 在 `l4_e2` 的 `main()` 中由局部变量和 `args` 传入.
    返回流向(Return flow):
    - 返回 `np.ndarray`: 在 `l4_e2` 的 `main()` 中赋值给 `multi_paths`, 用于终值对数收益均值和协方差检验.
    """
    s0 = np.asarray(s0, dtype=float)
    mu = np.asarray(mu, dtype=float)
    cov = np.asarray(cov, dtype=float)

    if s0.ndim != 1:
        raise ValueError("s0 must be 1D")
    d = s0.size
    if mu.shape != (d,):
        raise ValueError("mu shape mismatch")
    if cov.shape != (d, d):
        raise ValueError("cov shape mismatch")
    if np.any(s0 <= 0):  # 用法: np.any(a) -> bool.
        raise ValueError("all entries of s0 must be positive")
    if n_steps <= 0 or n_paths <= 0 or horizon <= 0:
        raise ValueError("n_steps, n_paths, horizon must be positive")

    a, _, _ = covariance_factor(cov, method="cholesky_auto")  # 用法: covariance_factor(cov: np.ndarray, method: str) -> tuple[np.ndarray, str, str|None].
    dt = horizon / n_steps
    drift = (mu - 0.5 * np.diag(cov)) * dt  # 用法: np.diag(v) -> np.ndarray.

    out = np.empty((n_paths, n_steps + 1, d), dtype=float)
    out[:, 0, :] = s0
    log_s = np.log(np.broadcast_to(s0, (n_paths, d))).copy()  # 用法: np.broadcast_to(array, shape) -> np.ndarray, np.log(x) -> np.ndarray, ndarray.copy() -> np.ndarray.

    for k in range(n_steps):
        z = rng.standard_normal(size=(n_paths, d))
        noise = math.sqrt(dt) * (z @ a.T)
        log_s = log_s + drift + noise
        out[:, k + 1, :] = np.exp(log_s)
    return out
