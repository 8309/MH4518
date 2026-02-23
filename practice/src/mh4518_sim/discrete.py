from __future__ import annotations

import math

import numpy as np


def calibrate_binomial_moments(
    mu: float,
    sigma: float,
    dt: float,
    reciprocal_ud: bool = True,
) -> tuple[float, float, float]:
    """用途: 用 method of moments 将连续漂移/波动参数映射到 binomial 参数(u,d,p).
    参数来源(Parameter source):
    - mu/sigma: 在 `practice/experiments/l3_e1_binomial_moments.py` 的 `main()` 中由 `args.mu/args.sigma` 传入.
    - dt: 在 `l3_e1` 的 `main()` 中由 `dt = args.horizon / n_steps` 传入.
    - reciprocal_ud: 在 `l3_e1` 的 `main()` 中由 `not args.no_reciprocal` 传入.
    返回流向(Return flow):
    - 返回 `(u, d, p)`: 在 `l3_e1` 的 `main()` 中解包为 `u, d, p`, 并传入 `simulate_binomial_paths()`.
    """
    if dt <= 0:
        raise ValueError("dt must be positive")
    if sigma < 0:
        raise ValueError("sigma must be nonnegative")

    if reciprocal_ud:
        u = math.exp(sigma * math.sqrt(dt))  # 用法: math.sqrt(x: float) -> float, math.exp(x: float) -> float.
        d = 1.0 / u
        numer = math.exp(mu * dt) - d
        denom = u - d
        if denom == 0.0:
            raise ValueError("invalid u and d; denominator is zero")
        p = numer / denom
    else:
        m = mu * dt
        s = sigma * math.sqrt(dt)
        u = 1.0 + m + s
        d = 1.0 + m - s
        p = 0.5

    if not (u > d > 0.0):
        raise ValueError("invalid lattice factors: require u > d > 0")
    if not (0.0 < p < 1.0):
        raise ValueError("invalid probability p, must be in (0,1)")

    return u, d, p


def simulate_binomial_paths(
    s0: float,
    u: float,
    d: float,
    p: float,
    n_steps: int,
    n_paths: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """用途: 在 binomial lattice 下模拟价格路径(price paths).
    参数来源(Parameter source):
    - s0/u/d/p/n_steps/n_paths/rng: 在 `l3_e1` 的 `main()` 中由 `args`、校准结果 `u,d,p` 和变量 `rng` 传入.
    返回流向(Return flow):
    - 返回 `np.ndarray`: 在 `l3_e1` 的 `main()` 中赋值给 `paths`, 用于一步收益矩匹配验证和作图.
    """
    if s0 <= 0:
        raise ValueError("s0 must be positive")
    if n_steps <= 0 or n_paths <= 0:
        raise ValueError("n_steps and n_paths must be positive")
    if not (u > d > 0):
        raise ValueError("require u > d > 0")
    if not (0.0 < p < 1.0):
        raise ValueError("p must be in (0,1)")

    paths = np.empty((n_paths, n_steps + 1), dtype=float)  # 用法: np.empty(shape, dtype=...) -> np.ndarray.
    paths[:, 0] = s0
    up = rng.uniform(size=(n_paths, n_steps)) < p  # 用法: Generator.uniform(size=...) -> np.ndarray.
    multipliers = np.where(up, u, d)  # 用法: np.where(condition, x, y) -> np.ndarray.
    paths[:, 1:] = s0 * np.cumprod(multipliers, axis=1)  # 用法: np.cumprod(a, axis=...) -> np.ndarray.
    return paths


def simulate_discrete_wiener(
    n_steps: int,
    horizon: float,
    n_paths: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """用途: 在离散时间网格上模拟 Wiener process 路径.
    参数来源(Parameter source):
    - n_steps/horizon/n_paths/rng: 在 `practice/experiments/l3_e2_blur_additive_multiplicative_walk.py` 的 `main()` 中由对应变量传入.
    返回流向(Return flow):
    - 返回 `np.ndarray`: 在 `l3_e2` 的 `main()` 中赋值给 `w`, 再用于增量统计 `dw` 和路径可视化.
    """
    if n_steps <= 0 or n_paths <= 0:
        raise ValueError("n_steps and n_paths must be positive")
    if horizon <= 0:
        raise ValueError("horizon must be positive")

    dt = horizon / n_steps
    dW = np.sqrt(dt) * rng.standard_normal(size=(n_paths, n_steps))  # 用法: np.sqrt(x) -> scalar|ndarray, Generator.standard_normal(size=...) -> np.ndarray.
    W = np.empty((n_paths, n_steps + 1), dtype=float)
    W[:, 0] = 0.0
    W[:, 1:] = np.cumsum(dW, axis=1)  # 用法: np.cumsum(a, axis=...) -> np.ndarray.
    return W


def simulate_additive_model(
    s0: float,
    mu: float,
    sigma: float,
    n_steps: int,
    horizon: float,
    n_paths: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """用途: 模拟 additive model, 即 S_{k+1}=S_k+mu*dt+sigma*sqrt(dt)Z.
    参数来源(Parameter source):
    - s0/mu/sigma/n_steps/horizon/n_paths/rng: 在 `l3_e2` 的 `main()` 中由常量或 `args` 变量传入.
    返回流向(Return flow):
    - 返回 `np.ndarray`: 在 `l3_e2` 的 `main()` 中赋值给 `add_paths`, 再提取 `add_terminal` 比较负价格概率.
    """
    dt = horizon / n_steps
    shocks = mu * dt + sigma * math.sqrt(dt) * rng.standard_normal(size=(n_paths, n_steps))
    paths = np.empty((n_paths, n_steps + 1), dtype=float)
    paths[:, 0] = s0
    paths[:, 1:] = s0 + np.cumsum(shocks, axis=1)
    return paths


def simulate_multiplicative_model(
    s0: float,
    mu: float,
    sigma: float,
    n_steps: int,
    horizon: float,
    n_paths: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """用途: 模拟 multiplicative model, 即 lognormal 增长模型.
    参数来源(Parameter source):
    - s0/mu/sigma/n_steps/horizon/n_paths/rng: 在 `l3_e2` 的 `main()` 中由常量或 `args` 变量传入.
    返回流向(Return flow):
    - 返回 `np.ndarray`: 在 `l3_e2` 的 `main()` 中赋值给 `mul_paths`, 再提取 `mul_terminal` 与加性模型对比.
    """
    dt = horizon / n_steps
    growth = np.exp(  # 用法: np.exp(x) -> np.ndarray.
        (mu - 0.5 * sigma * sigma) * dt
        + sigma * math.sqrt(dt) * rng.standard_normal(size=(n_paths, n_steps))
    )
    paths = np.empty((n_paths, n_steps + 1), dtype=float)
    paths[:, 0] = s0
    paths[:, 1:] = s0 * np.cumprod(growth, axis=1)
    return paths
