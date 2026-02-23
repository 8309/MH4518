from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Iterable

import numpy as np

DEFAULT_SEED = 4518
DEFAULT_N_PATHS = 10_000
DEFAULT_N_STEPS = 252
DEFAULT_HORIZON = 1.0


def make_rng(seed: int) -> np.random.Generator:
    """用途: 使用固定 seed 构建可复现实验的随机数生成器(random number generator).
    参数来源(Parameter source):
    - seed: 在各实验 `main()` 中由 `args.seed` 传入, `args` 来自 `parse_args()` 返回值.
    返回流向(Return flow):
    - 返回 `np.random.Generator`: 在各实验 `main()` 中赋值给变量 `rng`, 再传入各模拟函数.
    """
    return np.random.default_rng(seed)  # 用法: np.random.default_rng(seed=None) -> np.random.Generator. 返回生成器对象.


def ci_mean(x: np.ndarray, alpha: float = 0.05) -> tuple[float, float, float]:
    """用途: 计算样本均值及其正态近似置信区间(confidence interval).
    参数来源(Parameter source):
    - x: 在 `practice/experiments/l1_e1_mc_lln_clt.py` 的 `main()` 中由变量 `f` 传入.
    - alpha: 在 `l1_e1` 的 `main()` 中显式传入 `0.05`.
    返回流向(Return flow):
    - 返回 `(mean, low, high)` 元组: 在 `l1_e1` 的 `main()` 中解包为 `m, low, high`, 用于 CLT 覆盖率统计.
    """
    arr = np.asarray(x, dtype=float)  # 用法: np.asarray(a, dtype=...) -> np.ndarray. 返回数组视图或拷贝.
    n = arr.size
    if n == 0:
        return float("nan"), float("nan"), float("nan")  # 用法: float("nan") -> float. 返回 NaN 浮点值.

    m = float(arr.mean())  # 用法: ndarray.mean() -> scalar, float(x) -> float. 返回样本均值.
    if n < 2:
        return m, m, m

    s = float(arr.std(ddof=1))  # 用法: ndarray.std(ddof=...) -> scalar, float(x) -> float. 返回样本标准差.
    if alpha == 0.05:
        z = 1.959963984540054
    else:
        from statistics import NormalDist

        z = NormalDist().inv_cdf(1.0 - alpha / 2.0)  # 用法: NormalDist().inv_cdf(p: float) -> float. 返回分位点.

    half = z * s / np.sqrt(n)  # 用法: np.sqrt(x) -> scalar|ndarray. 返回平方根.
    return m, m - half, m + half


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """用途: 给 CLI 解析器添加统一公共参数(common arguments).
    参数来源(Parameter source):
    - parser: 由 `build_parser()` 内创建的 `argparse.ArgumentParser` 传入.
    返回流向(Return flow):
    - 返回 `ArgumentParser`: 回传给 `build_parser()`, 再被各实验 `parse_args()` 接收并继续添加实验专属参数.
    """
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)  # 用法: ArgumentParser.add_argument(...) -> argparse.Action.
    parser.add_argument("--n-paths", type=int, default=DEFAULT_N_PATHS)
    parser.add_argument("--n-steps", type=int, default=DEFAULT_N_STEPS)
    parser.add_argument("--horizon", type=float, default=DEFAULT_HORIZON)
    parser.add_argument("--out-dir", type=str, default="practice/outputs")
    parser.add_argument("--no-plot", action="store_true")
    return parser


def build_parser(description: str) -> argparse.ArgumentParser:
    """用途: 创建标准参数解析器(parser), 并附加公共参数.
    参数来源(Parameter source):
    - description: 在各实验 `parse_args()` 中传入的实验标题字符串.
    返回流向(Return flow):
    - 返回 `ArgumentParser`: 在各实验 `parse_args()` 中赋值给变量 `parser`, 再调用 `parser.parse_args()`.
    """
    parser = argparse.ArgumentParser(description=description)  # 用法: argparse.ArgumentParser(...) -> ArgumentParser. 返回解析器对象.
    return add_common_args(parser)  # 用法: add_common_args(parser: ArgumentParser) -> ArgumentParser. 返回已扩展解析器.


def get_output_dir(base_dir: str | Path, experiment_id: str) -> Path:
    """用途: 创建并返回实验输出目录(output directory).
    参数来源(Parameter source):
    - base_dir: 在 `_common.finalize_experiment()` 中由 `args.out_dir` 传入.
    - experiment_id: 在各实验 `main()` 中由常量 `EXPERIMENT_ID` 传给 `finalize_experiment()`, 再转传到此处.
    返回流向(Return flow):
    - 返回 `Path`: 在 `_common.finalize_experiment()` 中赋值给 `output_dir`, 并继续返回给各实验 `main()`.
    """
    out = Path(base_dir) / experiment_id  # 用法: Path(pathlike) -> Path, Path / str -> Path.
    out.mkdir(parents=True, exist_ok=True)  # 用法: Path.mkdir(parents=True, exist_ok=True) -> None. 创建目录.
    return out


def save_metrics(path: str | Path, payload: dict) -> None:
    """用途: 将指标字典写入 JSON 文件.
    参数来源(Parameter source):
    - path: 在 `_common.finalize_experiment()` 中由 `output_dir / "metrics.json"` 传入.
    - payload: 在 `_common.finalize_experiment()` 中由局部变量 `payload` 传入.
    返回流向(Return flow):
    - 返回 `None`: 结果通过文件副作用落地到 `metrics.json`, 后续由检查脚本读取.
    """
    p = Path(path)  # 用法: Path(pathlike) -> Path.
    p.parent.mkdir(parents=True, exist_ok=True)  # 用法: Path.parent -> Path, Path.mkdir(...) -> None.
    with p.open("w", encoding="utf-8") as f:  # 用法: Path.open(mode, encoding=...) -> TextIO.
        json.dump(payload, f, ensure_ascii=False, indent=2)  # 用法: json.dump(obj, fp, ...) -> None. 写入 JSON.


def save_summary_csv(path: str | Path, rows: Iterable[dict]) -> None:
    """用途: 将行数据写入 CSV 摘要文件.
    参数来源(Parameter source):
    - path: 在 `_common.finalize_experiment()` 中由 `output_dir / "summary.csv"` 传入.
    - rows: 在 `_common.finalize_experiment()` 中由参数 `summary_rows` 转传.
    返回流向(Return flow):
    - 返回 `None`: 结果通过文件副作用落地到 `summary.csv`, 用于实验摘要对比.
    """
    rows = list(rows)  # 用法: list(iterable) -> list. 强制物化迭代器.
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with p.open("w", encoding="utf-8", newline="") as f:
            f.write("")  # 用法: TextIO.write(str) -> int. 返回写入字符数.
        return

    keys = sorted({k for row in rows for k in row.keys()})  # 用法: dict.keys() -> dict_keys, sorted(iterable) -> list.
    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)  # 用法: csv.DictWriter(f, fieldnames=...) -> DictWriter. 返回 CSV 写入器.
        writer.writeheader()  # 用法: DictWriter.writeheader() -> int. 返回写入字符数.
        writer.writerows(rows)  # 用法: DictWriter.writerows(rows) -> None. 批量写入多行.


def record_check(
    name: str,
    passed: bool,
    detail: str,
    value: float | None = None,
    threshold: str | None = None,
) -> dict:
    """用途: 规范化生成单条检查项(check item)字典.
    参数来源(Parameter source):
    - name/passed/detail/value/threshold: 在各实验 `main()` 里构造 `checks` 列表时传入.
    返回流向(Return flow):
    - 返回 `dict`: 被追加到各实验的 `checks` 列表, 再经 `finalize_experiment()` 写入 `metrics.json`.
    """
    return {
        "name": name,
        "passed": bool(passed),  # 用法: bool(x) -> bool. 返回布尔值.
        "detail": detail,
        "value": value,
        "threshold": threshold,
    }


def overall_pass(checks: list[dict]) -> bool:
    """用途: 判断所有检查项是否全部通过.
    参数来源(Parameter source):
    - checks: 在 `_common.finalize_experiment()` 中由参数 `concept_checks` 传入.
    返回流向(Return flow):
    - 返回 `bool`: 在 `_common.finalize_experiment()` 中写入 `payload["overall_pass"]`.
    """
    return bool(checks) and all(bool(c.get("passed", False)) for c in checks)  # 用法: all(iterable) -> bool, dict.get(key, default) -> Any.


def begin_timer() -> float:
    """用途: 返回高精度计时起点(perf counter).
    参数来源(Parameter source):
    - 无参数.
    返回流向(Return flow):
    - 返回 `float`: 在各实验 `main()` 中赋值给 `t0`, 再通过 `finalize_experiment(start_time=t0)` 传递.
    """
    return time.perf_counter()  # 用法: time.perf_counter() -> float. 返回高精度时钟秒值.


def elapsed_sec(t0: float) -> float:
    """用途: 计算从起点 t0 到当前时刻的耗时(秒).
    参数来源(Parameter source):
    - t0: 在 `_common.finalize_experiment()` 中由参数 `start_time` 传入, 原始值来自 `begin_timer()`.
    返回流向(Return flow):
    - 返回 `float`: 在 `_common.finalize_experiment()` 中写入 `payload["runtime_sec"]`.
    """
    return float(time.perf_counter() - t0)  # 用法: time.perf_counter() -> float, float(x) -> float.
