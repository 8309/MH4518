from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]  # 用法: Path(...).resolve() -> Path, Path.parents[idx] -> Path. 返回仓库根目录路径.
SRC = ROOT / "practice" / "src"  # 用法: Path / str -> Path. 返回源码目录路径.
if str(SRC) not in sys.path:  # 用法: str(obj) -> str. 返回字符串路径.
    sys.path.insert(0, str(SRC))  # 用法: list.insert(index, obj) -> None. 将源码路径插入导入搜索路径.

from mh4518_sim.core import (  # noqa: E402
    elapsed_sec,
    get_output_dir,
    overall_pass,
    save_metrics,
    save_summary_csv,
)


def finalize_experiment(
    args,
    experiment_id: str,
    start_time: float,
    config: dict,
    summary_stats: dict,
    concept_checks: list[dict],
    summary_rows: Iterable[dict],
) -> Path:
    """用途: 统一收口实验结果, 写入 metrics.json 与 summary.csv, 并返回输出目录."""
    output_dir = get_output_dir(args.out_dir, experiment_id)  # 用法: get_output_dir(base_dir: str|Path, experiment_id: str) -> Path. 返回实验输出目录.

    payload = {
        "experiment_id": experiment_id,
        "config": config,
        "runtime_sec": elapsed_sec(start_time),  # 用法: elapsed_sec(t0: float) -> float. 返回耗时秒数.
        "summary_stats": summary_stats,
        "concept_checks": concept_checks,
        "overall_pass": overall_pass(concept_checks),  # 用法: overall_pass(checks: list[dict]) -> bool. 返回是否全部通过.
    }
    save_metrics(output_dir / "metrics.json", payload)  # 用法: save_metrics(path: str|Path, payload: dict) -> None. 写入 JSON 指标文件.
    save_summary_csv(output_dir / "summary.csv", summary_rows)  # 用法: save_summary_csv(path: str|Path, rows: Iterable[dict]) -> None. 写入摘要 CSV.
    return output_dir


def save_plot(path: Path, no_plot: bool) -> None:
    """用途: 统一处理图像保存逻辑, 支持 no_plot 模式."""
    if no_plot:
        plt.close()  # 用法: plt.close(fig=None) -> None. 关闭当前图像释放资源.
        return
    path.parent.mkdir(parents=True, exist_ok=True)  # 用法: Path.mkdir(parents=True, exist_ok=True) -> None. 递归创建目录.
    plt.tight_layout()  # 用法: plt.tight_layout() -> None. 自动调整子图布局.
    plt.savefig(path, dpi=140)  # 用法: plt.savefig(fname, dpi=...) -> None. 保存图像到文件.
    plt.close()  # 用法: plt.close(fig=None) -> None. 关闭当前图像.


def print_brief(output_dir: Path, overall: bool) -> None:
    """用途: 在标准输出打印实验简报, 便于脚本聚合读取."""
    status = "PASS" if overall else "FAIL"
    print(json.dumps({"status": status, "output_dir": str(output_dir)}, ensure_ascii=False))  # 用法: json.dumps(obj, ensure_ascii=...) -> str, print(*args) -> None. 输出 JSON 字符串简报.
