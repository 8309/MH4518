from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_DIR = ROOT / "practice" / "experiments"
OUTPUT_BASE = ROOT / "practice" / "outputs" / "check_runs"

EXPERIMENT_SCRIPTS = [
    "l1_e1_mc_lln_clt.py",
    "l1_e2_scenario_payoff.py",
    "l2_e1_inverse_transform.py",
    "l2_e2_rejection_normals_mvn.py",
    "l3_e1_binomial_moments.py",
    "l3_e2_blur_additive_multiplicative_walk.py",
    "l4_e1_ito_euler.py",
    "l4_e2_gbm_exact_multid.py",
]


def run_one(script: str) -> dict:
    cmd = [
        sys.executable,
        str(EXPERIMENTS_DIR / script),
        "--seed",
        "4518",
        "--n-paths",
        "2500",
        "--n-steps",
        "128",
        "--horizon",
        "1.0",
        "--out-dir",
        str(OUTPUT_BASE),
        "--no-plot",
    ]

    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        text=True,
        capture_output=True,
        check=False,
    )

    result = {
        "script": script,
        "exit_code": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
        "overall_pass": False,
        "experiment_id": None,
        "metrics_path": None,
    }

    if proc.returncode != 0:
        return result

    exp_id = script.replace(".py", "")
    metrics_path = OUTPUT_BASE / exp_id / "metrics.json"
    if not metrics_path.exists():
        return result

    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except Exception:
        return result

    result["experiment_id"] = payload.get("experiment_id")
    result["overall_pass"] = bool(payload.get("overall_pass", False))
    result["metrics_path"] = str(metrics_path)
    return result


def main() -> None:
    OUTPUT_BASE.mkdir(parents=True, exist_ok=True)

    all_results = [run_one(s) for s in EXPERIMENT_SCRIPTS]
    n_pass = sum(1 for r in all_results if r.get("overall_pass"))

    print("Run Summary")
    print("-----------")
    for r in all_results:
        status = "PASS" if r.get("overall_pass") else "FAIL"
        print(f"{status:4} | {r['script']} | exit={r['exit_code']}")
        if r.get("exit_code") != 0 and r.get("stderr"):
            print(f"  stderr: {r['stderr']}")

    summary = {
        "total": len(all_results),
        "passed": n_pass,
        "failed": len(all_results) - n_pass,
        "all_pass": n_pass == len(all_results),
        "results": all_results,
    }
    summary_path = OUTPUT_BASE / "check_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("-----------")
    print(f"passed {n_pass}/{len(all_results)}")
    print(f"summary file: {summary_path}")

    if n_pass != len(all_results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
