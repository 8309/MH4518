# MH4518 Practice (CLI + Notebook)

## 1) Environment

- Main runtime: `mh4518`
- PDF tools: `codex-tools`

Quick check:

```bash
micromamba run -n mh4518 python -V
micromamba run -n mh4518 jupyter --version
```

## 2) Folder Layout

- `src/mh4518_sim/`: reusable simulation modules
- `experiments/`: 8 CLI experiments
- `notebooks/`: 4 teaching notebooks (one per lecture)
- `checks/run_all_checks.py`: aggregate checker
- `outputs/`: experiment outputs (`metrics.json`, `summary.csv`, plots)

## 3) Run One Experiment

```bash
micromamba run -n mh4518 python practice/experiments/l1_e1_mc_lln_clt.py \
  --seed 4518 --n-paths 10000 --n-steps 252 --horizon 1.0
```

All scripts share the same core args:

- `--seed`
- `--n-paths`
- `--n-steps`
- `--horizon`
- `--out-dir`
- `--no-plot`

## 4) Run All Checks

```bash
micromamba run -n mh4518 python practice/checks/run_all_checks.py
```

Summary file:

- `practice/outputs/check_runs/check_summary.json`

## 5) Open Notebooks

```bash
micromamba run -n mh4518 jupyter lab
```

Then open:

- `practice/notebooks/L1_concepts_and_mc.ipynb`
- `practice/notebooks/L2_generating_randomness.ipynb`
- `practice/notebooks/L3_discrete_dynamics.ipynb`
- `practice/notebooks/L4_ito_and_gbm_focus.ipynb`

## 6) Lecture-to-Experiment Map

- L1: `l1_e1_mc_lln_clt.py`, `l1_e2_scenario_payoff.py`
- L2: `l2_e1_inverse_transform.py`, `l2_e2_rejection_normals_mvn.py`
- L3: `l3_e1_binomial_moments.py`, `l3_e2_blur_additive_multiplicative_walk.py`
- L4: `l4_e1_ito_euler.py`, `l4_e2_gbm_exact_multid.py`

## 7) Reproducibility

- Default seed is `4518`
- Each experiment writes standardized `metrics.json` for machine-checkable results
