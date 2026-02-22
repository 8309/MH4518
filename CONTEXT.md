# CONTEXT.md

## Current Decisions
- 2026-02-22: Use two-environment setup (`mh4518` + `codex-tools`)
- 2026-02-22: Practice format is 8 layered CLI experiments (2 per lecture, Lecture 1-4)
- 2026-02-22: Prefer reproducible simulation runs with fixed random seeds

## Environment Snapshot
- `codex-tools`: python=3.11, pypdf, pdfplumber
- `mh4518`: python=3.11, numpy, scipy, pandas, matplotlib, statsmodels

## Next Tasks
- Create `practice/src`, `practice/experiments`, and `practice/outputs`
- Implement Lecture 1 experiments first (MC convergence and payoff/scenario simulation)
- Add a unified check script for experiment outputs and basic statistical validation
