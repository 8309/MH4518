# AGENTS.md

## Project
- Course: MH4518
- Goal: Build coding practice from Lecture 1-4 slides using simulation libraries
- Deliverable shape: 8 CLI experiments (2 per lecture)

## Environment
- Use micromamba environments
- Experiment environment: `mh4518`
- PDF/tooling environment: `codex-tools`

## Run Commands
- Run one script: `micromamba run -n mh4518 python <script.py>`
- Run PDF tooling command: `micromamba run -n codex-tools python <tool.py>`

## Coding Rules
- Keep implementations modular and reusable
- Save outputs under `practice/outputs/`
- Each experiment should emit a `metrics.json`
- Prefer deterministic runs with explicit `--seed`
