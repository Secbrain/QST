# QST-Net

Benchmarking code for **adaptive quantum state tomography (QST) in quantum networks**.

This repository implements:
- Batch-wise adaptive measurement allocation (Uniform / Random / Variance / Information-Gain / Two-Stage / Bayesian posterior-variance)
- Complete Pauli tomography with **identity aggregation** + PSD projection (linear inversion)
- Optional **RρR** maximum-likelihood reconstruction
- Reference-state benchmarking (high-shot uniform run) and evaluation metrics (target fidelity, gap-to-theoretical-limit, reference fidelity)

The codebase is organized so that the **tomography logic is backend-agnostic**:
- A default **density-matrix backend** (pure NumPy/SciPy) that runs out of the box
- An **NetSquid backend** adapter for users who have NetSquid installed

## Quickstart (density-matrix backend)

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python scripts/run_grid.py --out results --backend dm --budgets 100 200 400 800 --repeats 20
python scripts/postprocess_qst.py --in results --out analysis_out --deltas 0.02 0.01 --success 0.95
```

## NetSquid backend

If you have a licensed NetSquid installation, you can run:

```bash
python scripts/run_grid.py --out results --backend netsquid --budgets 100 200 400 800 --repeats 20
```

## Output format

`scripts/run_grid.py` writes three CSV files under `results/`:
- `runs.csv`: one row per (scenario, strategy, budget, repeat)
- `history.csv`: per-batch trace (shots vs. metrics)
- `alloc.csv`: measurement allocation counts per setting

These are intentionally compatible with the included post-processing scripts under `scripts/`.

## Repository layout

- `src/qstnet/`: core framework (policies, reconstruction, metrics, scenarios)
- `src/qstnet/backends/`: backends (density-matrix default; NetSquid)
- `scripts/`: experiment runners and analysis/post-processing scripts
- `tests/`: lightweight unit tests for core math utilities

