# Reproducibility Guide

This repository contains the current QAP-V6S implementation and audited experiment data for reproducing the reported simulation study.

## Scope

The study uses synthetic five-candidate parity-sensing tasks. It is a simulator-based study and does not require access to a quantum computer. The repository contains the QAP-V6S code, frozen circuit parameters, audited CSV summaries, independent CPU replication data, theory notes, and publication figures.

The Q2 price is an abstract query-resource unit. It does not represent end-to-end hardware time, energy, state preparation, routing, or readout latency.

## Environment

The formal GPU run was produced on Windows 10 with Python 3.12.6, PyTorch 2.4.1+cu121, CUDA 12.1, and an NVIDIA RTX 3080. The code also runs on CPU. Use the existing project virtual environment when reproducing the Windows run.

## Windows commands

```powershell
Set-Location C:\Users\Administrator\qactive_3080
\.venv\Scripts\python.exe -m pip install -r .\QAP-V6S\requirements.txt
\.venv\Scripts\python.exe .\QAP-V6S\tests.py
\.venv\Scripts\python.exe .\QAP-V6S\run.py --preset smoke --device cuda --resume
\.venv\Scripts\python.exe .\QAP-V6S\run.py --preset paper --device cuda --resume
```

The formal run uses 30 paired run IDs, 4096 episodes per run, and 32 rounds per episode. The output archive is generated at:

```text
QAP-V6S\results\v6s_paper_analysis.zip
```

## CPU reproduction

Use `--device cpu` when CUDA is unavailable. The CPU replication archive is included as `QAP-V6S_CPU_replica_analysis.zip`. The audited tables in `QAP-V6S_review/` can be checked without retraining.

## Main files

- `QAP-V6S/run.py` runs the simulator and produces the experiment archive.
- `QAP-V6S/tests.py` runs deterministic regression tests.
- `QAP-V6S/probe.py` implements the density-matrix circuit simulator.
- `QAP-V6S/planning.py` implements finite-horizon classical and hybrid planning.
- `QAP-V6S/rollout.py` evaluates the causal policies with shared exogenous streams.
- `QAP-V6S_review/README.md` documents the audited results and their interpretation.
- `QAP-V6S_review/primary.csv` contains the primary paired comparisons.
- `QAP-V6S_review/evidence.pdf` contains the publication-ready summary figure.

## Reproducibility notes

All reported comparisons use paired runs with shared exogenous streams. The independent CPU replication uses a separate run-ID range. The archived source hashes, environment information, and statistical summaries are retained in the analysis package. The results are limited to the stated synthetic task and resource model.
