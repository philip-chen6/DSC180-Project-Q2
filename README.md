# DSC 180A Quarter 2

This project studies how a frozen DFlash drafter's acceptance changes across
reinforcement learning checkpoints on hard math. The local RTX 5070 runs are
inference checks. The proposal plans to train the policy in BF16 on NRP.

The [preliminary report](benchmarks/q2-prelim/README.md) contains the measured
results, exact model and dataset revisions, and reproduction commands. The
benchmark commits were imported from the
[original preliminary branch](https://github.com/philip-chen6/DSC180A-Project/commit/6c06080a164a02c15a2a5623ec5f0a5bfa0c35f1).

## Local benchmark environment

Run from the repository root in WSL with Python 3.12. Create a Q2 virtual
environment if you don't already have one. The pinned installation uses
CUDA wheels in the virtual environment and the existing NVIDIA driver.

```bash
python3.12 -m venv ~/venvs/dsc180a-q2
source ~/venvs/dsc180a-q2/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

Set `Q2_VENV` when running the benchmark if the environment lives at another
path. `benchmarks/q2-prelim/local/` holds raw completions and logs used by
the audit and is ignored by Git. The committed JSON files hold the metrics and
checksums. The archived raw logs retain their original machine paths.
