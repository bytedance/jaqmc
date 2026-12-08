---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.1
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

# Training Statistics

This tutorial demonstrates how to read and visualize training statistics from JaQMC computations. You'll learn how to:

1. **Run a computation** and understand the output directory structure
2. **Read statistics from CSV** for quick analysis
3. **Read statistics from NPY** for full data access
4. **Visualize training progress** with plots

We'll use a simple hydrogen atom as our example system.

````{admonition} Extra Packages
:class: note

This tutorial uses `pandas` and `matplotlib` for data analysis and plotting.
If you're working from a JaQMC repository clone:
```bash
uv sync --group analysis
```
If you're using JaQMC in your own environment:
```bash
pip install pandas matplotlib
```
````

+++

## Setup

First, let's import the necessary modules. We'll need:
- **pandas** for reading CSV files
- **numpy** for reading `.npy` files
- **matplotlib** for visualization
- **JaQMC modules** for running computations

```{code-cell} ipython3
:tags: [remove-input]

%config InlineBackend.figure_formats = ['svg']
```

```{code-cell} ipython3
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from jaqmc.app.molecule import MoleculeTrainWorkflow
```

We'll use a temporary directory for this tutorial. Any previous runs in the
notebook's execution directory will be cleaned up automatically.

```{code-cell} ipython3
WORKING_DIR = Path("runs/jaqmc_tutorial_stats")

if WORKING_DIR.exists():
    shutil.rmtree(WORKING_DIR)
WORKING_DIR.mkdir(parents=True)
```

## 1. Running a Computation

First, let's run a short VMC training on a hydrogen atom. We'll use a small network and few iterations to keep this tutorial quick. If you prefer the CLI, the equivalent command would look like:

```bash
jaqmc molecule train --yml tutorial-train.yml
```

Here, `tutorial-train.yml` stands for a YAML config with the same settings as
the typed workflow configuration shown below. The Python API keeps this notebook
self-contained.

```{code-cell} ipython3
:tags: [remove-output]

workflow = MoleculeTrainWorkflow.from_config(
    {
        "system": {
            "atoms": [{"symbol": "H", "coords": [0.0, 0.0, 0.0]}],
            "s_z": 0.5,  # one-electron H atom
        },
        "workflow": {"batch_size": 256, "save_path": str(WORKING_DIR)},
        "wf": {"hidden_dims_single": [64, 64], "hidden_dims_double": [16, 16]},
        "pretrain": {"run": {"iterations": 100}},
        "train": {"run": {"iterations": 100}},
    }
)
workflow.initialize_runtime()
workflow()  # Run the workflow
```

## 2. Understanding the Output Directory Structure

After training, JaQMC creates a structured output directory. Let's explore it:

```{code-cell} ipython3
def show_tree(path, prefix=""):
    """Display directory tree structure."""
    path = Path(path)
    contents = sorted(path.iterdir())
    for i, item in enumerate(contents):
        is_last = i == len(contents) - 1
        connector = "└── " if is_last else "├── "
        print(f"{prefix}{connector}{item.name}")
        if item.is_dir():
            extension = "    " if is_last else "│   "
            show_tree(item, prefix + extension)

print(f"Output directory: {WORKING_DIR}\n")
show_tree(WORKING_DIR)
```

**Key outputs:**
- `train_config.yaml` - The resolved configuration used for this run
- `reference.npz` - Auto-generated orbital reference (workflows with mean-field pretraining, such as `molecule` and `solid`)
- `pretrain_ckpt_*.npz`, `pretrain_stats.npy`, `pretrain_stats.csv` - Checkpoints and statistics from pretraining (when the workflow includes a pretraining stage)
- `train_ckpt_*.npz` - Checkpoint files containing trained parameters and walker states
- `train_stats.npy` - Structured NumPy array file with training statistics (energy, variance, etc.)
- `train_stats.csv` - CSV file with the scalar training statistics for easy analysis

+++

## 3. Reading from CSV (Simple)

The CSV file is the easiest way to access training statistics. It can be loaded directly with pandas:

```{code-cell} ipython3
stats_csv = pd.read_csv(WORKING_DIR / "train_stats.csv")
print(f"Training statistics shape: {stats_csv.shape}")
print(f"Available columns: {list(stats_csv.columns)}")
stats_csv.tail()
```

Let's summarize the final training results:

```{code-cell} ipython3
print("Training summary:")
print(f"  Total iterations: {len(stats_csv)}")
print(f"  Final energy: {stats_csv['total_energy'].iloc[-1]:.6f} Ha")
print(f"  Final energy variance: {stats_csv['total_energy_var'].iloc[-1]:.6f} Ha²")
print(f"\n  (Exact H atom: -0.5 Ha)")
```

## 4. Reading from NPY (Full Data)

The `.npy` file stores a 1D structured NumPy array containing all statistics (including array-valued fields) and provides direct array access:

```{code-cell} ipython3
stats_npy = np.load(WORKING_DIR / "train_stats.npy")
print("NPY fields:")
for key in stats_npy.dtype.names:
    print(f"  {key}: shape={stats_npy[key].shape}, dtype={stats_npy[key].dtype}")

# Load specific fields into memory
loss_history = stats_npy["loss"]
total_energy_history = stats_npy["total_energy"]
```

## 5. Visualizing Training Progress

Let's create some plots to visualize the training convergence.

### Energy and Variance

The total energy should converge toward the exact value (-0.5 Ha for hydrogen). The energy variance measures wavefunction quality - lower variance indicates a better ansatz:

```{code-cell} ipython3
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

ax = axes[0]
ax.plot(stats_csv["total_energy"], label="Total Energy")
ax.axhline(y=-0.5, color="r", linestyle="--", label="Exact (-0.5 Ha)")
ax.set_xlabel("Iteration")
ax.set_ylabel("Energy (Ha)")
ax.set_title("Energy Convergence")
ax.legend()

ax = axes[1]
ax.semilogy(stats_csv["total_energy_var"], label="Energy Variance")
ax.set_xlabel("Iteration")
ax.set_ylabel("Variance (Ha²)")
ax.set_title("Energy Variance (lower = better wavefunction)")
ax.legend()

plt.tight_layout()
plt.show()
```

### Energy Components

We can also visualize the kinetic and potential energy separately. For hydrogen, the virial theorem states that $\langle T \rangle = -\langle V \rangle / 2 = 0.5$ Ha at the exact solution:

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(stats_csv["energy:kinetic"], label="Kinetic Energy", alpha=0.8)
ax.plot(stats_csv["energy:potential"], label="Potential Energy", alpha=0.8)
ax.plot(stats_csv["total_energy"], label="Total Energy", linewidth=2)
ax.axhline(y=-0.5, color="k", linestyle="--", alpha=0.5, label="Exact Total (-0.5 Ha)")

ax.set_xlabel("Iteration")
ax.set_ylabel("Energy (Ha)")
ax.set_title("Energy Components During Training")
ax.legend()

plt.tight_layout()
plt.show()
```

### MCMC Acceptance Rate

The acceptance rate (`pmove`) measures how often proposed electron moves are accepted. Values in 0.3–0.7 are acceptable, and the sampler adapts the proposal step size toward the 0.50–0.55 target range. Short runs like this 100-iteration tutorial often stay above the target range before adaptation settles, while longer production runs gradually converge into the band:

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(8, 4))

ax.plot(stats_csv["pmove"], label="Acceptance Rate")
ax.axhline(y=0.5, color="r", linestyle="--", alpha=0.5, label="Target range")
ax.axhline(y=0.55, color="r", linestyle="--", alpha=0.5)
ax.fill_between(range(len(stats_csv)), 0.5, 0.55, alpha=0.2, color="green", label="Optimal range")

ax.set_xlabel("Iteration")
ax.set_ylabel("Acceptance Rate")
ax.set_title("MCMC Acceptance Rate")
ax.set_ylim(0, 1)
ax.legend()

plt.tight_layout()
plt.show()
```

+++

## Monitoring Convergence vs. Reporting Energies

Training updates wavefunction parameters on every step, so consecutive steps
sample **different wavefunctions**. Even over the final 10–20% of training, a
windowed mean of `total_energy` includes optimization drift and sampling bias
that blocking analysis cannot remove.

- **Use training statistics for convergence diagnostics.** Check that
  `total_energy` has plateaued, `total_energy_var` has stabilized, and `pmove`
  stays near the target range. A mean over the final 10–20% of steps is useful
  only as a rough progress check.
- **Run evaluation for reportable energies.** For any reported or
  publication-quality energy and statistical uncertainty, run a separate
  evaluation stage (`jaqmc <app> evaluate`), which freezes wavefunction
  parameters and writes per-step samples to `evaluation_stats.npy` for blocking
  analysis. See <project:analyzing-evaluations.md> for the full walkthrough and
  the [reporting checklist](running-workflows.md#reporting-checklist).

## Summary

In this tutorial, we learned how to:

1. **Run a JaQMC computation** and locate the output files
2. **Read CSV files** with pandas for quick data exploration
3. **Read NPY files** for efficient access to large datasets
4. **Visualize training progress** including energy convergence, variance, and MCMC acceptance rates

For running evaluation with proper error bars, see <project:analyzing-evaluations.md>. For directly evaluating the wavefunction on custom configurations, see <project:analyzing-wavefunctions.md>.
