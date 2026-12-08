# Electron gas

The `jaqmc electron-gas` command provides workflows for periodic electron-gas
systems. This page describes the currently supported three-dimensional
homogeneous electron gas (HEG, or jellium) in a simple-cubic cell. It uses the
finite-cell jellium Hamiltonian and Wigner-Seitz density convention of
[Li et al., Nature Communications 13, 7895 (2022)](https://doi.org/10.1038/s41467-022-35627-1).
Energies are reported in Hartree (1 Ha = 27.211 eV = 627.5 kcal/mol), and
lengths are in Bohr.

## Define the system

An HEG system is specified by the Wigner-Seitz radius `system.rs`, the total
electron count `system.nelectrons`, and the spin projection `system.s_z`. These
default to `1.0`, `2`, and `0`, respectively, giving a two-electron unpolarized
system at $r_s=1$. JaQMC derives the spin populations from

$$
n_\uparrow + n_\downarrow = N,
\qquad
n_\uparrow - n_\downarrow = 2s_z.
$$

For $N$ electrons, JaQMC constructs a simple-cubic cell whose volume and side
length are

$$
\Omega = \frac{4\pi}{3}N r_s^3,
\qquad
L = \Omega^{1/3}.
$$

The default twist is Gamma (`[0.0, 0.0, 0.0]`). Set `system.twist` to a
three-component vector in fractional reciprocal-cell coordinates (for example,
`system.twist='[0.25, 0.25, 0.25]'`) to apply
[twisted boundary conditions](#twisted-boundary-conditions). Integer shifts are
physically equivalent. For all system options and defaults, see the
[training configuration reference](#electron-gas-train-system).

## Train and evaluate

`jaqmc electron-gas train` runs two stages automatically: analytic plane-wave
pretraining followed by VMC optimization, with no external SCF calculation or
reference file required. The following command trains a 14-electron,
unpolarized HEG at $r_s=1$:

```bash
jaqmc electron-gas train \
  system.rs=1.0 \
  system.nelectrons=14 \
  system.s_z=0 \
  workflow.save_path=./runs/heg_n14_rs1
```

Once training has converged, evaluate the trained wavefunction using the same
system settings:

```bash
jaqmc electron-gas evaluate \
  system.rs=1.0 \
  system.nelectrons=14 \
  system.s_z=0 \
  workflow.source_path=./runs/heg_n14_rs1 \
  workflow.save_path=./runs/heg_n14_rs1_eval
```

The default training configuration runs 1,000 pretraining iterations and
200,000 VMC training iterations. Because the wavefunction uses complex
[Bloch phases](#bloch-phases-in-the-wavefunction), monitor and reblock
`total_energy_real` (see <project:../../guide/training-stats.md> and
<project:../../guide/analyzing-evaluations.md>).

For a short sanity-check run, see {ref}`recipe-fast-debug-run`, or inspect the
full resolved configuration with `--dry-run`. Shared checkpoint and evaluation
mechanics are covered in <project:../../guide/running-workflows.md>, and full
key defaults are listed in <project:train.md> and <project:eval.md>.

:::{admonition} Multi-GPU and mixed-precision training
:class: tip

The electron-gas wavefunction supports the `standard`, `fp16_jac`, and
`fp16_mixed` precision modes via `wf.precision`. For faster production runs,
see <project:/guide/multi-device.md> and <project:/guide/mixed-precision.md>.
:::

## How it works

In atomic units, JaQMC uses the finite-cell jellium Hamiltonian

$$
\begin{aligned}
\hat H ={}&
-\frac{1}{2}\sum_{i=1}^{N}\nabla_i^2
+\frac{1}{2}\sum_{i,j=1}^{N}\sum_{\mathbf R}^{\prime}
\frac{\operatorname{erfc}\!\left(\alpha
\lvert\mathbf r_i-\mathbf r_j+\mathbf R\rvert\right)}
{\lvert\mathbf r_i-\mathbf r_j+\mathbf R\rvert} \\
&+\frac{2\pi}{\Omega}\sum_{\mathbf G\ne 0}
\frac{e^{-G^2/(4\alpha^2)}}{G^2}
\left|\sum_{i=1}^{N}e^{i\mathbf G\cdot\mathbf r_i}\right|^2
-\frac{\alpha N}{\sqrt{\pi}}
-\frac{\pi N^2}{2\alpha^2\Omega}.
\end{aligned}
$$

Here $\mathbf R$ and $\mathbf G$ are direct- and reciprocal-lattice vectors,
respectively, and the prime omits $i=j,\mathbf R=0$. The final term is the
uniform neutralizing-background correction, and the Ewald parameter $\alpha$
cancels when the sums are converged.

The wavefunction uses JaQMC's periodic solid ansatz without envelope decay,
with full $N\times N$ electron-by-orbital determinants.

Pretraining uses analytic plane-wave orbitals rather than a self-consistent
field calculation. Within each spin channel, twist-shifted plane-wave momenta
$\mathbf{k} = (\mathbf{n} + \mathbf{t})\mathbf{B}$ (with integer
$\mathbf{n}$ and canonical fractional twist $\mathbf{t}$) are filled in
increasing $|\mathbf{k}|^2$ order. A deterministic tie-break selects one
occupation when the highest occupied shell is degenerate.

## Limitations

The current implementation supports three-dimensional simple-cubic finite
cells with two spin channels. Support for two-dimensional electron gases and
non-cubic simulation cells is planned future work. Individual twists are
supported, but twist averaging, finite-size corrections, and
thermodynamic-limit extrapolation must be performed separately.

## Further Reading

- **Configuration reference**: <project:train.md> and <project:eval.md> list
  the resolved workflow defaults and every supported key.
- **Training diagnostics**: <project:../../guide/training-stats.md> explains
  how to read `train_stats.csv` and check convergence.
- **Periodic boundary conditions**:
  <project:../../guide/periodic-boundaries.md> explains periodic distance
  features, Bloch phases, and twisted boundary conditions.
- **Estimator physics**: <project:../../guide/estimators/index.md> covers
  Ewald summation, kinetic energy, spin, and overlap estimators.
- **Running evaluations**: {ref}`recipe-resume-evaluate` and
  <project:../../guide/analyzing-evaluations.md>.

```{toctree}
:hidden:

Training <train.md>
Evaluation <eval.md>
```
