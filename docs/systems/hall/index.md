# Quantum Hall

## Background

In the fractional quantum Hall effect (FQHE), electrons confined to two dimensions under a strong magnetic field form strongly correlated states at fractional Landau level fillings (e.g., $\nu = 1/3$). Traditional numerical methods typically restrict electrons to the lowest Landau level (LLL), but in real systems the Coulomb interaction mixes higher Landau levels — an effect called **Landau level mixing** (LLM). Neural network wavefunctions in real space can naturally capture contributions from all Landau levels, overcoming this limitation.

The **Haldane sphere** is a compact geometry that places electrons on the surface of a sphere with a magnetic monopole at its center, producing a uniform radial field. The total magnetic flux through the sphere is $2Q\phi_0$ (where $2Q$ is an integer). This geometry has no edges and gives a well-defined filling factor $\nu$ via the relation $2Q = N/\nu - \mathcal{S}$, where $N$ is the electron count and $\mathcal{S}$ is a topological shift characteristic of each FQH state.

For the underlying physics, method details, and benchmarks, see [Qian et al., "Describing Landau Level Mixing in Fractional Quantum Hall States with Deep Learning," Phys. Rev. Lett. 134, 176503 (2025)](https://doi.org/10.1103/PhysRevLett.134.176503). For a comprehensive introduction to the FQHE and composite fermions, see [Jain, *Composite Fermions*, Cambridge University Press, 2007](https://doi.org/10.1017/CBO9780511607561).

## Basic Usage

The `jaqmc hall train` command runs VMC simulations on the Haldane sphere. The system is defined by the number of electrons and the magnetic flux:

```bash
# 3 spin-up electrons at flux 2Q = 6 (Laughlin 1/3 state)
jaqmc hall train system.nspins='[3,0]' system.flux=6

# Custom iteration count (default is 200,000)
jaqmc hall train ... train.run.iterations=10000
```

The default training configuration is production-oriented. For a short
sanity-check run, see {ref}`recipe-fast-debug-run`.

The sphere radius defaults to `sqrt(Q)` (where `Q = flux / 2`), setting the
magnetic length $\ell = 1$ and cyclotron energy $\hbar\omega_c = 1$ so
`system.interaction_strength` (default `1.0`) directly sets the Landau level
mixing parameter $\kappa$. For all system defaults, see the
[training configuration reference](#hall-train-system).

## How It Works

Each electron is sampled on the sphere as `(theta, phi)`. The default
trainable ansatz is **MHPO**: a Psiformer backbone on the unit-sphere
Cartesian point, monopole-harmonic orbitals from the spinor `(u, v)`,
and a spherical Jastrow. Parameter-free `laughlin` and `free` benchmarks
share that spinor interface; see [Evaluation](#evaluation).

Energy estimators include spherical kinetic energy and Coulomb potential
energy (chord distance between electrons). Training reports `Lz` and
`L_square` on the console and enables `estimators.det_balance`
({class}`~jaqmc.estimator.det_balance.DeterminantBalance`, see
<project:../../guide/estimators/det-balance.md>) by default for
multi-determinant runs (`wf.ndets > 1`, where setting `wf.det_init_spread=1e-3`
keeps initial determinants balanced without pretraining). For the kinetic formulation, see
[Kinetic energy](../../guide/estimators/kinetic.md#spherical-kinetic-energy);
for angular momentum, see
[Angular momentum](../../guide/estimators/angular-momentum.md);
for the full estimator guide, see
<project:../../guide/estimators/index.md>.

## Interpreting Energy Output

The reported `total_energy` is complex-valued, with its real part giving the
electronic variational energy $E_v$ (printed on the training console as
`energy` from `total_energy_real`). Comparing $E_v$ with literature values
requires post-processing corrections for background charge and finite-size
effects. See <project:energy-corrections.md> for the formulas.

## Composite Fermions and Dressing

The MHPO wavefunction supports composite-fermion flux attachment and learnable
pair-factor dressings. By default `wf.dressing.degree` is `0` (bare MHPO
orbitals) and `wf.dressing.type` is `full` (learnable). Raising the degree
attaches that many flux quanta per electron and reduces the effective monopole
strength for the orbitals:

```bash
# Composite fermion with 2 flux quanta per electron
jaqmc hall train system.flux=10 system.nspins='[4,0]' wf.dressing.degree=2
```

With the default learnable dressing (`wf.dressing.type=full`),
`wf.dressing.degree` must be an even nonnegative integer (such as `0`, `2`, or
`4`) so that the attached pair factors preserve fermionic antisymmetry. See
[wf.*](#hall-train-wf) in the training reference for `wf.dressing.type` and
conditioning options.

## Angular Momentum Penalties

Angular-momentum penalties add weighted terms for $L_z$, $L_z^2$, and $L^2$ to the VMC objective so the optimizer minimizes

$$
E + \lambda_{L_z} L_z + \lambda_{L_z^2} L_z^2 + \lambda_{L^2} L^2
$$

instead of the bare total energy. By choosing $\lambda_{L_z}$ and $\lambda_{L_z^2}$ (for example, $\lambda_{L_z} = -2\lambda L_{z,0}$ and $\lambda_{L_z^2} = \lambda$), the penalty targets any desired $L_z = L_{z,0}$ sector while $\lambda_{L^2}$ drives $L^2$ toward its target sector. The weights are configured under `estimators.angular_momentum.loss_weight.lz`, `estimators.angular_momentum.loss_weight.lz_square`, and `estimators.angular_momentum.loss_weight.l_square`. Typical penalty strengths, matching the [paper](https://doi.org/10.1103/PhysRevLett.134.176503), are $0.01$–$0.02$:

```bash
# Drive L_z^2 toward 0
jaqmc hall train estimators.angular_momentum.loss_weight.lz_square=0.02

# Drive both L_z^2 and L^2 toward 0
jaqmc hall train estimators.angular_momentum.loss_weight.lz_square=0.02 estimators.angular_momentum.loss_weight.l_square=0.02
```

Watch `Lz` (`angular_momentum_z`) and `L_square` (`angular_momentum_square`) during training. The console `energy` column is the unpenalized variational energy (`total_energy_real`); the optimizer minimizes `loss`. See [Angular momentum](../../guide/estimators/angular-momentum.md).

```{tip}
Converge first **without** penalties, then resume with penalties on to
select a sector. That two-stage run is more stable than training with
penalties from the start. See {ref}`recipe-resume-evaluate`.
```

## Recommended Hyperparameters

The default training configuration uses 200,000 iterations and MHPO
`wf.num_layers=2`. For walkers, {cfgkey}`workflow.batch_size <systems-hall-train-cfg-workflow-batch-size>` controls the
variance of each VMC step. The default of 4,096 is usually a good production starting
point; increase it only if the step-to-step statistics are too noisy, and lower it for
quick tests. See <project:../../guide/sampling.md> for walker count, mixing, and burn-in
behavior.

The sampler defaults are usually reasonable. Reach for
{cfgkey}`sampler.steps <systems-hall-train-cfg-sampler-steps>` or
{cfgkey}`train.run.burn_in <systems-hall-train-cfg-train-run-burn-in>` only when the walkers are not
mixing well or `pmove` looks unhealthy. For optimizer choice, the production default is
`kfac` (configured under [train.optim.*](#hall-train-optim)). See
<project:../../guide/optimizers/index.md> to compare it with SR or Adam.
For Hall-specific wavefunction settings under [wf.*](#hall-train-wf),
including MHPO, use the training configuration reference. For the
analytic `laughlin` and `free` benchmarks, use the
[evaluation](eval.md) reference.

For publication-grade runs matching our
[paper](https://doi.org/10.1103/PhysRevLett.134.176503), we recommend a deeper 4-layer MHPO
network:

| Parameter | Value |
|-----------|-------|
| Determinants (`wf.ndets`) | 1 |
| Network layers (`wf.num_layers`) | 4 |
| Attention heads (`wf.num_heads`) | 4 |
| Attention dimension (`wf.heads_dim`) | 64 |
| Training iterations | 30,000–100,000 |

For quasiparticle/quasihole studies with [Angular Momentum Penalties](#angular-momentum-penalties), we used an additional 20,000–40,000 iterations after converging the unpenalized state.

:::{admonition} Multi-GPU and mixed-precision training
:class: tip

MHPO supports the `standard`, `fp16_jac`, and `fp16_mixed` wavefunction precision modes. For faster production runs, see <project:/guide/multi-device.md> and <project:/guide/mixed-precision.md>.
:::

For authoritative key definitions and effective defaults, see the [training configuration
reference](train.md) and use `--dry-run` to inspect
the fully resolved config for your run. For checkpointing and resuming longer
jobs, see <project:../../guide/running-workflows.md>.

## Evaluation

After training, run evaluation to compute observables without parameter updates.
Pass the same `system.*` and `wf.*` settings used during training so the
restored checkpoint matches the configured system and ansatz:

```bash
jaqmc hall train workflow.save_path=./runs/hall-train \
  system.nspins='[3,0]' system.flux=6 train.run.iterations=10000
jaqmc hall evaluate workflow.save_path=./runs/hall-eval \
  workflow.source_path=./runs/hall-train \
  system.nspins='[3,0]' system.flux=6
```

The built-in `laughlin` and `free` wavefunctions are fixed analytic ansätze with
no learnable parameters. Evaluate them directly with `jaqmc hall evaluate` with
no training checkpoint required:

```bash
jaqmc hall evaluate workflow.save_path=./runs/laughlin-n3 \
  system.flux=6 system.nspins='[3,0]' \
  wf.module=laughlin run.iterations=100000
```

See <project:eval.md> for all evaluation options. `jaqmc hall train` does not
support `laughlin` or `free`.

### Additional Evaluation Estimators

Density, pair correlation, angular-momentum projection, one-body reduced
density matrix, and wavefunction overlap are optional evaluation estimators.
Enable them via config, and see [evaluation estimators](#hall-estimators) for
options and required pairings, or <project:observables.md> for histogram
normalization scripts:

```bash
jaqmc hall evaluate workflow.save_path=./runs/hall-eval \
  workflow.source_path=./runs/hall-train \
  system.nspins='[3,0]' system.flux=6 \
  estimators.density.enabled=true \
  estimators.pair_correlation.enabled=true \
  estimators.one_rdm.enabled=true
```

## Reporting results

Extract the real part of `total_energy` and its statistical uncertainty from
evaluation outputs (see <project:../../guide/analyzing-evaluations.md>), then
apply any post-processing corrections from <project:energy-corrections.md> and
record whether angular-momentum penalties were used. Shared debug, resume, and
evaluation recipes are in <project:../../guide/running-workflows.md>.

## Further Reading

- **Energy corrections**: <project:energy-corrections.md>
- **Observable post-processing**: <project:observables.md>
- **Configuration reference**: <project:train.md>, <project:eval.md>,
  and their workflow defaults
- **Estimator physics**: <project:../../guide/estimators/index.md>
- **Running evaluations**: {ref}`recipe-resume-evaluate`

```{toctree}
:hidden:

energy-corrections.md
observables.md
Training <train.md>
Evaluation <eval.md>
```
