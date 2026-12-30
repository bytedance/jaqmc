# Troubleshooting

Reproducible debugging evidence includes the original command or YAML, the
resolved `train_config.yaml` or `evaluation_config.yaml`, the seed, and the
first bad step. Final energy conclusions are better supported by a separate
evaluation run than by the training log.
<project:analyzing-evaluations.md> describes the analysis workflow.

## When Training Starts but Metrics Look Wrong

### Training Diverges or Energy Becomes NaN

By default, VMC training stops when `loss` becomes NaN
(`train.run.stop_on_nan="loss"`). The rows just before the failure in
`train_stats.csv` or other training outputs usually contain the best clues.

- If the bad row is step 0, look at initialization, pretraining quality, system
  setup, or the local-energy estimator.
- If `pmove` was already near 0 or 1 before the NaN, start with sampling:
  proposal width, burn-in, and whether the initialized wavefunction gives a
  reasonable distribution.
- If `energy:kinetic`, `energy:potential`, or another `energy:*`
  component becomes NaN before `loss`, debug that estimator or the wavefunction
  values it differentiates.
- If the previous row was finite and the next row becomes NaN with a large jump
  in `total_energy` or `total_energy_var`, the previous optimizer update likely
  pushed the parameters into an unstable region. Reduce the update size by
  lowering `train.optim.learning_rate.rate`, and for KFAC also consider a
  smaller `train.optim.norm_constraint` or a larger `train.optim.damping`.
- If only rare rows spike while most rows are finite, treat it as a local-energy
  tail problem rather than a generic optimizer failure. See
  [Rare Spikes or Heavy Energy Tails](#rare-spikes-or-heavy-energy-tails).
- If reduced-precision evaluation (<project:mixed-precision.md>) is enabled via
  `wf.precision` or `*.wavefunction_precision`, test with `standard` precision
  and check the architecture-specific stability notes in <project:wavefunction.md>.
- Try `jax.enable_x64=true` (with `wf.precision=standard`) to check whether the
  issue is sensitive to numerical precision by enabling `float64`. Model
  parameters remain `float32` by default, while wavefunction inputs, values,
  determinant calculations, and similar computations promote to `float64`.

If this started after adding custom code, check shapes early. Custom component
shape bugs often show up first as NaNs or other errors (see
[Shape Mismatch in Custom Components](#shape-mismatch-in-custom-components)).

### Training Looks Good but Evaluation Gets Worse

**Symptom:** the training log reports a low or improving `total_energy`, but a
separate evaluation from the checkpoint gives a higher energy or larger error
bar.

This usually means the training-time estimate is flattering the run. Common
causes are sampling bias during optimization, train/eval configuration drift,
too little evaluation burn-in, or comparing different observables.

Try these first:

- Compare the training and evaluation configs and make sure the system,
  wavefunction, and other relevant settings match.
- Set or increase evaluation burn-in (`run.burn_in`, which defaults to `0` in `evaluate`) if the sampler still looks far from equilibrium, especially when switching `sampler.wavefunction_precision` from a reduced-precision mode during training to `standard` during evaluation (see <project:mixed-precision.md>).
- If training `pmove` or energy estimates drift suspiciously, revisit sampler
  settings in training as well.

### Energy Not Converging or High Variance

**Symptom:** `total_energy` fluctuates widely, `total_energy_var` remains high,
or the curve does not plateau after many steps.

Likely causes are insufficient pretraining, too few walkers, an overly large
learning rate, poor sampler mixing, or a wavefunction that is too small for the
system.

Try these checks first:

- If `pmove` stays far from 0.5 for many steps, tune
  `sampler.initial_width` first. Persistent mismatch usually means the
  proposal scale is off.
- If your workflow includes pretraining, increase it. For molecular systems,
  1,000-10,000 pretraining steps is a common starting range, and a pretrain
  loss around `1e-4` is often reasonable.
- Tune the learning rate and other optimizer settings.
- Try a larger or more expressive wavefunction.

### Energy Is Suspiciously Low or Another Observable Looks Wrong

**Symptom:** the energy is below a trusted variational reference, or a change
looks "too good" without a matching reduction in variance. The same pattern can
show up for other observables as well.

- Re-evaluate the checkpoint with frozen parameters to separate a training-time
  sampling issue from a genuinely lower estimate.
- Check the system definition and make sure you are comparing the same physical
  system as the reference.
- If `pmove` stays far from 0.5 for many steps, fix
  `sampler.initial_width` before trusting the estimate.
- Inspect walker trajectories or checkpointed walker configurations. Walkers
  that stay spatially localized, break an expected symmetry, or get stuck in an
  unexpected spin arrangement usually indicate insufficient sampling. In that
  case, revisit burn-in, the proposal strategy, and walker initialization.
- Verify that the chosen wavefunction family enforces the intended
  antisymmetry and continuity.
- If a custom estimator contributes to `energy:*`, validate signs, factors,
  units, and batch reductions against a simple trusted case.

### Rare Spikes or Heavy Energy Tails

**Symptom:** most steps look normal, but occasional spikes dominate
`total_energy_var` or make evaluation error bars unstable.

**Likely causes:** cusp-condition problems, discontinuities, singular-point
handling, coordinate wrapping errors.

Start by finding where the high-energy walkers are. In particular, look for
spikes near nuclei, close electron-electron approaches, singular points, or
periodic cell boundaries.

## Sampling Symptoms

### `pmove` Too High or Too Low

**Symptom:** the MCMC acceptance rate (`pmove`) stays far from the healthy
range. The sampler adapts toward the default target range of `0.50-0.55`, while
values around `0.3-0.7` are usually acceptable.

**What `pmove` means:** the fraction of proposed electron moves accepted by the
Metropolis-Hastings rule, averaged over walkers and sampler sub-steps.

Short transients at the start of a run are normal. Persistent extremes are the
signal to act.

If `pmove` stays very high, for example above `0.8`, increase the starting
proposal width with `sampler.initial_width=...`. If `pmove` stays very low,
reduce the width instead (restored checkpoints reuse their saved proposal
width; see <project:#checkpoint-state-inheritance>).

See <project:sampling.md> for the sampler parameters and adaptation behavior.

## Configuration and Runtime Issues

### Config Typo or Unused Config Keys

**Symptom:** the run aborts during parsing with a validation error:

```text
train.run.iteration
  Unexpected keyword argument [type=unexpected_keyword_argument, ...]
```

**Cause:** typed parsing rejects unknown fields. Common causes include:

- A typo, such as `train.run.iteration` instead of `train.run.iterations`.
- Passing a training YAML or `train_config.yaml` directly to
  `jaqmc <app> evaluate`, where stage keys (`run`, `writers`) live at the root.
- Keys meant for another command (for example, `solver.*` belongs to
  `jaqmc <app> reference prepare`, not `train`) or leftovers from older configs
  such as `pretrain.reference.*`.

**Fix:**

- Check the spelling of the key named in the error message and run `--dry-run`
  to inspect the resolved config.
- Keep shared `system` and `wf` settings separate from training-only YAML keys
  (see [Sharing YAML between `train` and `evaluate`](#sharing-train-eval-yaml)).
  If you already trained without a split file, copy `system`, `wf`, and any
  non-default `sampler` or `estimators` settings from `train_config.yaml` into
  a new evaluation YAML (dropping `train`/`pretrain` sections) and add
  `workflow.source_path`, `workflow.save_path`, and `run.iterations`.
- Consult the matching system configuration reference for available fields.

```{tip}
CLI override syntax has no spaces around `=`: `key=value`, not `key = value`.
```

### Invalid Spin or Electron Count Mismatch

**Symptom:**

```text
ValueError: Impossible s_z=... for N electrons.
ValueError: Impossible s_z=... (scale=...) for N electrons.
ValueError: s_z must be a half integer. Got ....
ValueError: s_z * scale must be a half integer (scale=...). Got s_z=....
```

**Cause:** `system.s_z` must be compatible with the total electron count `N` in
the simulated system (for example, a 10-electron system cannot have a total spin
projection of `0.5`):

- **Molecules:** `2 * s_z` must be an integer with `abs(2 * s_z) <= N` and the
  same parity as `N`.
- **Solids:** `system.s_z` is defined per primitive cell, so `2 * scale * s_z`
  (where `scale = abs(det(supercell_matrix))`) must be an integer with
  `abs(2 * scale * s_z) <= N` and the same parity as the supercell electron
  count `N`.

**Fix:**

- **Molecules:** count the total explicit electrons (accounting for any
  `total_charge` or pseudopotentials) and choose a compatible `s_z`: `0` for a
  singlet, `1` for a triplet, and so on. The `system.module=atom` shortcut uses
  the neutral atom's default `s_z` from the bundled element table. Define the
  atom with `system.atoms` instead when you need a custom `total_charge` or
  `s_z`.
- **Solids:** count the supercell explicit electrons (accounting for
  `total_charge`, pseudopotentials, and `scale`) and set `system.s_z` to the
  desired supercell spin projection divided by `scale`. Floating-point fields
  accept unquoted rational fractions directly (for example, `s_z: 0.5` for a
  1-cell doublet, `s_z: 1/6` for a 3-cell doublet instead of a rounded decimal,
  or `s_z: 0.25` for a 4-cell triplet with two unpaired electrons). To simulate
  an unpolarized (`s_z: 0`) state of a primitive cell with an odd electron
  count, use an even-scale supercell. See
  [Supercell Expansion](../systems/solid/index.md#supercell-expansion) for
  details.

### Reference Does Not Match the Configured System

**Symptom:** a molecule or solid run aborts while loading `reference.npz` with
one of these errors:

```text
ValueError: Reference occupied k-points do not match the configured supercell twist.
ValueError: Reference geometry does not match the configured solid.
ValueError: Reference lattice does not match the configured solid.
ValueError: Reference nspins=(...) does not match (...).
ValueError: Reference geometry does not match the configured molecule.
ValueError: Reference electron spins do not match the configured molecule.
```

**Cause:** `reference.npz` was generated for a different geometry, primitive
lattice, electron count, supercell, or twist. This typically happens when
reusing a run
directory (`workflow.save_path`, `workflow.restore_path`, or
`workflow.source_path`) after editing `system.*` or when passing a stale
`reference=` file.

**Fix:**

- **Unset `reference`:** delete the stale `reference.npz` in the searched run
  directory (or choose a new `workflow.save_path`) so the next run can generate
  a matching reference automatically, or run `jaqmc <app> reference prepare` to
  replace it.
- **Explicit `reference=`:** point `reference=` to a file prepared for the
  current system, or omit the `reference=` setting so automatic resolution can
  run.

Resolution order, automatic-generation requirements, and preparation options
are covered on the [molecule](../systems/molecule/reference.md) and
[solid](../systems/solid/reference.md) reference pages.

### Checkpoint Resume Ends Immediately

**Symptom:** after restoring a checkpoint, the run terminates immediately without
any training steps.

**Cause:** the checkpoint was saved at step `N`, and `train.run.iterations` is
still set to `N`. The loop condition `step < iterations` is false from the
start.

**Fix:** increase `train.run.iterations` beyond the checkpoint step. For
example, if you restore at step 1000, set `train.run.iterations=2000`.

See <project:running-workflows.md> for more on resuming and checkpointing.

### Batch Size Not Divisible by Device Count

**Symptom:**

```text
ValueError: Sharding spec ('qmc_batch_axis',) implies that array axis 0 is partitioned D times, but does not evenly divide the dimension size N.
```

Multi-host runs also check divisibility by process count first and raise:

```text
ValueError: Batch size N must be divisible by number of processes P.
```

**Fix:** for a fresh run, choose a `workflow.batch_size` that divides evenly by
the total number of JAX devices across all processes (for example, `4096` or
`8192` on 4 devices). When resuming or evaluating an existing checkpoint, the
saved walker count overrides `workflow.batch_size` (see
<project:#checkpoint-state-inheritance>), so
run on a device count that divides the checkpoint's walker count.

(slow-gpu-jit-compilation)=
### Slow GPU JIT Compilation

**Symptom:** cold JIT compilation on GPU stalls for several minutes before the
first training or evaluation step runs.

**Fix:** on JAX `0.8.1` and newer (earlier JAX releases reject unknown XLA
flags), disable XLA's experimental GPU fusion autotuner via `XLA_FLAGS`:

```bash
XLA_FLAGS="--xla_gpu_experimental_enable_fusion_autotuner=false" jaqmc ...
```

If `XLA_FLAGS` is already set in the environment, append the flag to the
existing value rather than replacing it.

Disabling fusion autotuning can add roughly 1% steady-state step-time overhead
on smaller systems, so use it for large systems where cold compilation is slow
and omit it on smaller runs or long jobs where that step-time overhead matters.

[Persistent compilation cache](#persistent-compilation-cache) avoids repeating
cold compilation across restarts, though it does not speed up the first compile.

## Custom Component Errors

### Shape Mismatch in Custom Components

**Symptom:** errors mention unexpected coordinate shapes, failed concatenation,
or `vmap` axis mismatches while adding custom wavefunctions, estimators, or
samplers.

**Likely causes:** mixing up one-walker `Data` shapes with `BatchedData`
metadata, or using a custom layout inconsistently across components.

Start with these checks:

- Inside `Wavefunction.__call__` or a per-walker estimator, `data.electrons`
  should usually represent one walker, not `(batch, ...)`.
- Read the runtime data conventions in
  <project:/extending/runtime-data-conventions.md>.
- Validate field-level shapes, such as `batched_data.data.electrons`, not only
  the `BatchedData` wrapper itself.
- Confirm that every field listed in `fields_with_batch` actually carries a
  leading walker axis.
- Remember that unbatched fields are often shared arrays such as `atoms` or
  `charges`, not necessarily scalars.
- For built-in-style layouts, use per-walker `(n_particles, ndim)` and batched
  `(batch, n_particles, ndim)` for particle fields such as `electrons`.
- If your custom layout differs, keep it internally consistent across sampler,
  wavefunction, estimators, and workflow wiring.

## When Asking for Help

Include this evidence pack in your issue or discussion:

- Primary symptom and first bad step.
- Exact command, YAML files, and resolved config.
- Seed, checkpoint path, and whether parameters were frozen for comparison.
- Training values for `total_energy`, `total_energy_var`, and `pmove`, plus
  evaluation values for `total_energy` and `total_energy_var` (or
  `total_energy_real` and `total_energy_real_var` for complex wavefunctions).
- The cheapest separating test you already ran and what changed.
