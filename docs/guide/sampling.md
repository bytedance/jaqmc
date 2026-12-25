# Sampling

At each training or evaluation step, JaQMC draws electron configurations from $|\psi|^2$ using Markov Chain Monte Carlo (MCMC). These samples are used to estimate local observables and, during training, energy gradients. Sample quality (how many, how independent, and how well-equilibrated) directly affects training stability and convergence.

## Number of Walkers

The sampler maintains a set of independent MCMC chains called **walkers**. The number of walkers is set by `workflow.batch_size` (default 4096). This is a *global* count divided evenly across all JAX devices (`num_processes * local_device_count`) and must be divisible by the total device count.

More walkers reduce the variance of the energy estimate at each step, but increase memory and computation. Fewer walkers are cheaper per step but noisier. For production runs, the default of 4096 is a reasonable starting point, while smaller systems or quick tests can use fewer (for example, 512–2048).

```bash
workflow.batch_size=2048
```

## How MCMC Sampling Works

For each walker, the sampler proposes a move displacing all electrons simultaneously, evaluates the wavefunction at the new position, and accepts or rejects the move based on the Metropolis-Hastings criterion. The fraction of accepted moves is the **pmove** (acceptance rate).

The proposal distribution is a Gaussian centered on the current position. Its width controls the step size: too wide and most proposals land in low-probability regions (low pmove), too narrow and walkers explore slowly (high pmove but poor mixing). Different workflows use different proposal geometries (e.g., PBC-wrapped for solids, spherical for quantum Hall). The proposal is selected automatically, and most workflows use the `MCMCSampler` defaults below, though individual systems may override defaults in their config reference.

## Key Parameters

These settings are configured under `sampler.*` (for example, `sampler.steps=20` or `sampler.initial_width=0.05`):

- **`steps`** (default 10): Number of Metropolis-Hastings updates per stage iteration. More updates reduce autocorrelation between successive samples but increase computation per iteration.
- **`initial_width`** (default 0.1): Starting standard deviation of the Gaussian proposal. The sampler adapts this automatically.
- **`pmove_range`** (default `(0.5, 0.55)`): Target acceptance rate range. The sampler scales the proposal width up or down to stay in this range.
- **`adapt_frequency`** (default 20): How often (in stage iterations) the proposal width is adjusted. Every `adapt_frequency` iterations, the sampler checks the mean acceptance rate over that window. If the rate falls outside `pmove_range`, the width is scaled up or down by a factor of up to 1.5, with larger adjustments when far from the target range and smaller ones near it.
- **`wavefunction_precision`** (default `null`): Wavefunction precision mode used for Metropolis-Hastings evaluations (`null` inherits `wf.precision`). On wavefunctions that support a reduced-precision forward mode such as `fp16_mixed`, setting `sampler.wavefunction_precision=fp16_mixed` speeds up the `steps` proposals per iteration (see <project:mixed-precision.md>).

## Tuning the Sampler

### Acceptance Rate

A healthy acceptance rate is typically 0.3–0.7, with the optimal range around 0.5. The default `pmove_range` of `(0.5, 0.55)` works well for most systems. The sampler adjusts the proposal width every `adapt_frequency` iterations (including during burn-in), so moderate mismatches usually settle quickly. If you see `pmove` stay persistently outside this range at the start of a fresh run, adjust `sampler.initial_width`:

- **`pmove` too low** → `sampler.initial_width` is too large. Reduce it.
- **`pmove` too high** → `sampler.initial_width` is too small. Increase it.

A good starting width avoids wasting early steps on adaptation. Larger systems with more electrons generally need a smaller `initial_width`. On a restored run, `sampler.initial_width` is ignored (see [Checkpoint Continuation](#checkpoint-continuation)). If `pmove` drifts after changing settings, let the sampler adapt from the saved width, lower `sampler.adapt_frequency` for faster adjustments, or set `run.burn_in` when running `evaluate`.

### Number of Steps

The default `steps` value works for most systems. Increase it if you observe high autocorrelation in the energy estimates (error bars on time-averaged energy estimates shrink slower than expected). Decrease it if per-iteration training time is a bottleneck and `pmove` is healthy.

### Burn-in

In a fresh run, walkers start from an initial distribution (such as random positions near the nuclei in molecular and solid systems, or uniform coordinates on the sphere or supercell) that is far from the equilibrium distribution $|\psi|^2$. Training or evaluating on these early, unequilibrated samples introduces bias and noisy gradients. Each work stage exposes a `burn_in` setting (`train.run.burn_in` and `pretrain.run.burn_in` default to 100, while evaluation `run.burn_in` defaults to 0). Burn-in runs sampling-only iterations before the stage loop begins so walkers equilibrate and the proposal width adapts without computing observables or gradients. Each burn-in iteration performs `steps` Metropolis-Hastings updates, so the total burn-in MH updates is `burn_in * steps`.

```bash
train.run.burn_in=100  # 100 iterations × 10 MH updates = 1000 MH updates total
```

Burn-in is generally recommended for production training runs (e.g., 100–500 iterations), and for evaluation runs that start without an equilibrated training checkpoint or that change precision or sampler settings (e.g., `run.burn_in=100`). For quick tests, you can set `train.run.burn_in=0` to start immediately.

(checkpoint-continuation)=
## Checkpoint Continuation

When you resume a run or start `evaluate` from a training checkpoint, JaQMC reuses the saved walker positions and adaptive sampler state (proposal width and running acceptance-rate statistics) instead of re-initializing from `sampler.initial_width`. Other sampler settings (`steps`, `adapt_frequency`, `pmove_range`, and `wavefunction_precision`) are taken from the current config. Resuming a stage from its own checkpoint also skips `burn_in`, whereas starting `evaluate` from `workflow.source_path` honors `run.burn_in`. See <project:#checkpoint-state-inheritance> for the full checkpoint restoration and burn-in rules.

## See Also

- **Configuration:** Sampler configuration references under <project:/systems/index.md>
- **Extending:** <project:/extending/custom-components/samplers.md>
- **API reference:** <project:/api-reference/samplers.md>
