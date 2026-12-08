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

- **`steps`** (default 10): Number of Metropolis-Hastings updates per stage iteration. More steps reduce autocorrelation between successive samples but increase computation per step.
- **`initial_width`** (default 0.1): Starting standard deviation of the Gaussian proposal. The sampler adapts this automatically.
- **`pmove_range`** (default `(0.5, 0.55)`): Target acceptance rate range. The sampler scales the proposal width up or down to stay in this range.
- **`adapt_frequency`** (default 100): How often (in stage iterations) the proposal width is adjusted. Every `adapt_frequency` steps, the sampler checks the mean acceptance rate. If it exceeds the upper bound of `pmove_range`, the width is scaled up by 1.1×. If it falls below the lower bound, the width is scaled down by 1.1×.
- **`wavefunction_precision`** (default `null`): Wavefunction precision mode used for Metropolis-Hastings evaluations (`null` inherits `wf.precision`). On wavefunctions that support a reduced-precision forward mode such as `fp16_mixed`, setting `sampler.wavefunction_precision=fp16_mixed` speeds up the `steps` proposals per iteration (see <project:mixed-precision.md>).

## Tuning the Sampler

### Acceptance Rate

A healthy acceptance rate is typically 0.3–0.7, with the optimal range around 0.5. The default `pmove_range` of `(0.5, 0.55)` works well for most systems. If you see pmove persistently outside this range at the start of a fresh run, adjust `initial_width`:

- **pmove too low** → `initial_width` is too large. Reduce it.
- **pmove too high** → `initial_width` is too small. Increase it.

The sampler adapts the width automatically, but a good starting value avoids a long adaptation transient. Larger systems with more electrons generally need a smaller `initial_width`.

### Number of Steps

The default `steps` value works for most systems. Increase it if you observe high autocorrelation in the energy estimates (energy variance doesn't decrease as expected). Decrease it if per-step training time is a bottleneck and pmove is healthy.

### Burn-in

In a fresh run, walkers start from an initial distribution (such as random positions near the nuclei in molecular and solid systems, or uniform coordinates on the sphere or supercell) that is far from the equilibrium distribution $|\psi|^2$. Training or evaluating on these early, unequilibrated samples introduces bias and noisy gradients. Each work stage exposes a `burn_in` setting (`train.run.burn_in` and `pretrain.run.burn_in` default to 100, while evaluation `run.burn_in` defaults to 0) that runs sampling-only steps before the stage loop begins — walkers are moved and the adaptive width stabilizes, without computing observables or gradients. Each burn-in step performs `steps` Metropolis-Hastings updates, so the total burn-in MH updates is `burn_in * steps`.

```bash
train.run.burn_in=100  # 100 steps × 10 MH updates = 1000 MH updates total
```

Burn-in is generally recommended for production training runs (e.g., 100–500 steps), and for evaluation runs that start without an equilibrated training checkpoint (e.g., `run.burn_in=100`). For quick tests, you can set `train.run.burn_in=0` to start immediately.

## Checkpoint Continuation

Restored checkpoints reuse their saved walker positions and adaptive proposal width instead of re-initializing from `initial_width`, while `steps`, `pmove_range`, and `wavefunction_precision` come from the current config. See <project:#checkpoint-state-inheritance> for the full restored-state and burn-in rules.

## See Also

- **Configuration:** Sampler configuration references under <project:/systems/index.md>
- **Extending:** <project:/extending/custom-components/samplers.md>
- **API reference:** <project:/api-reference/samplers.md>
