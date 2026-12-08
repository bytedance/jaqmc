# Custom Components

In the <project:../writing-workflows.md> tutorial, we built estimators and passed them to `configure_estimators()`. This works well for simple cases, but as your components grow, you'll want users to be able to tune parameters via YAML — without exposing internal wiring details like `f_log_psi` in the config file.

JaQMC solves this with three building blocks: {deco}`~jaqmc.utils.config.configurable_dataclass`, {func}`~jaqmc.utils.wiring.runtime_dep`, and {func}`~jaqmc.utils.wiring.wire`.

## The Two Kinds of Fields

A typical component has two kinds of fields:

- **Config fields** — User-tunable knobs like `mode`, `cutoff`, or `steps`. These appear in YAML and `--dry-run` output.
- **Runtime dependencies** — Values set programmatically by the workflow at startup, like `f_log_psi` or `nspins`. These don't belong in YAML — they come from the wavefunction, the system config, or other live objects that the workflow controls.

## `@configurable_dataclass`

The {deco}`~jaqmc.utils.config.configurable_dataclass` decorator prepares a
class for typed configuration parsing. A concrete workflow's `from_config`
method or {func}`~jaqmc.utils.config.parse_config` constructs instances from
YAML.

```python
from jaqmc.estimator import PerWalkerEstimator
from jaqmc.utils.config import configurable_dataclass

@configurable_dataclass
class MyEstimator(PerWalkerEstimator):
    cutoff: float = 1e-8  # appears in YAML
```

This is equivalent to writing `@dataclass(kw_only=True)` plus the serialization setup manually, but in one step.

## `runtime_dep()`

Use `runtime_dep()` to declare a field as a runtime dependency. These fields are hidden from serialization — they won't appear in YAML output or be read from config files.

```python
from jaqmc.estimator import PerWalkerEstimator
from jaqmc.utils.wiring import runtime_dep

@configurable_dataclass
class MyEstimator(PerWalkerEstimator):
    cutoff: float = 1e-8                              # config field
    f_log_psi: SomeCallable = runtime_dep()            # required
    data_field: str = runtime_dep(default="electrons")  # optional
```

Two forms:

- **`runtime_dep()`**: Required. Must be provided in the constructor or set via `wire()` (validated by `wire()` and `check_wired()`).
- **`runtime_dep(default=...)`**: Optional. Uses the default if not explicitly wired.

## `wire()`

`wire()` injects runtime dependencies from a keyword dict into a dataclass instance. It sets any `runtime_dep` field whose name matches a key, and raises an error if required deps are still missing.

```python
from jaqmc.utils.wiring import wire

est = MyEstimator()
wire(est, f_log_psi=wf.evaluate)
```

This is equivalent to setting the attribute directly:

```python
est = MyEstimator()
est.f_log_psi = wf.evaluate
```

`wire()` is most useful when you want to inject several dependencies at once and have missing required ones reported immediately.

`wire()` also recurses into nested dataclass fields, so nested components get wired automatically.

## Putting It Together

Here is a simplified excerpt of {class}`~jaqmc.estimator.kinetic.EuclideanKinetic`, showing how a built-in estimator uses all three mechanisms:

```python
from jaqmc.estimator import PerWalkerEstimator
from jaqmc.estimator.kinetic import LaplacianMode
from jaqmc.utils.config import configurable_dataclass
from jaqmc.utils.wiring import runtime_dep
from jaqmc.wavefunction import NumericWavefunctionEvaluate

@configurable_dataclass
class EuclideanKinetic(PerWalkerEstimator):
    """Kinetic energy estimator in Euclidean geometry.

    Args:
        mode: Laplacian computation strategy.
        f_log_psi: Log-amplitude function (runtime dep).
        data_field: Data field containing positions (runtime dep).
    """
    mode: LaplacianMode = LaplacianMode.scan  # shown with scan for simplicity
    f_log_psi: NumericWavefunctionEvaluate = runtime_dep()  # required runtime dep
    data_field: str = runtime_dep(default="electrons")      # optional runtime dep

    def evaluate_single_walker(
        self, params, data, prev_walker_stats, state, rngs
    ):
        # Uses self.f_log_psi to compute the Laplacian of log|psi|
        ...
        return {"energy:kinetic": kinetic_energy}, state
```

Construct it directly by passing the dependency yourself:

```python
kinetic = EuclideanKinetic(f_log_psi=wf.evaluate)
```

Or wire the runtime dependency into a typed estimator field on the workflow:

```python
wire(workflow.estimators.energy.kinetic, f_log_psi=workflow.wf.evaluate)
```

The user can tune `mode` in YAML. Runtime deps like `f_log_psi` stay invisible in config:

```yaml
estimators:
  energy:
    kinetic:
      mode: fori_loop
```

## Wiring a VMC Stage

When `VMCWorkStage.builder(run_config, wavefunction, name="train")` runs,
the workflow passes already-parsed components into the builder's configuration
methods. The builder wires `f_log_psi` into the optimizer and gradient computation:

```python
builder.configure_optimizer(train_config.optim, f_log_psi=wf.evaluate)
```

The workflow wires sampler and estimator runtime dependencies, then passes
those objects in:

```python
wire(workflow.sampler)
builder.configure_sample_plan(wf.evaluate, {"electrons": workflow.sampler})
```

## Writing Custom Components

For guides on implementing each component type — what to subclass, which methods to override, and what runtime deps to expect:

```{toctree}
:hidden:

estimators
optimizers
samplers
writers
```

:::::{grid} 1 2 2 2
:gutter: 3

::::{grid-item-card} Estimators
:link: estimators
:link-type: doc

Compute physical observables.
::::

::::{grid-item-card} Optimizers
:link: optimizers
:link-type: doc

Transform gradients into parameter updates.
::::

::::{grid-item-card} Samplers
:link: samplers
:link-type: doc

Propose and accept/reject electron moves.
::::

::::{grid-item-card} Writers
:link: writers
:link-type: doc

Record per-step statistics.
::::

:::::

For how the fixed configuration schema and module fields work, see
<project:../configuration.md>.
