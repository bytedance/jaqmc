# Writing Workflows

This tutorial walks through building a complete QMC workflow from scratch, using the hydrogen atom example ({ghsrc}`src/jaqmc/app/hydrogen_atom.py`) as a guide.

It is aimed at framework developers writing workflow code. For running existing
workflows, resuming or evaluating runs, and interpreting outputs, see
<project:../guide/running-workflows.md>.

## Prerequisites

Before starting, make sure you have:

- Proficiency in Python
- Working knowledge of the JAX concepts JaQMC relies on (see <project:jax-for-jaqmc.md> if you are new to JAX)
- Basic familiarity with [Flax Linen](inv:flax:*:doc#index)
- Core quantum mechanics concepts (wavefunctions, potential energy, observables)
- JaQMC installed (see <project:../getting-started/quick-start.md>)

## What You Will Build

This tutorial builds a VMC solver for the one-electron hydrogen atom with the
trial wavefunction $\psi(r) = \exp(\alpha r)$, optimizing $\alpha$ toward the
exact ground state ($\alpha = -1$, $E = -0.5\text{ Ha}$). You will first define
the physical components in Steps 1–4 (runtime data, wavefunction, potential
energy estimator, and walker initializer). Next, you will assemble them into
configurable training and evaluation workflows in Steps 5–6, and finally expose
the workflow as a CLI command in Step 7.

## Step 1: Define Data Structures

Define a typed data container for your runtime inputs:

```{literalinclude} ../../src/jaqmc/app/hydrogen_atom.py
:pyobject: HydrogenAtomData
```

{class}`~jaqmc.data.Data` subclasses are automatically registered as JAX
PyTrees, so they flow through `jit`, `grad`, and `vmap` seamlessly. In most
cases, define `Data` for a single walker: per-walker particle coordinates live
in fields such as `electrons`, and the framework adds batching later. See
<project:runtime-data-conventions.md> for the full data convention.

:::{admonition} What goes in `Data`?
:class: tip

Put values that **change at runtime** in `Data`, such as particle coordinates.
Values that **determine array shapes or control flow** (for example,
`n_particles` and `ndim`) belong in the configuration, because JAX needs to
know them at compile time.
:::

## Step 2: Implement the Wavefunction

Define a variational wavefunction as a parameterized model that returns
$\log|\psi|$ for numerical stability. For hydrogen, $\psi(r) = \exp(\alpha r)$:

```{literalinclude} ../../src/jaqmc/app/hydrogen_atom.py
:pyobject: HydrogenAtom
```

The {class}`~jaqmc.wavefunction.Wavefunction` base class is a Flax Linen
[`nn.Module`](inv:flax:py:class#flax.linen.Module). You implement
`__call__(data)` to define the forward pass. The framework then invokes
{meth}`~jaqmc.wavefunction.Wavefunction.evaluate` (`evaluate(params, data)`), a
wrapper around Flax's {meth}`~flax.linen.Module.apply` that takes `params`
explicitly for differentiation.

## Step 3: Create the Potential Energy Estimator

JaQMC already provides built-in kinetic
({class}`~jaqmc.estimator.kinetic.EuclideanKinetic`) and total energy
({class}`~jaqmc.estimator.total_energy.TotalEnergy`) estimators, so you only
need to implement the system-specific potential energy. Subclass
{class}`~jaqmc.estimator.PerWalkerEstimator` and implement
{meth}`~jaqmc.estimator.PerWalkerEstimator.evaluate_single_walker`:

```{literalinclude} ../../src/jaqmc/app/hydrogen_atom.py
:pyobject: PotentialEnergy
```

`evaluate_single_walker` operates on one walker at a time and returns
`(stats_dict, state)`. Any unused parameters in the method signature can be
ignored. Returning a key with the `energy:` prefix tells `TotalEnergy` to
include it in `total_energy`, which becomes the VMC optimization target.
Decorating the class with {deco}`~jaqmc.utils.config.configurable_dataclass`
registers it with JaQMC's YAML and CLI configuration system (see
<project:configuration.md>).

## Step 4: Initialize Walker Data

The data initializer generates the starting electron positions for a local
walker batch. The workflow calls it with `size` (the local batch size for this
process, rather than the global batch size) and a JAX PRNG key:

```{literalinclude} ../../src/jaqmc/app/hydrogen_atom.py
:pyobject: data_init
```

Unlike `Data` and `PerWalkerEstimator`, `data_init` constructs an entire batch
rather than a single walker. When it returns a plain {class}`~jaqmc.data.Data`
object, JaQMC assumes `electrons` already has a leading walker axis and treats
any other fields as shared across walkers. Return a
{class}`~jaqmc.data.BatchedData` instance when your workflow needs non-default
batched or shared fields (see <project:runtime-data-conventions.md>).

## Step 5: Build the Training Workflow

With the individual pieces in place, you can assemble them into a configurable
workflow in three parts: grouping the estimators, declaring the shared workflow
fields, and wiring the training stage.

### 1. Group Estimators

Subclass {class}`~jaqmc.estimator.EstimatorCollection` to organize estimators
into a nested configuration tree (`estimators.energy.*` and
`estimators.density.*`):

```{literalinclude} ../../src/jaqmc/app/hydrogen_atom.py
:pyobject: HydrogenEnergyEstimators
```

```{literalinclude} ../../src/jaqmc/app/hydrogen_atom.py
:pyobject: HydrogenEstimators
```

Because fields run in declaration order, `total` receives the `energy:kinetic`
and `energy:potential` outputs computed earlier in the collection. See
<project:custom-components/estimators.md> for more on how estimator collections
work.

### 2. Declare Shared Fields

Since training and evaluation share the same wavefunction, sampler, and
estimators, declare those fields once in a shared base dataclass:

```{literalinclude} ../../src/jaqmc/app/hydrogen_atom.py
:pyobject: HydrogenAtomWorkflowBase
```

Each field's default value sets its YAML and CLI default. Annotating a field
with {class}`~jaqmc.utils.config.ModuleConfig` lets users swap its
implementation from configuration (see <project:configuration.md>), while
{func}`~jaqmc.estimator.WithToggles` adds an `enabled` toggle to `density` and
leaves it off by default.

### 3. Wire the Training Stage

The training workflow subclasses `HydrogenAtomWorkflowBase` and
{class}`~jaqmc.workflow.vmc.VMCWorkflow`, building its
{class}`~jaqmc.workflow.stage.vmc.VMCWorkStage` inside
{meth}`~jaqmc.workflow.Workflow.build_runtime`:

```{literalinclude} ../../src/jaqmc/app/hydrogen_atom.py
:pyobject: HydrogenAtomTrainWorkflow
```

When the workflow runs, `VMCWorkflow` loads the configuration and creates the
output directory before calling `build_runtime()`, where you assign
`self.train_stage` and `self.data_init`.

Inside `build_runtime()`, `self.wf.evaluate` connects the wavefunction to the
rest of the stage: `configure_sample_plan` passes it to the sampler,
`configure_optimizer` shares it with both the optimizer and the loss gradients,
and `wire(self.estimators.energy.kinetic, ...)` injects it into the kinetic
energy estimator. Production wavefunctions expose separate `logpsi` and
`phase_logpsi` methods instead (see <project:wavefunctions.md>).

:::{admonition} Wiring rule
:class: note

**The stage builder wires the optimizer and loss gradients automatically, while the workflow wires custom runtime dependencies.** Call {func}`~jaqmc.utils.wiring.wire` on any estimator that needs `f_log_psi` or other runtime inputs before passing it to `configure_estimators(...)` (see <project:custom-components/index.md>).
:::

## Step 6: Build an Evaluation Workflow

An evaluation workflow subclasses `HydrogenAtomWorkflowBase` and
{class}`~jaqmc.workflow.evaluation.EvaluationWorkflow` to sample and evaluate
observables without an optimizer:

```{literalinclude} ../../src/jaqmc/app/hydrogen_atom.py
:pyobject: HydrogenAtomEvalWorkflow
```

`EvaluationWorkflow` exposes the stage's run settings and writers directly as
`self.run_config` (configured under `run`) and `self.writers`, and expects
`build_runtime()` to assign `self.evaluation_stage`. Overriding `estimators`
allows both `energy` and `density` to be toggled via
{func}`~jaqmc.estimator.WithToggles`, while {func}`~jaqmc.estimator.HideLoss`
removes training-only `loss_weight` options.

To evaluate a trained model, point `workflow.source_path` at the training
output directory so `EvaluationWorkflow` loads the saved parameters, walkers,
and sampler state from its checkpoint. Omit this field only for parameter-free
wavefunctions:

```yaml
workflow:
  source_path: ./my-training-output  # directory containing train_ckpt_*.npz files
```

## Step 7: Add CLI Support

Once your workflow classes are ready, wrap them with `make_cli` to expose YAML
configuration files (`--yml`), dotlist overrides, and dry-run validation
(`--dry-run`):

```python
from jaqmc.app.hydrogen_atom import HydrogenAtomTrainWorkflow
from jaqmc.utils.cli import make_cli


@make_cli
def main(configs, dotlist, dry_run):
    workflow = HydrogenAtomTrainWorkflow.from_config(configs, dotlist)
    workflow.initialize_runtime(dry_run=dry_run)
    return workflow(dry_run=dry_run)


if __name__ == "__main__":
    main()
```

You can run your script directly with `python my_workflow.py`, or try the
built-in hydrogen example to check configuration resolution, train the model,
and evaluate a saved checkpoint:

```bash
jaqmc hydrogen-atom train --dry-run   # print resolved YAML without training
jaqmc hydrogen-atom train             # energy converges toward -0.5 Ha
jaqmc hydrogen-atom evaluate workflow.source_path=<save_path> estimators.density.enabled=true
```

To expose both `train` and `evaluate` subcommands in your own app, combine them
in a Click group as shown below:

::::{admonition} Multiple subcommands (train + evaluate)
:class: dropdown

```python
import click
from jaqmc.utils.cli import make_cli


@click.group()
def cli():
    pass


@cli.add_command
@make_cli(name="train", help="Train the model.")
def train(configs, dotlist, dry_run):
    from my_module import MyTrainWorkflow

    workflow = MyTrainWorkflow.from_config(configs, dotlist)
    workflow.initialize_runtime(dry_run=dry_run)
    return workflow(dry_run=dry_run)


@cli.add_command
@make_cli(name="evaluate", help="Evaluate a trained model.")
def evaluate(configs, dotlist, dry_run):
    from my_module import MyEvalWorkflow

    workflow = MyEvalWorkflow.from_config(configs, dotlist)
    workflow.initialize_runtime(dry_run=dry_run)
    return workflow(dry_run=dry_run)


if __name__ == "__main__":
    cli()
```
::::

To register a Click group under the top-level `jaqmc <app>` CLI (for example,
`jaqmc my-app train` and `jaqmc my-app evaluate`), expose it as a `jaqmc.apps`
entry point in a contribution package (see
<project:../contrib/adding-contributions.md>) or add it in
{ghsrc}`src/jaqmc/app/cli.py`. See <project:../guide/running-workflows.md> for
more on CLI options and YAML configuration.

## Programmatic Usage

Workflows can also be driven directly from Python. Call
{meth}`~jaqmc.workflow.Workflow.from_config` to construct a
{class}`~jaqmc.workflow.base.Workflow` instance, initialize its runtime with
{meth}`~jaqmc.workflow.Workflow.initialize_runtime`, and invoke it. Passing
`dry_run=True` to both `initialize_runtime` and the workflow call resolves the
configuration without initializing the distributed runtime or running any
stages:

```python
from jaqmc.app.hydrogen_atom import HydrogenAtomTrainWorkflow

config_dict = {
    "workflow": {"seed": 42, "save_path": "./output"},
    "train": {
        "run": {"iterations": 100},
        "optim": {"learning_rate": {"rate": 0.05}},
    },
}

wf = HydrogenAtomTrainWorkflow.from_config(config_dict)
wf.initialize_runtime()
wf()

# dry_run=True configures without executing (useful for inspecting resolved config)
wf = HydrogenAtomTrainWorkflow.from_config(config_dict)
wf.initialize_runtime(dry_run=True)
wf(dry_run=True)
```

## Production Workflows

Production workflows (see {ghsrc}`src/jaqmc/app/molecule/` and
{ghsrc}`src/jaqmc/app/solid/`) follow the same structure as the hydrogen
workflow, with options declared as dataclass fields and stages constructed in
`build_runtime()`. Placing runtime-only work such as SCF calculations in
`build_runtime()` lets dry runs inspect the configuration without executing
that setup.

## Next Steps

- <project:custom-components/index.md>: make estimators and other components configurable via YAML
- <project:wavefunctions.md>: build neural network ansatzes with Flax Linen
- <project:configuration.md>: learn how configuration resolution and overrides work under the hood
- <project:../contrib/adding-contributions.md>: package a workflow and register it under `jaqmc <app>`
- {ghsrc}`src/jaqmc/app/molecule/`: explore a more complex workflow example
