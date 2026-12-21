# Electron Gas Training

Configuration reference for `jaqmc electron-gas train`.
This page shows the train workflow defaults. `--dry-run` prints the
resolved config for a specific run. Keys use the same dot notation as CLI
overrides, such as `train.run.iterations=5000`. Defaults are resolved in this
order: schema defaults, YAML config, then CLI overrides. For evaluation config,
see <project:eval.md>.

Root-level runtime keys such as `logging.*`, `jax.*`, and `distributed.*` are
shared by all commands. See <project:../../guide/runtime-configuration.md>.

## Workflow (`workflow.*`)

These keys control workflow-level settings shared across all stages.

```{eval-rst}
.. config-defaults::
   :prefix: workflow
   :defaults-from: jaqmc.app.electron_gas.workflow.ElectronGasTrainWorkflow
```

(electron-gas-train-system)=
## System (`system.*`)

Defines the three-dimensional homogeneous electron gas in a simple-cubic
simulation cell. See <project:index.md> for the Wigner-Seitz radius, spin
count, and twist conventions.

```{eval-rst}
.. config-defaults::
   :prefix: system
   :defaults-from: jaqmc.app.electron_gas.workflow.ElectronGasTrainWorkflow
```

(electron-gas-train-wf)=
## Wavefunction (`wf.*`)

Default module selection is `ElectronGasWavefunction`
(`jaqmc.app.electron_gas.wavefunction:ElectronGasWavefunction`), which shares
its architecture with {class}`~jaqmc.app.solid.wavefunction.SolidWavefunction`
while disabling envelope decay (`wf.envelope_type` must remain the string
`'null'`) and requiring `wf.full_det=true`.

```{eval-rst}
.. config-defaults::
   :prefix: wf
   :defaults-from: jaqmc.app.electron_gas.workflow.ElectronGasTrainWorkflow
   :scope: ElectronGas
```

(electron-gas-train-sampler)=
## Sampler (`sampler.*`)

The electron-gas workflow uses adaptive Metropolis-Hastings sampling with a
periodic Gaussian proposal. Pretraining and training share these settings.

```{eval-rst}
.. config-defaults::
   :prefix: sampler
   :defaults-from: jaqmc.app.electron_gas.workflow.ElectronGasTrainWorkflow
```

---

(electron-gas-train-stage)=
## Train Stage (`train.*`)

The main VMC optimization loop. Samples electron configurations in the periodic
cell, computes the jellium local energy, and updates wavefunction parameters.

(electron-gas-train-run)=
### Run options (`train.run.*`)

```{eval-rst}
.. config-defaults::
   :prefix: train.run
   :defaults-from: jaqmc.app.electron_gas.workflow.ElectronGasTrainWorkflow
```

(electron-gas-train-optim)=
### Optimizer (`train.optim.*`)

- Default optimizer module: `kfac`. Effective defaults for the built-in
  optimizers are listed below.

#### KFAC options

```{eval-rst}
.. config-defaults::
   :prefix: train.optim
   :defaults-from: jaqmc.app.electron_gas.workflow.ElectronGasTrainWorkflow
   :scope: KFAC
```

#### SR options

```{eval-rst}
.. config-defaults:: jaqmc.optimizer.sr.SROptimizer
   :prefix: train.optim
   :scope: SR
```

#### Adam options

```{eval-rst}
.. config-defaults:: jaqmc.optimizer.optax.adam
   :prefix: train.optim
   :scope: Adam
```

#### LAMB options

```{eval-rst}
.. config-defaults:: jaqmc.optimizer.optax.lamb
   :prefix: train.optim
   :scope: LAMB
```

(electron-gas-train-writers)=
### Writers (`train.writers.*`)

The train stage enables `console`, `csv`, and `npy` writers by default.
`csv` and `npy` write `train_stats.csv` and `train_stats.npy` in
`workflow.save_path` and take no extra configuration keys. Set
`train.writers.csv=null` or `train.writers.npy=null` to disable them.

#### Console writer (`train.writers.console.*`)

```{eval-rst}
.. config-defaults::
   :prefix: train.writers.console
   :defaults-from: jaqmc.app.electron_gas.workflow.ElectronGasTrainWorkflow
```

(electron-gas-train-grads)=
### Loss gradients (`train.grads.*`)

Loss and gradient estimator. Computes the VMC loss and parameter gradients. See
[Loss and gradient](../../guide/estimators/loss-grad.md) for the mathematical
derivation and outlier clipping details.

```{eval-rst}
.. config-defaults::
   :prefix: train.grads
   :defaults-from: jaqmc.app.electron_gas.workflow.ElectronGasTrainWorkflow
```

---

## Pretrain Stage (`pretrain.*`)

Initializes the neural network to match analytic free-electron plane-wave
orbitals before VMC training. Walkers are sampled from the free-electron
reference distribution during pretraining, and the run and writer settings
follow the same schemas as the train stage.

When training a multi-determinant wavefunction without pretraining
(`pretrain.run.iterations=0`), set `wf.det_init_spread=1e-3` alongside the
default `estimators.det_balance` penalty to prevent determinant collapse (see
<project:../../guide/estimators/det-balance.md>).

### Run options (`pretrain.run.*`)

```{eval-rst}
.. config-defaults::
   :prefix: pretrain.run
   :defaults-from: jaqmc.app.electron_gas.workflow.ElectronGasTrainWorkflow
```

### Optimizer (`pretrain.optim.*`)

- Default optimizer module: `optax:adam`, and its effective keys are listed
  below.

#### Effective Adam defaults

```{eval-rst}
.. config-defaults::
   :prefix: pretrain.optim
   :defaults-from: jaqmc.app.electron_gas.workflow.ElectronGasTrainWorkflow
   :scope: Adam
```

### Writers (`pretrain.writers.*`)

The pretrain stage enables `console`, `csv`, and `npy` writers by default.
`csv` and `npy` write `pretrain_stats.csv` and `pretrain_stats.npy` in
`workflow.save_path` and take no extra configuration keys. Set
`pretrain.writers.csv=null` or `pretrain.writers.npy=null` to disable them.

#### Console writer (`pretrain.writers.console.*`)

```{eval-rst}
.. config-defaults::
   :prefix: pretrain.writers.console
   :defaults-from: jaqmc.app.electron_gas.workflow.ElectronGasTrainWorkflow
```

---

(electron-gas-train-estimators)=
## Estimators (`estimators.*`)

Training and evaluation share the same estimator collection, with training
exposing `loss_weight` settings for VMC gradient and penalty computation (see
[Loss and gradient](../../guide/estimators/loss-grad.md) and
[How Estimators Work](../../guide/estimators/index.md)) and keeping the
total-energy estimator always enabled. See the
[evaluation estimator config](#electron-gas-estimators) for evaluation
defaults.

```{eval-rst}
.. config-defaults::
   :prefix: estimators
   :defaults-from: jaqmc.app.electron_gas.workflow.ElectronGasTrainWorkflow
```
