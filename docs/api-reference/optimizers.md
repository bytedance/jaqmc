# Optimizers

JaQMC provides natural gradient optimizers (KFAC, SR) alongside standard optimizers from Optax. Natural gradient methods update the wavefunction in the Hilbert space rather than parameter space, which is typically more stable for VMC. See <project:../guide/optimizers/index.md> for background on choosing an optimizer.

## Configuration

For optimizer config keys, see the configuration reference under your system's page in <project:../systems/index.md>.

## Protocol

```{eval-rst}
.. autoclass:: jaqmc.optimizer.base.OptimizerLike
   :members:

.. autoclass:: jaqmc.optimizer.base.OptimizerInit
   :special-members: __call__

.. autoclass:: jaqmc.optimizer.base.OptimizerUpdate
   :special-members: __call__
```

## Optimizers provided by JaQMC

```{eval-rst}
.. autoclass:: jaqmc.optimizer.sr.SROptimizer
.. autoclass:: jaqmc.optimizer.kfac.KFACOptimizer
```

## Optimizers provided by <inv:optax:*:doc#index>

`jaqmc.optimizer.optax` dynamically wraps any compatible optimizer factory from
[Optax](inv:optax:*:doc#api/optimizers) via module-level `__getattr__`, turning
it into a JaQMC-configurable optimizer dataclass. `adam` and `lamb` are shown
below as examples rather than an exhaustive list.

```{note}
When using Optax, always use the ``optax:<name>`` wrapper (e.g. ``optax:adam``) to ensure compatibility with JaQMC's configuration system.
```

```{eval-rst}
.. autoclass:: jaqmc.optimizer.optax.adam
.. autoclass:: jaqmc.optimizer.optax.lamb
```

## Learning rate schedules

```{eval-rst}
.. autoclass:: jaqmc.optimizer.schedule.Standard
.. autoclass:: jaqmc.optimizer.schedule.Constant
```
