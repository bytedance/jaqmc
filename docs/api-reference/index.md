# API Reference

Python API documentation for public classes and functions, generated from source docstrings.

- **<project:workflows.md>**: Base `Workflow`, `VMCWorkflow`, `EvaluationWorkflow`, workflow configs, and `init_batched_data`.
- **<project:stages.md>**: `VMCWorkStage`, `EvaluationWorkStage`, `SamplingWorkStage`, stage builders, and stage state types.
- **<project:configuration.md>**: `parse_config`, `configurable_dataclass`, `ModuleConfig`, `runtime_dep`, `wire`, and module resolution.
- **<project:wavefunctions.md>**: `Wavefunction` base class and protocols, reusable input/backbone/orbital/envelope/Jastrow modules, and runtime walker containers ({class}`~jaqmc.data.Data`, {class}`~jaqmc.data.BatchedData`).
- **<project:estimators.md>**: `Estimator`, `PerWalkerEstimator`, `EstimatorStats`, `EstimatorPipeline`, toggles, and built-in energy and observable estimators.
- **<project:laplacian.md>**: Forward Laplacian transformation (`forward_laplacian`) and custom primitive rule registration.
- **<project:optimizers.md>**: `OptimizerLike` protocol, `SROptimizer`, `KFACOptimizer`, dynamic Optax wrappers, and learning-rate schedules.
- **<project:samplers.md>**: `SamplerLike`, `SamplePlan`, and `MCMCSampler`.
- **<project:writers.md>**: `Writer` base class and console, CSV, NPY, and W&B writers.
- **<project:geometry.md>**: Open-boundary, periodic-boundary, and spherical distance, coordinate, and proposal helpers.
- **<project:atomic.md>**: `Element`, `Atom`, `AtomicSystemConfig`, GTO evaluators, pseudopotential helpers, PySCF helpers, and pretraining utilities.
- **<project:utilities.md>**: Function transforms, `chunked_vmap`, clipping, supercell helpers, checkpointing, runtime configs, signal handling, and `parallel_jax` sharding primitives.

```{toctree}
:maxdepth: 2
:hidden:

workflows.md
stages.md
configuration.md
wavefunctions.md
estimators.md
laplacian.md
optimizers.md
samplers.md
writers.md
geometry.md
atomic.md
utilities.md
```
