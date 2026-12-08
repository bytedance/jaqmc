# Extending JaQMC

Write custom workflows, wavefunctions, and configurable components. If you are comfortable with Python but new to JAX, read <project:jax-for-jaqmc.md> before diving into the extension guides.

## I Want To...

- Understand how walker data is structured and batched → <project:runtime-data-conventions.md>
- Add a new system/app workflow (new `jaqmc <app> train` / `evaluate` path) → <project:writing-workflows.md>
- Add a new wavefunction architecture → <project:wavefunctions.md>
- Add a new estimator, sampler, optimizer, or writer → <project:custom-components/index.md>
- Understand programmatic configuration and module loading → <project:configuration.md>
- Use {mod}`jaqmc.laplacian` directly in an estimator → <project:forward-laplacian/index.md>
- Add custom `@custom_laplacian` rules → <project:forward-laplacian/custom-rules.md>
- Extend the Forward Laplacian transform or debug primitive dispatch and sparse fallback → <project:forward-laplacian/internals.md>
- Contribute changes or develop with coding agents → <project:contributing.md>
- Add or maintain a contributed workspace package → <project:../contrib/index.md>

If you are starting from scratch, the usual reading order is
<project:runtime-data-conventions.md> → <project:writing-workflows.md> →
<project:wavefunctions.md>, then the custom-component guides you actually need.

## What You Can Extend

| What | Purpose | Example |
|------|---------|---------|
| Workflow | Assembles components for a particular system type | Molecule, solid, quantum Hall |
| Wavefunction | Maps electron positions to log\|psi\| | FermiNet, LapNet, Psiformer, Laughlin |
| Estimator | Computes a physical observable | Spin, electron density, Ewald energy |
| Sampler | Proposes and accepts/rejects electron moves | Metropolis-Hastings |
| Optimizer | Transforms gradients into parameter updates | KFAC, Optax wrappers |
| Writer | Records per-step statistics | Console, NPY, CSV |

Most custom work involves estimators (new observables) or wavefunctions (new ansatzes). Samplers, optimizers, and writers rarely need custom implementations, since the built-in options cover most use cases.

```{toctree}
:maxdepth: 2
:hidden:

jax-for-jaqmc.md
runtime-data-conventions.md
writing-workflows.md
wavefunctions.md
custom-components/index.md
configuration.md
forward-laplacian/index.md
contributing.md
```
