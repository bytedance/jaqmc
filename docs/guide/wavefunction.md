# Wavefunction Architectures

JaQMC represents the many-electron wavefunction with a neural network ansatz.
Several architectures are available, each with configuration choices that trade
expressiveness for compute cost. All architecture settings live under the `wf.*`
config scope, and FermiNet, LapNet, and Psiformer support `standard`, `fp16_jac`, and
`fp16_mixed` <project:mixed-precision.md> modes.

Start with **FermiNet**. It is the default for molecules and the built-in periodic architecture for solids and the electron gas. For molecule runs, JaQMC also provides **LapNet** and **Psiformer**. Other systems define specialized ansätze on their own pages, such as **MHPO** for [quantum Hall](../systems/hall/index.md) and the continuous-pseudospin ansatz for [moire](../systems/moire/index.md).

```{tip}
To switch architectures, set `wf.module` — for example, `wf.module=lapnet` on the CLI. See [Swappable Modules](#swappable-modules) for how module paths work. When comparing model sizes, keep the architecture fixed, increase `ndets` or its width settings, and use the final energy to decide whether the larger model actually helps.
```

## FermiNet

**Systems**: molecules, solids, electron gas

FermiNet captures electron correlations through two interacting feature streams (a single-electron stream and an explicit pairwise electron-electron stream) that exchange information at each layer before projecting the single-electron features into orbital matrices combined via a log-sum-of-determinants.

Input features, envelopes, and orbital outputs adapt to the physical system: molecules use real orbitals with decaying atomic envelopes, while periodic systems use smooth periodic features, complex orbitals, and Bloch phase factors (see <project:periodic-boundaries.md> and each system guide under <project:../systems/index.md>).

- **Precision modes (`wf.precision`)**: `standard`, `fp16_jac`, and `fp16_mixed` (supported across molecules, solids, and the electron gas).
- **Paper**: [Ab initio solution of the many-electron Schrödinger equation with deep neural networks](https://link.aps.org/doi/10.1103/PhysRevResearch.2.033429)

### Suggested configurations

Small FermiNet (the default — shown here for reference, no overrides needed):

```yaml
wf:
  hidden_dims_single: [256, 256, 256, 256]
  hidden_dims_double: [32, 32, 32, 32]
  ndets: 16
```

Large FermiNet:

```yaml
wf:
  hidden_dims_single: [512, 512, 512, 512]
  hidden_dims_double: [32, 32, 32, 32]
  ndets: 32
```

## LapNet

**Systems**: molecules

LapNet is a lower-cost alternative to Psiformer with similar accuracy on the reported benchmarks. It uses the same molecule input features, Slater-determinant output path, and built-in electron-electron Jastrow factor (`wf.jastrow`) as Psiformer, so switching from FermiNet is mostly a matter of changing `wf.module`.

- **Precision modes (`wf.precision`)**: `standard`, `fp16_jac`, and `fp16_mixed`. In `fp16_mixed`, LapNet keeps its residual stream and LayerNorm reductions in FP32. When using `fp16_mixed` (either via `wf.precision` or a consumer override such as `sampler.wavefunction_precision=fp16_mixed`), setting `wf.use_layernorm=true` is recommended so intermediate attention and MLP activations stay well-scaled in FP16.
- **Paper**: [A computational framework for neural network-based variational Monte Carlo with Forward Laplacian](https://doi.org/10.1038/s42256-024-00794-x)

### Suggested configurations

Small LapNet:

```yaml
wf:
  module: lapnet
  num_layers: 4
  num_heads: 4
  heads_dim: 64
  ndets: 16
```

Large LapNet:

```yaml
wf:
  module: lapnet
  num_layers: 4
  num_heads: 8
  heads_dim: 64
  ndets: 32
```

## Psiformer

**Systems**: molecules

Psiformer replaces FermiNet's explicit pairwise stream with **multi-head self-attention**, capturing electron-electron correlations implicitly through attention rather than explicit features. This tends to be more accurate on larger molecules — in the original paper, a small Psiformer outperformed a large FermiNet despite having fewer parameters, with the advantage growing with system size.

As with FermiNet and LapNet, the output features are projected into enveloped orbitals and combined via a log-sum-of-determinants. Like LapNet, Psiformer includes an electron-electron **Jastrow factor** (`wf.jastrow`) that enforces the exact cusp condition (see the paper for details).

- **Precision modes (`wf.precision`)**: `standard`, `fp16_jac`, and `fp16_mixed`. In `fp16_mixed`, Psiformer additionally keeps its residual stream and LayerNorm reductions in FP32.
- **Paper**: [Self-Attention Ansatz for Ab-Initio Quantum Chemistry](https://openreview.net/forum?id=xveTeHVlF7j)

### Suggested configurations

Small Psiformer:

```yaml
wf:
  module: psiformer
  num_layers: 4
  num_heads: 4
  heads_dim: 64
  ndets: 16
```

Large Psiformer:

```yaml
wf:
  module: psiformer
  num_layers: 4
  num_heads: 8
  heads_dim: 64
  ndets: 32
```

## Full Configuration Reference

For the complete list of configurable fields, see the wavefunction sections of each system's configuration reference under <project:../systems/index.md>, or the [API reference](../api-reference/wavefunctions.md) for base classes, protocols, and output types.

If you are implementing a new architecture rather than selecting built-ins, continue with
<project:../extending/wavefunctions.md>.
