# Roadmap

JaQMC's near-term direction is to make advanced capabilities fit naturally into the same modular workflow model that already powers current system workflows. Rather than growing a long list of isolated features, the focus is on turning useful legacy and system-specific ideas into reusable, first-class framework components.

In practice, that means investing in estimator infrastructure, Hamiltonian support, and training objectives that broaden what can be expressed without forcing users onto special-case code paths.

This page is informational: it highlights the areas JaQMC is currently evolving toward. It is not a public task list, contribution roadmap, or commitment to a specific timeline or implementation order. The directions below reflect current project emphasis and may be useful context for contributors.

## Legacy Feature Migration

We will gradually integrate the remaining features from the previous version of JaQMC into the current framework.

- **Diffusion Monte Carlo**
  *Ref:* [NNDMC](https://www.nature.com/articles/s41467-023-37609-3).

- **Hybrid Pseudo-Hamiltonian support**
  Extend the current local [Pseudo-Hamiltonian](guide/estimators/ph.md) support to combine angular-momentum ($L^2$) terms with residual nonlocal [effective core potential](guide/estimators/ecp.md) channels.
  *Ref:* [NNQMC-PH](https://arxiv.org/abs/2505.19909).

## Long-term Roadmap

We aim to continuously improve JaQMC, with efforts focused on, but not limited to, the following areas:

- Neural network ansatz
- Optimization methods
- Systems and Hamiltonians
- Reusable estimators
- Other cutting-edge techniques
