# Determinant balance

Multi-determinant wavefunctions combine several Slater determinants, but during early VMC training a single determinant can dominate the sum while the others stop learning. The determinant-balance estimator ({class}`~jaqmc.estimator.det_balance.DeterminantBalance`, logged as `det_balance`) measures this imbalance and applies a temporary penalty that keeps all determinants active ([Foster et al., Nat. Commun. 17, 9976 (2026)](https://doi.org/10.1038/s41467-026-76604-2)).

## Usage

Molecule, solid, electron gas, and Hall training workflows enable `estimators.det_balance` automatically, so no extra estimator flags are needed. The reported `total_energy` always reflects the unpenalized variational energy.

The only setting that changes between pretrained and unpretrained multi-determinant runs is `wf.det_init_spread`, which controls the relative variation across determinants in `[0, 1]`. By default (`1.0`), each determinant starts with independent random projection weights. Setting a small value (such as `1e-3`) initializes every determinant from a shared set of base weights plus a small random perturbation, so all determinants begin at nearly equal magnitudes without being identical copies:

- **With pretraining (`pretrain.run.iterations > 0`)**: leave `wf.det_init_spread` at `1.0`. Matching mean-field orbitals already brings the determinants to comparable scales.
- **Without pretraining (`pretrain.run.iterations=0`, or workflows without a pretraining stage such as Hall with `wf.ndets > 1`)**: set `wf.det_init_spread` to `1e-3`.

For example, an unpretrained multi-determinant molecule run can be configured on the CLI:

```bash
jaqmc molecule train pretrain.run.iterations=0 wf.det_init_spread=1e-3
```

or in YAML:

```yaml
pretrain:
  run:
    iterations: 0
wf:
  det_init_spread: 1e-3
```

To train without the balancing penalty, two options are available:

- `estimators.det_balance.loss_weight=0.0` keeps logging `det_balance` without adding `loss:det_balance` or applying a gradient penalty.
- `estimators.det_balance.enabled=false` turns the estimator off completely and skips its wavefunction evaluation.

Evaluation workflows leave `estimators.det_balance` disabled by default (`enabled: false`). Enabling it during evaluation reports only the `det_balance` diagnostic without a penalty term.

## Monitoring and tuning

Determinant collapse does not always look like an unstable run. A collapsed wavefunction can converge smoothly with low variance while effectively behaving like a single-determinant or reduced-determinant model, quietly losing multi-determinant capacity.

In `train_stats.csv`, two columns track the estimator:

- `det_balance` is `0.0` when all determinants have equal magnitude and grows as determinants fall behind the dominant one.
- `loss:det_balance` records the weighted penalty term (`loss_weight * D * det_balance`, where $D$ is `wf.ndets`) while the penalty is active.

Keeping a nonzero regularization term through late training slightly shifts the variational energy minimum. To prevent early collapse without biasing the final energy, the balancing penalty releases automatically once VMC training reaches `min_steps` (default `1000`) and the batch-mean `det_balance` drops to or below `tolerance` (default `0.2` nats). After release, the penalty stays off permanently and `loss:det_balance` drops to `0.0` for the rest of the run.

If `det_balance` stays well above `0.2` during early training or climbs back up after release, the default schedule (`loss_weight: 0.001`, `min_steps: 1000`, `tolerance: 0.2`) can be adjusted:

- **Collapse while the penalty is active**: increase `estimators.det_balance.loss_weight` (for example, `0.005` or `0.01`) to apply a stronger restoring force during early VMC steps.
- **Collapse after release**: lower `estimators.det_balance.tolerance` (for example, `0.1`) or raise `estimators.det_balance.min_steps` (for example, `5000`) so the penalty stays active until the determinants are more tightly balanced. Setting `estimators.det_balance.tolerance=0.0` disables automatic release and keeps the penalty active throughout training, at the cost of a small variational bias.

## Why determinants collapse

To see why both initialization and an early penalty matter, consider how multi-determinant wavefunctions such as FermiNet, LapNet, and Psiformer combine $D$ orbital determinants in the log domain:

$$
\log|\psi(\mathbf{x})| = \log \left| \sum_{d=1}^{D} \operatorname{sign}(\det M_d(\mathbf{x})) \exp(\ell_d(\mathbf{x})) \right|, \qquad \ell_d(\mathbf{x}) = \log|\det M_d(\mathbf{x})|.
$$

For a system with $N_e$ electrons, scaling the orbitals of a determinant by a factor $c$ multiplies its determinant by $c^{N_e}$, so small differences in orbital scale are amplified by $N_e$ in $\ell_d$. Differentiating the log-sum-exp gives softmax-like weights:

$$
\frac{\partial \log|\psi|}{\partial \ell_d} \propto \operatorname{sign}(\det M_d) \exp(\ell_d - \max_{d'} \ell_{d'}).
$$

Any determinant whose log-amplitude falls several units behind the largest determinant receives an exponentially suppressed gradient. Without pretraining to anchor the orbitals, one determinant can quickly dominate the sum while the remaining $D - 1$ determinants stop updating.

## How the penalty works

### KL-divergence metric

For each walker configuration $\mathbf{x}$, {class}`~jaqmc.estimator.det_balance.DeterminantBalance` converts $\ell_d(\mathbf{x}) = \log|\det M_d(\mathbf{x})|$ into normalized determinant weights via log-softmax:

$$
\log \pi_d(\mathbf{x}) = \ell_d(\mathbf{x}) - \operatorname{logsumexp}_{d'}(\ell_{d'}(\mathbf{x})).
$$

The reported observable is the per-determinant KL divergence (in nats) from a uniform distribution over the $D$ determinants:

$$
\text{det\_balance}(\mathbf{x}) = -\frac{1}{D}\sum_{d=1}^{D} \left(\log \pi_d(\mathbf{x}) + \log D\right) = D_{\mathrm{KL}}\!\left(\mathrm{Uniform}(D) \parallel \pi(\mathbf{x})\right) \ge 0.
$$

This metric vanishes when all $D$ determinants have equal magnitude ($\pi_d = 1/D$) and grows linearly with the log-amplitude gap of a lagging determinant. Because it is normalized by $D$, it stays unchanged if determinants are duplicated ($D \to kD$), so the same `tolerance` threshold applies across different `wf.ndets` values. For single-determinant wavefunctions ($D \le 1$), the estimator skips wavefunction evaluation and reports `0.0`.

### Direct parameter gradient

While the penalty is active, the unnormalized sum $D\,\langle\text{det\_balance}(\mathbf{x})\rangle$ is weighted by `loss_weight` ($\lambda_{\text{det}}$):

$$
\mathcal{L}_{\text{det}}(\theta) = \lambda_{\text{det}} \, D \left\langle \text{det\_balance}(\mathbf{x}) \right\rangle_{\mathbf{x} \sim |\psi_\theta|^2}.
$$

Following [Foster et al.](https://doi.org/10.1038/s41467-026-76604-2), {class}`~jaqmc.estimator.det_balance.DeterminantBalance` differentiates $D\,\text{det\_balance}(\mathbf{x})$ directly with respect to $\theta$ at fixed walker positions, without differentiating through the sampling distribution $|\psi_\theta|^2$ or modifying the local energy:

$$
\nabla_\theta \mathcal{L}_{\text{det}} = \lambda_{\text{det}} \left\langle \sum_{d=1}^{D} \left(D \pi_d(\mathbf{x}) - 1\right) \nabla_\theta \ell_d(\mathbf{x}) \right\rangle.
$$

Under gradient descent, lagging determinants ($\pi_d < 1/D$) are pulled up while dominant determinants ($\pi_d > 1/D$) are pushed down until the balancing force and the energy gradient reach equilibrium.

No extra optimizer configuration is needed when using {class}`~jaqmc.optimizer.sr.SROptimizer`. The estimator submits its gradient through {func}`~jaqmc.estimator.loss_grad.direct_loss_term` with `sr_mode="null_space"` as described in <project:loss-grad.md>, routing the update in the score null space so Fisher damping does not amplify it (see <project:../optimizers/sr-spring-march.md>).

## See also

- Gradient assembly and outlier clipping: <project:loss-grad.md>
- Configuration: Training and evaluation estimator references under <project:../../systems/index.md>
- API: {class}`~jaqmc.estimator.det_balance.DeterminantBalance`, {func}`~jaqmc.wavefunction.output.orbital.approx_equal_det_init`
