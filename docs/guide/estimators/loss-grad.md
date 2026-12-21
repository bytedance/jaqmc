# Loss and gradient

During VMC training, {class}`~jaqmc.estimator.loss_grad.LossGrad` computes parameter gradients for VMC optimization by combining weighted terms contributed via {func}`~jaqmc.estimator.loss_grad.loss_term` and {func}`~jaqmc.estimator.loss_grad.direct_loss_term` by gradient-enabled estimators ({class}`~jaqmc.estimator.total_energy.TotalEnergy`, {class}`~jaqmc.estimator.det_balance.DeterminantBalance`, {class}`~jaqmc.estimator.overlap.Overlap`, {class}`~jaqmc.estimator.spin.SpinSquared`, and {class}`~jaqmc.estimator.angular_momentum.SphericalAngularMomentum`).

## VMC energy gradient

For energy minimization, the goal is to find wavefunction parameters $\theta$ that minimize the variational energy

$$
E(\theta) = \frac{\langle \psi_\theta | H | \psi_\theta \rangle}
                  {\langle \psi_\theta | \psi_\theta \rangle}
$$

In VMC, $E(\theta)$ is estimated by averaging the local energy $E_L = H\psi/\psi$ over walker positions sampled from $|\psi_\theta|^2$.

To minimize $E(\theta)$, we need its gradient with respect to $\theta$. Because the sampling distribution $|\psi_\theta|^2$ depends on $\theta$, we cannot simply backpropagate through the local energy average. Accounting for the sampling distribution, the gradient of the variational energy is:

$$
\nabla_\theta E
  = 2 \operatorname{Re} \left\langle
      (\nabla_\theta \log\psi_\theta)^* \left(E_L - \left\langle E_L \right\rangle\right)
  \right\rangle
$$

where $\langle \cdot \rangle$ is the Monte Carlo average over walkers. Each walker contributes its log-wavefunction gradient $\nabla_\theta \log\psi_\theta$, weighted by how far its local energy deviates from the mean. For real wavefunctions this reduces to $2 \langle (E_L - \langle E_L \rangle) \nabla_\theta \log|\psi_\theta| \rangle$.

The $\langle E_L \rangle$ baseline arises from differentiating the ratio $\langle \psi|H|\psi \rangle / \langle \psi|\psi \rangle$ (quotient rule) and accounts for the fact that neural network wavefunctions are not normalized. It also reduces the variance of the gradient estimate, since walkers near the mean energy contribute little.

(penalty-loss-terms)=
## Penalty loss terms

Penalty estimators contribute weighted terms via {func}`~jaqmc.estimator.loss_grad.loss_term`. For a Hermitian operator $\hat{\mathcal{O}}$ with local value $\mathcal{O}_L = \hat{\mathcal{O}}\psi_\theta / \psi_\theta$, penalty weight $w$, and optional scalar wrapper $f$ (identity by default, or $f(u) = u^2$ for squared penalties such as spin contamination), the contribution to the loss is $w\, f(\langle \hat{\mathcal{O}} \rangle)$, and its parameter gradient is

$$
\nabla_\theta \bigl(w\, f(\langle \hat{\mathcal{O}} \rangle)\bigr)
  = w\, f'(\langle \hat{\mathcal{O}} \rangle) \left[
      2 \operatorname{Re}\!\left\langle
        (\nabla_\theta \log\psi_\theta)^* (\mathcal{O}_L - \langle \mathcal{O}_L \rangle)
      \right\rangle
      + \langle \nabla_\theta \hat{\mathcal{O}} \rangle
    \right].
$$

For $\theta$-independent Hermitian operators (`TotalEnergy`, `Overlap`, and `SphericalAngularMomentum`), the explicit operator derivative $\langle \nabla_\theta \hat{\mathcal{O}} \rangle$ vanishes. An estimator can also differentiate the local observable $\mathcal{O}_L$ directly with respect to both $|\psi_\theta|^2$ and $\theta$, as used by {class}`~jaqmc.estimator.spin.SpinSquared` (see <project:spin.md> and {mod}`jaqmc.estimator.loss_grad`).

During training, {class}`~jaqmc.estimator.loss_grad.LossGrad` sums all active weighted local observables $w\, f'(\langle \operatorname{Re}\mathcal{O}_L \rangle)\, \mathcal{O}_L$ into a single effective local Hamiltonian $H_{\text{eff},L}$ while keeping `total_energy` as the unpenalized variational energy. Per-walker direct parameter gradients are averaged over the walkers that pass the outlier filter below (zeroing clipped or NaN walkers) and added to the covariance gradient, while already-reduced direct gradients from {class}`~jaqmc.estimator.EstimatorStats` (`step_reduced`, as used by pretraining and {class}`~jaqmc.estimator.det_balance.DeterminantBalance`) are added directly. Direct-gradient-only objectives that differentiate at fixed walker positions use {func}`~jaqmc.estimator.loss_grad.direct_loss_term`, which also selects how {class}`~jaqmc.optimizer.sr.SROptimizer` preconditions them (`sr_mode="fisher"` for physical objectives or `sr_mode="null_space"` for internal parameterization regularizers such as {class}`~jaqmc.estimator.det_balance.DeterminantBalance`).

## Outlier clipping

Before centering the effective local Hamiltonian $H_{\text{eff},L}$ for the covariance gradient, {class}`~jaqmc.estimator.loss_grad.LossGrad` (`train.grads.*`) clips $H_{\text{eff},L}$ across the walker batch to suppress extreme outliers. This affects the gradient only, while reported losses remain unclipped averages. Let $s$ denote `train.grads.clip_scale` (default `5.0`, though individual system workflows may override this). The following methods can be chosen via `train.grads.clip_method`:

- `mad` (default): clips to $[m - s \cdot \mathrm{MAD},\; m + s \cdot \mathrm{MAD}]$, where $m = \mathrm{median}(H_{\text{eff},L})$ and $\mathrm{MAD} = \mathrm{median}(|H_{\text{eff},L} - m|)$.
- `iqr`: clips to $[Q_1 - s \cdot \mathrm{IQR},\; Q_3 + s \cdot \mathrm{IQR}]$, where $Q_1$ and $Q_3$ are the first and third quartiles.
- `none`: disables clipping entirely.

For complex wavefunctions, the real and imaginary parts of $H_{\text{eff},L}$ are clipped separately. Decreasing `clip_scale` clips more aggressively, which stabilizes gradients at the cost of introducing bias. For noisy runs, you can tighten `clip_scale` from the default `5.0`:

```yaml
train:
  grads:
    clip_method: mad
    clip_scale: 3.0
```

## Wavefunction precision

For mixed-precision runs, `LossGrad` inherits `wf.precision` by default and can be overridden separately via `train.grads.wavefunction_precision` (see <project:../mixed-precision.md>).

## See also

- Penalty estimators: <project:det-balance.md>, <project:overlap.md>, <project:spin.md>, [Angular momentum penalties](../../systems/hall/index.md#angular-momentum-penalties)
- Custom penalties: [Add a Penalty Loss Term](#custom-penalty-loss)
- Configuration: Gradient configuration references under <project:../../systems/index.md>
- API: {func}`~jaqmc.estimator.loss_grad.loss_term`, {func}`~jaqmc.estimator.loss_grad.direct_loss_term`, {class}`~jaqmc.estimator.loss_grad.LossGrad`, {class}`~jaqmc.estimator.total_energy.TotalEnergy`
