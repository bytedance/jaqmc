(hall-histogram-postprocessing)=
# Observable Post-Processing

During evaluation (`jaqmc hall evaluate`), optional estimators such as
`estimators.density` (`SphericalDensity`) and `estimators.pair_correlation`
(`PairCorrelation`) write accumulated histograms to `evaluation_digest.npz`.
Because the two estimators weight their bins differently, they require
different normalization formulas.

For estimator configuration defaults, see [evaluation estimators](#hall-estimators).
For energy background and finite-size corrections, see
<project:energy-corrections.md>.

## Spherical Density

`estimators.density` stores unweighted raw angular counts in `density`
(alongside `density:n_steps`). Dividing by $\Delta\theta$ alone distorts the
density near the poles. Instead, divide each bin by its exact solid angle
$\Delta\Omega_k = \Delta\varphi \, (\cos\theta_k - \cos\theta_{k+1})$ (with
$\Delta\varphi = 2\pi$ when `bins_phi` is `null`), `n_walkers * n_steps`, and
$R^2$ (for surface density $n(\theta)$ or $n(\theta, \varphi)$ integrating to
$N$ over $4\pi R^2$):

```python
from pathlib import Path
import numpy as np

eval_dir = Path("runs/hall-eval")
digest = np.load(eval_dir / "evaluation_digest.npz")
with np.load(max(eval_dir.glob("evaluation_ckpt_*.npz"))) as ckpt:
    n_walkers = ckpt["batched_data/data/electrons"].shape[0]

counts = digest["density"]  # shape (bins_theta,) or (bins_theta, bins_phi)
n_steps = int(digest["density:n_steps"])
radius = np.sqrt(
    3.0
)  # set to your run's system.radius, or np.sqrt(flux / 2) (here flux=6)

theta_edges = np.linspace(0.0, np.pi, counts.shape[0] + 1)
theta_centers = 0.5 * (theta_edges[:-1] + theta_edges[1:])
d_cos = np.cos(theta_edges[:-1]) - np.cos(theta_edges[1:])

if counts.ndim == 1:
    d_omega = 2.0 * np.pi * d_cos
else:
    phi_edges = np.linspace(-np.pi, np.pi, counts.shape[1] + 1)
    phi_centers = 0.5 * (phi_edges[:-1] + phi_edges[1:])
    d_phi = 2.0 * np.pi / counts.shape[1]
    d_omega = d_phi * d_cos[:, None]

surface_density = counts / (n_walkers * n_steps * radius**2 * d_omega)
angular_density = counts / (n_walkers * n_steps * d_omega)
```

## Pair Correlation

`estimators.pair_correlation` bins unordered electron pairs ($i < j$) by
geodesic separation angle $\theta_{ij} \in [0, \pi]$ into `bins` uniform bins
and already weights each pair by $1 / \sin\theta_{ij}$ during accumulation.
Normalizing the saved histogram $H_k$ to the radial pair correlation function
$g(\theta)$ therefore requires only a scalar factor:

$$g(\theta_k) = \frac{4 b}{\pi N^2 n_{\text{walkers}} n_{\text{steps}}} \, H_k$$

where $b$ is `estimators.pair_correlation.bins`, $N$ is the total electron
count, $n_{\text{walkers}}$ is the global `workflow.batch_size`, and
$n_{\text{steps}}$ is `pair_correlation:n_steps`. Under this FQHE convention, a
uniform distribution gives $g(\theta) = (N - 1) / N$, satisfying
$\int g(\theta)\,\rho\,dA = N - 1$:

```python
from pathlib import Path
import numpy as np

eval_dir = Path("runs/hall-eval")
digest = np.load(eval_dir / "evaluation_digest.npz")
with np.load(max(eval_dir.glob("evaluation_ckpt_*.npz"))) as ckpt:
    n_walkers, n_electrons, _ = ckpt["batched_data/data/electrons"].shape

hist = digest["pair_correlation"]
n_steps = int(digest["pair_correlation:n_steps"])
n_bins = hist.shape[0]

g_theta = hist * (4.0 * n_bins) / (np.pi * n_electrons**2 * n_walkers * n_steps)
theta_edges = np.linspace(0.0, np.pi, n_bins + 1)
theta_centers = 0.5 * (theta_edges[:-1] + theta_edges[1:])
```
