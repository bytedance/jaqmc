# Ewald summation

The Ewald summation computes electrostatic (Coulomb) energies in 3D and 2D periodic systems (such as `solid`, `electron-gas`, and `moire`). Direct summation of $1/r$ interactions converges extremely slowly under periodic boundary conditions, so the Ewald technique decomposes the sum into rapidly converging real-space and reciprocal-space series.

Periodic workflows apply {class}`~jaqmc.estimator.ewald.EwaldSum` (3D) or {class}`~jaqmc.estimator.ewald.EwaldSum2D` (2D) automatically with fixed default cutoffs, without exposing separate Ewald YAML fields.

For a pedagogical derivation, see [Ewald Summation (Qijing Zheng)](http://staff.ustc.edu.cn/~zqj/posts/Ewald-Summation/).

## Formulation

The key idea is to split each point charge into a short-range part (screened by a Gaussian) and a long-range part (the compensating Gaussian). The short-range part converges quickly in real space, while the smooth long-range part converges quickly in reciprocal (Fourier) space.

The total electrostatic energy is:

$$
V_\text{Ewald} = V_\text{real} + V_\text{recip} + V_\text{self} + V_\text{charged}
$$

All formulas below use atomic units ($4\pi\epsilon_0 = 1$). $\Omega$ denotes the 3D simulation cell volume ({class}`~jaqmc.estimator.ewald.EwaldSum`), $A$ denotes the 2D simulation cell area ({class}`~jaqmc.estimator.ewald.EwaldSum2D`), and $\mathbf{n}$ runs over lattice translation vectors (periodic images). The implementation treats all charged particles (electrons and ions) uniformly.

### Real-space term

Interactions between screened charges, summed over particle pairs $i, j$ and periodic images $\mathbf{n}$. The self-interaction ($i=j$, $\mathbf{n}=\mathbf{0}$) is excluded:

$$
V_\text{real} = \frac{1}{2} \sum_{\mathbf{n}} \sum_{i, j} q_i q_j
  \frac{\text{erfc}(\alpha |\mathbf{r}_{ij} + \mathbf{n}|)}
  {|\mathbf{r}_{ij} + \mathbf{n}|}
  \times (1 - \delta_{\mathbf{n},0}\delta_{ij})
$$

### Reciprocal-space term

The compensating Gaussian distributions are summed in Fourier space over nonzero reciprocal lattice vectors. Using the symmetry $|S(-\mathbf{G})|^2 = |S(\mathbf{G})|^2$, the implementation sums over half of reciprocal space ($\mathbf{G} > 0$, one vector from each $\pm\mathbf{G}$ pair):

$$
V_\text{recip} = \frac{1}{2} \sum_{\mathbf{G} \neq 0} W(G) |S(\mathbf{G})|^2
  = \sum_{\mathbf{G} > 0} W(G) |S(\mathbf{G})|^2,
\qquad
S(\mathbf{G}) = \sum_{k} q_k e^{i \mathbf{G} \cdot \mathbf{r}_k}
$$

The reciprocal weight $W(G)$ depends on the spatial dimension:

$$
W_\text{3D}(G) = \frac{4\pi}{\Omega G^2} e^{-G^2 / 4\alpha^2},
\qquad
W_\text{2D}(G) = \frac{2\pi}{A\,G} \operatorname{erfc}\!\left(\frac{G}{2\alpha}\right)
$$

### Self-energy correction

Removes the spurious interaction of each Gaussian cloud with its own point charge:

$$
V_\text{self} = - \frac{\alpha}{\sqrt{\pi}} \sum_k q_k^2
$$

### Charged-system correction

For non-neutral cells, the $\mathbf{G}=0$ divergence is regularized by a uniform neutralizing background:

$$
V_\text{charged, 3D} = - \frac{\pi}{2 \Omega \alpha^2} \left( \sum_k q_k \right)^2,
\qquad
V_\text{charged, 2D} = - \frac{\sqrt{\pi}}{A \alpha} \left( \sum_k q_k \right)^2
$$

## Computational details

**Ewald parameter $\alpha$.** Chosen heuristically as $\alpha = 5.0 / h_\text{min}$, where $h_\text{min}$ is the smallest perpendicular height of the simulation cell. This ensures the real-space erfc terms decay to negligible values within the cell boundaries.

**G-vector selection and cutoffs.** When constructing `EwaldSum` or `EwaldSum2D` directly in Python, candidate reciprocal lattice vectors are generated on a grid bounded by `ewald_gmax` (default `200`), and real-space images span `nlatvec` lattice shells (default `1`). Only reciprocal vectors whose weight $W(G)$ exceeds a tolerance ($10^{-12}$) are kept, which dramatically reduces the sum size.

## See also

- API: {class}`~jaqmc.estimator.ewald.EwaldSum`, {class}`~jaqmc.estimator.ewald.EwaldSum2D`
