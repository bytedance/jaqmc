# Density

For configuration options, see the estimator sections of each system's config reference ([molecule](#molecule-estimators), [solid](#solid-estimators), [hall](#hall-estimators)).

The density estimator accumulates histograms of electron positions over evaluation steps, producing a discretized picture of the electron density $n(\mathbf{r})$. Three variants match the three geometry types in JaQMC:

- {class}`~jaqmc.estimator.density.CartesianDensity`: projects positions onto user-defined directions in Cartesian space. Suited to molecules and other open-boundary systems.
- {class}`~jaqmc.estimator.density.FractionalDensity`: converts positions to fractional (lattice) coordinates and histograms within $[0, 1)$. Suited to periodic solids.
- {class}`~jaqmc.estimator.density.SphericalDensity`: histograms polar angle $\theta$ (and optionally azimuthal angle $\varphi$) on the Haldane sphere. Suited to FQHE simulations.

## How it works

Each variant inherits from `HistogramEstimator`, which handles the accumulation loop. On every evaluation step the estimator:

1. Calls `extract(data)` to map electron positions to histogram coordinates (a method each variant implements differently).
2. Bins the extracted coordinates into an N-dimensional histogram using `jnp.histogramdd`.
3. Accumulates the bin counts into a running total using Kahan summation to maintain float32 precision over millions of steps.

The estimator accumulates raw counts internally and emits no per-step statistics. When evaluation finishes, it writes two entries to `evaluation_digest.npz` prefixed by the estimator name (default `"density"`): `density` (the accumulated raw count array) and `density:n_steps` (the number of accumulated steps). Normalization by step count, walker count, and bin measure is left to post-processing (see [Normalizing outputs](#density-normalizing-outputs) below).

## Configuration

### Cartesian and fractional densities

For `CartesianDensity` and `FractionalDensity`, each active entry in `axes`
defines one histogram dimension (1-D, 2-D, or 3-D). Workflows choose default
axis names that match their geometry (for example, `x`/`y`/`z` in `molecule`
and `a`/`b`/`c` in `solid`), and setting an unwanted default axis to `null`
drops it before histogram construction.

Each `CartesianDensity` axis takes `direction` (normalized internally), `bins`,
and a `[min, max]` `range` (workflows such as `molecule` can auto-populate
`range: null` for their default axes, while custom axis names always require an
explicit `[min, max]` `range`). This example keeps only the `z` axis active:

```yaml
estimators:
  density:
    enabled: true
    axes:
      x: null
      y: null
      z:
        direction: [0, 0, 1]   # project onto z-axis (normalized internally)
        bins: 100              # number of histogram bins
        range: [-15.0, 15.0]   # min/max bounds in bohr
```

Each `FractionalDensity` axis takes `lattice_index` (`0`, `1`, or `2`) and
`bins`, with a fixed `[0, 1)` range in fractional coordinates:

```yaml
estimators:
  density:
    enabled: true
    axes:
      a:
        lattice_index: 0
        bins: 64
      b: null
      c: null
```

### Spherical density

`SphericalDensity` does not use an `axes` mapping. Instead, it configures
`bins_theta` (default `50`, over $[0, \pi]$) and an optional `bins_phi`
(default `null`, over $[-\pi, \pi]$). Leaving `bins_phi: null` produces a 1-D
histogram in $\theta$, while setting an integer produces a 2-D $(\theta, \varphi)$
histogram:

```yaml
estimators:
  density:
    enabled: true
    bins_theta: 50
    bins_phi: 100
```

(density-normalizing-outputs)=
## Normalizing outputs

For `CartesianDensity` and `FractionalDensity`, bins have uniform width along each configured axis or fractional coordinate, so divide raw counts by the total sample count (`n_walkers * n_steps`) and the uniform bin width or volume (see <project:../analyzing-evaluations.md> for a worked Cartesian example).

(spherical-density-normalization)=
For `SphericalDensity`, unweighted raw counts are stored in uniform angular bins, so dividing by $\Delta\theta$ alone distorts the density near the poles. Normalize each bin by its solid angle $\Delta\Omega_k$ (plus `n_walkers * n_steps`, and $R^2$ for surface density per unit area). See [Observable Post-Processing](#hall-histogram-postprocessing) for the exact solid-angle formula and a worked NumPy script.

## See also

- Configuration: [Molecule](#molecule-estimators), [Solid](#solid-estimators), [Hall](#hall-estimators)
- API: {class}`~jaqmc.estimator.density.CartesianDensity`, {class}`~jaqmc.estimator.density.FractionalDensity`, {class}`~jaqmc.estimator.density.SphericalDensity`
