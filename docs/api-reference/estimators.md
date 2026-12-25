# Estimators

API reference for built-in estimators. For physics background and derivations, see <project:/guide/estimators/index.md>. For writing and registering custom estimators, see <project:/extending/custom-components/estimators.md>.

## Base classes

```{eval-rst}
.. autoclass:: jaqmc.estimator.EstimatorStats
   :members:

.. autoclass:: jaqmc.estimator.Estimator
   :members: init, evaluate_batch, finalize_stats, finalize_state

.. autoclass:: jaqmc.estimator.PerWalkerEstimator
   :members: evaluate_single_walker, reduce, evaluate_batch

.. autoclass:: jaqmc.estimator.histogram.HistogramEstimator
   :members: _histogram_spec, extract, _weights, init, evaluate_batch, finalize_state

.. autoclass:: jaqmc.estimator.EstimatorCollection
   :members: is_enabled, set_enabled

.. autofunction:: jaqmc.estimator.WithToggles

.. autofunction:: jaqmc.estimator.HideLoss

.. autoclass:: jaqmc.estimator.EstimatorPipeline
   :members: init, evaluate, finalize_stats, digest

```

## Built-in estimators

### Kinetic energy

```{eval-rst}
.. autoclass:: jaqmc.estimator.kinetic.EuclideanKinetic
.. autoclass:: jaqmc.estimator.kinetic.SphericalKinetic
.. autoclass:: jaqmc.estimator.kinetic.LaplacianMode
```

### Angular momentum

```{eval-rst}
.. autoclass:: jaqmc.estimator.angular_momentum.SphericalAngularMomentum
.. autoclass:: jaqmc.estimator.angular_momentum.AngularMomentumLoss
.. autoclass:: jaqmc.estimator.angular_momentum.SphericalAngularMomentumProjection
   :members: finalize_stats
```

### Ewald summation

```{eval-rst}
.. autoclass:: jaqmc.estimator.ewald.EwaldSum
   :members: energy

.. autoclass:: jaqmc.estimator.ewald.EwaldSum2D
   :members: energy
```

### ECP energy

```{eval-rst}
.. autoclass:: jaqmc.estimator.ecp.ECPEnergy

.. autoclass:: jaqmc.estimator.ecp.ECPQuadrature
   :members:
   :undoc-members:

.. autoclass:: jaqmc.estimator.ecp.Quadrature
   :members:

.. autoclass:: jaqmc.estimator.ecp.Octahedron
.. autoclass:: jaqmc.estimator.ecp.Icosahedron
.. autofunction:: jaqmc.estimator.ecp.get_quadrature
```

| `ECPQuadrature` value | Integration points |
|---|---:|
| `tetrahedron_4` | 4 |
| `octahedron_6` | 6 |
| `octahedron_18` | 18 |
| `octahedron_26` | 26 |
| `octahedron_50` | 50 |
| `icosahedron_12` | 12 |
| `icosahedron_32` | 32 |

### PH energy

```{eval-rst}
.. autoclass:: jaqmc.estimator.ph.PHEnergy
```

### Spin

```{eval-rst}
.. autoclass:: jaqmc.estimator.spin.SpinSquared
```

### Determinant balance

```{eval-rst}
.. autoclass:: jaqmc.estimator.det_balance.DeterminantBalance
```

### Overlap

```{eval-rst}
.. autoclass:: jaqmc.estimator.overlap.Overlap
   :members: restore
.. autoclass:: jaqmc.estimator.overlap.ReferenceState
```

### Total energy

```{eval-rst}
.. autoclass:: jaqmc.estimator.total_energy.TotalEnergy
```

### Density

```{eval-rst}
.. autoclass:: jaqmc.estimator.density.CartesianDensity
.. autoclass:: jaqmc.estimator.density.CartesianAxis
   :members:
.. autoclass:: jaqmc.estimator.density.FractionalDensity
.. autoclass:: jaqmc.estimator.density.FractionalAxis
   :members:
.. autoclass:: jaqmc.estimator.density.SphericalDensity
```

### Loss and gradient

```{eval-rst}
.. py:module:: jaqmc.estimator.loss_grad

.. autofunction:: jaqmc.estimator.loss_grad.loss_term
.. autofunction:: jaqmc.estimator.loss_grad.direct_loss_term
.. autoclass:: jaqmc.estimator.loss_grad.LossGrad
   :members:
```
