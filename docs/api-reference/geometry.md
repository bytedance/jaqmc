# Geometry

Distance and displacement functions for open boundary conditions (molecules), periodic boundary conditions (solids and moiré systems), and spherical geometry (quantum Hall). For conceptual background, see <project:../guide/periodic-boundaries.md> and the system guides under <project:../systems/index.md>.

## Open boundary conditions

```{eval-rst}
.. autofunction:: jaqmc.geometry.obc.pair_displacements_within

.. autofunction:: jaqmc.geometry.obc.pair_displacements_between
```

## Periodic boundary conditions

```{eval-rst}
.. autoclass:: jaqmc.geometry.pbc.DistanceType
.. autoclass:: jaqmc.geometry.pbc.SymmetryType

.. autofunction:: jaqmc.geometry.pbc.build_distance_fn
.. autofunction:: jaqmc.geometry.pbc.wrap_positions
.. autofunction:: jaqmc.geometry.pbc.get_symmetry_lat
.. autofunction:: jaqmc.geometry.pbc.get_distance_function
.. autofunction:: jaqmc.geometry.pbc.make_pbc_gaussian_proposal
.. autofunction:: jaqmc.geometry.pbc.scaled_f
.. autofunction:: jaqmc.geometry.pbc.scaled_g
.. autofunction:: jaqmc.geometry.pbc.nu_distance
.. autofunction:: jaqmc.geometry.pbc.tri_distance
```

## Spherical geometry

Coordinate charts, spinor coordinates, Haar rotations, and MCMC proposals on the sphere.

```{eval-rst}
.. autofunction:: jaqmc.geometry.sphere.cartesian_from_spinor
.. autofunction:: jaqmc.geometry.sphere.sample_haar_su2
.. autofunction:: jaqmc.geometry.sphere.sample_haar_so3
.. autofunction:: jaqmc.geometry.sphere.spinor_coordinates_from_angles
.. autofunction:: jaqmc.geometry.sphere.stereographic_coordinates
.. autofunction:: jaqmc.geometry.sphere.spinor_coordinates_from_stereographic
.. autofunction:: jaqmc.geometry.sphere.sphere_proposal
```
