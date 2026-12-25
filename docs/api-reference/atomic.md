# Atomic data

Reference for JaQMC's shared atomic-system APIs (`Element`, `Atom`,
`AtomicSystemConfig`, orbital helpers, electron initialization, and pretraining
utilities) and the molecule and solid config schemas built on top of them.

## Elements and atoms

JaQMC builds molecule and solid atomic systems from four shared types in
`jaqmc.utils.atomic`:

- {class}`~jaqmc.utils.atomic.elements.Element` stores periodic-table metadata
  such as atomic number and neutral-atom `unpaired_electron` defaults.
- {class}`~jaqmc.utils.atomic.atom.Atom` stores one resolved atom with Cartesian
  coordinates and an effective charge.
- {class}`~jaqmc.utils.atomic.atomic_system.AtomicSystemConfig` combines those
  atoms with shared pseudopotential, charge, and initialization settings.
- {class}`~jaqmc.utils.atomic.atomic_system.AtomInitialization` stores optional
  per-atom hints used only when seeding initial electron positions.

System-specific subclasses ({class}`~jaqmc.app.molecule.config.base.MoleculeConfig`
and {class}`~jaqmc.app.solid.config.base.SolidConfig`, documented in the next
section) add `s_z` and geometry fields to derive `electron_spins`.

For worked examples of `pp`, `total_charge`, `s_z`, and the resulting electron
counts, see the molecule overview (<project:../systems/molecule/index.md>) and
the solid overview (<project:../systems/solid/index.md>).

```{eval-rst}
.. autoclass:: jaqmc.utils.atomic.elements.Element
   :members:

.. autoclass:: jaqmc.utils.atomic.Atom
   :members:

.. autoclass:: jaqmc.utils.atomic.AtomicSystemConfig
   :members:

.. autoclass:: jaqmc.utils.atomic.AtomInitialization
   :members:
```

## System-specific config schemas

Concrete system and atom-entry schemas live in the molecule and solid config
layers on top of {class}`~jaqmc.utils.atomic.atomic_system.AtomicSystemConfig`.
For config keys, defaults, and full workflow usage, see the molecule
configuration reference (<project:../systems/molecule/train.md>) and the solid
configuration reference (<project:../systems/solid/train.md>).

Both {class}`~jaqmc.app.molecule.config.base.MoleculeConfig` and
{class}`~jaqmc.app.solid.config.base.SolidConfig` accept their atom list under
the YAML key `atoms` (stored on `atom_configs`) and expose the resolved
Cartesian {class}`~jaqmc.utils.atomic.atom.Atom` objects via `.atoms`. Use
{class}`~jaqmc.app.molecule.config.base.AtomConfig` for molecules with
Cartesian coordinates in the enclosing system unit, and
{class}`~jaqmc.app.solid.config.base.SolidAtomConfig` for solids with
primitive-cell fractional coordinates alongside
{class}`~jaqmc.app.solid.config.base.LatticeVectors` or
{class}`~jaqmc.app.solid.config.base.LatticeParameters`.

```{eval-rst}
.. autoclass:: jaqmc.app.molecule.config.base.MoleculeConfig
   :members:
   :exclude-members: atom_configs, atoms

.. autoclass:: jaqmc.app.molecule.config.base.AtomConfig
   :members:

.. autoclass:: jaqmc.app.solid.config.base.SolidConfig
   :members:
   :exclude-members: atom_configs, atoms

.. autoclass:: jaqmc.app.solid.config.base.SolidAtomConfig
   :members:

.. autoclass:: jaqmc.app.solid.config.base.LatticeVectors
   :members:

.. autoclass:: jaqmc.app.solid.config.base.LatticeParameters
   :members:
```

## Gaussian-type orbitals

```{eval-rst}
.. autoclass:: jaqmc.utils.atomic.gto.AtomicOrbitalEvaluator
   :members:

.. autoclass:: jaqmc.utils.atomic.gto.PBCAtomicOrbitalEvaluator
   :members:

.. autofunction:: jaqmc.utils.atomic.gto.solid_harmonic
.. autofunction:: jaqmc.utils.atomic.gto.cart2sph
```

## Pseudopotentials

The unified `pp` vocabulary and public helper functions are re-exported from
`jaqmc.utils.atomic`.

```{eval-rst}
.. autodata:: jaqmc.utils.atomic.PP_PH
.. autodata:: jaqmc.utils.atomic.SUPPORTED_PH_ELEMENTS
.. autofunction:: jaqmc.utils.atomic.core_electrons_by_pp
```

## Electron initialization

```{eval-rst}
.. autofunction:: jaqmc.utils.atomic.distribute_spins
.. autofunction:: jaqmc.utils.atomic.initialize_electrons_gaussian
```

## Envelope initialization

```{eval-rst}
.. autofunction:: jaqmc.utils.atomic.envelope.make_atomic_shell_envelope_init
.. autofunction:: jaqmc.utils.atomic.envelope.make_gto_envelope_init
```

## Pretraining

```{eval-rst}
.. autoclass:: jaqmc.utils.atomic.pretrain.OrbitalReference
   :members:

.. autoclass:: jaqmc.utils.atomic.PretrainLossEstimator

.. autofunction:: jaqmc.utils.atomic.pretrain.make_pretrain_log_amplitude
.. autofunction:: jaqmc.utils.atomic.make_pretrain_loss
```

## PySCF helpers

```{eval-rst}
.. autoclass:: jaqmc.utils.atomic.pyscf.PySCFPseudopotentials
   :members:

.. autofunction:: jaqmc.utils.atomic.pyscf.automatic_double_zeta_basis
.. autofunction:: jaqmc.utils.atomic.pyscf.resolve_pyscf_basis
.. autofunction:: jaqmc.utils.atomic.pyscf.translate_pp_to_pyscf
.. autofunction:: jaqmc.utils.atomic.pyscf.occupied_orbital_masks
```
