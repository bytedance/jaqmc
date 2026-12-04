# Solids

The `jaqmc solid` command simulates periodic systems (crystals) using periodic
boundary conditions. Most runs start from a YAML definition and a
single `jaqmc solid train` command. JaQMC then follows the same three-stage
workflow used for [molecules](../molecule/index.md):

1. **Mean-field reference** loads a prepared `reference.npz` or generates one
   with PySCF. Quantum ESPRESSO references must be prepared separately (see
   [Orbital reference](#solid-pretrain-reference)). The file supplies both the
   pretraining orbitals and the occupied k-points used by the solid ansatz.
2. **Pretraining** matches the neural wavefunction to those orbitals.
3. **VMC training** performs the main energy optimization.

Energies are reported in Hartree (1 Ha = 27.211 eV = 627.5 kcal/mol). For
background on QMC methods for periodic systems, see [Foulkes et al., Rev. Mod.
Phys. 73, 33 (2001)](https://doi.org/10.1103/RevModPhys.73.33). The neural
network ansatz for solids follows [Li et al., Nat. Commun. 13, 7895
(2022)](https://doi.org/10.1038/s41467-022-35627-1).

## Helpful Background

- <project:../../getting-started/concepts.md> explains the main JaQMC terms used on
  this page, including VMC, walkers, and evaluation.
- <project:../../guide/running-workflows.md> covers the shared workflow mechanics:
  output directories, checkpoints, resuming, branching, and evaluation runs.

## Define the system and train

In the most general form, you define the primitive cell directly in YAML using
the schema shown in the [system configuration reference](#solid-train-system).
This is the most flexible interface and the source of truth for solid systems.

Direct solid YAML uses Bohr by default for lattice data and fractional
coordinates for the primitive-cell atoms. If your source cell is in angstrom,
set `system.unit: angstrom`. JaQMC converts the lattice to Bohr before SCF and
training, while the atoms remain specified as fractional coordinates. The
shortcut modules described later accept their own `unit` field and convert
internally.

For arbitrary solids, the config describes the primitive-cell nuclei and
electronic constraints. JaQMC resolves each atom's effective charge from its
element symbol and optional `system.pp`, then derives the spin-up and
spin-down electron counts from the resolved explicit electron count plus
`system.s_z` (see [Supercell Expansion](#supercell-expansion) when using a
supercell). For a charged primitive cell, set `system.total_charge`, then set
`atoms[*].initialization.local_charge` on the relevant atoms so that the values
sum to `system.total_charge`. Omitted `local_charge` values are zero.

For example, save the following LiH primitive cell in angstrom as
`lih_solid.yml`:

```yaml
system:
  unit: angstrom
  lattice:                    # primitive cell vectors in direct form
    a: [0.0, 2.0, 2.0]
    b: [2.0, 0.0, 2.0]
    c: [2.0, 2.0, 0.0]
  atoms:
    - symbol: Li
      frac_coords: [0.0, 0.0, 0.0]
    - symbol: H
      frac_coords: [0.5, 0.5, 0.5]
  s_z: 0                      # singlet
```

This LiH example is neutral and all-electron, so JaQMC resolves four explicit
electrons in the primitive cell and assigns two spin-up and two spin-down
electrons from `s_z: 0`. When `system.pp` selects a pseudopotential (an ECP or
`"ph"`), it changes the resolved per-atom charges and therefore the derived
explicit electron count automatically.

You can also specify `system.lattice` with cell parameters instead of direct
vectors:

```yaml
system:
  unit: angstrom
  lattice:
    a: 4.0
    b: 4.0
    c: 6.0
    alpha: 90
    beta: 90
    gamma: 120
  atoms:
    - symbol: Li
      frac_coords: [0.0, 0.0, 0.0]
  s_z: 0.5                    # doublet (3 explicit electrons)
```

`LatticeParameters` is the default, so a later YAML file or CLI override can
also adjust individual cell lengths or angles without repeating the remaining
parameters.

Then run training:

```bash
jaqmc solid train --yml lih_solid.yml workflow.save_path=./runs/lih_solid \
  pretrain.run.iterations=5000 train.run.iterations=50000
```

Those iteration counts are production-oriented. For a quick local test, use much
smaller values.

`workflow.save_path` controls where JaQMC writes checkpoints and statistics such
as `train_stats.csv`. CLI overrides take precedence over YAML values, so a
common pattern is to keep the system definition in the file and tune run
settings from the command line. Use `--dry-run` to inspect the fully resolved
config without starting the job.

## System definition shortcuts

Direct YAML definitions are the most flexible option, but they can be verbose
for common crystal families. For example, a rock-salt structure is usually
identified by its species and lattice constant, and a simple chain study often
varies only the bond length. For these cases, JaQMC provides shortcut modules
that generate the underlying configuration for you.

### Rock Salt

For FCC rock-salt structures such as LiH or NaCl, `system.module=rock_salt` is
a shortcut. You provide the species, lattice constant, and optional `s_z`, and
JaQMC builds the primitive cell and derives the electron counts automatically.
It uses all-electron charges by default, and switches to valence charges when
`system.pp` selects an ECP or `"ph"`.

```yaml
system:
  module: rock_salt
  symbol_a: Li
  symbol_b: H
  lattice_constant: 4.0     # in angstrom by default
  unit: angstrom            # or "bohr"
  s_z: 0                    # spin projection per primitive cell
  # supercell: [2, 2, 2]    # Optional diagonal supercell shorthand
```

Save as `rock_salt.yml`, then run:

```bash
jaqmc solid train --yml rock_salt.yml workflow.save_path=./runs/rock_salt
```

### Two-Atom Chain

For simple one-dimensional test systems, `system.module=two_atom_chain` is a
shortcut. You provide the element, bond length, and optional `s_z`. JaQMC
builds a primitive cell with two atoms along the chain direction and derives
the resulting spin counts.

```yaml
system:
  module: two_atom_chain
  symbol: H                  # Atomic symbol (both atoms are the same element)
  bond_length: 1.8           # Distance between atoms along the chain
  unit: bohr                 # or "angstrom"
  s_z: 0                     # spin projection per primitive cell
  # supercell: 4             # Optional repetition along the chain direction
```

Save as `two_atom_chain.yml`, then run:

```bash
jaqmc solid train --yml two_atom_chain.yml workflow.save_path=./runs/two_atom_chain
```

`unit` applies to `bond_length` only. The optional `vacuum_separation` field is
always interpreted in Bohr because it sets the explicit transverse lattice
constants.

(solid-ecps)=
## Pseudopotentials

Solids use the same unified `system.pp` key as molecules and accept both
semi-local ECP names (such as `ccecp`) and the local Pseudo-Hamiltonian family
(`"ph"`):

```yaml
system:
  pp:
    Li: ccecp
```

With a pseudopotential enabled, JaQMC derives the explicit electron count from
the valence system rather than the all-electron atoms, following the charge
resolution rule above. `system.s_z` applies to the explicit electrons, and
charged primitive cells follow the `total_charge` and `local_charge` rule
above.

See <project:#molecule-pseudopotentials> for the broader pseudopotential setup
guidance.

(solid-pretrain-reference)=
## Orbital reference

When no `reference=` path is given, `jaqmc solid train` and
`jaqmc solid evaluate` reuse a reference from a run directory or generate one
with PySCF. Automatic generation covers all-electron, `ccecp`, and PH systems.
For non-default bases, other ECP families, or Quantum ESPRESSO
(`solver.module=qe`), prepare a reusable `reference.npz` and pass it through
`reference=`. The complete workflow is described in <project:reference.md>.

## Supercell Expansion

The `supercell_matrix` field expands the primitive cell into a larger
simulation cell: $\mathbf{A}_\text{super} = S \cdot \mathbf{A}_\text{prim}$,
where $S$ is a $3 \times 3$ integer matrix. The number of primitive cells in
the supercell is $\text{scale} = |\det(S)|$, and quantities such as atoms,
electrons, net charge, spin projection, and k-points scale accordingly.

For example, adding `supercell_matrix: [[2,0,0],[0,2,0],[0,0,2]]` to the LiH
crystal above creates a $2 \times 2 \times 2$ supercell with 8 primitive cells
and 8 times the electrons. Diagonal matrices expand along each lattice
direction independently, while non-diagonal matrices allow more general
transformations, such as converting an FCC primitive cell to a conventional
cubic cell.

Because `system.s_z` is defined per primitive cell, the supercell spin
projection is $\text{scale} \cdot s_z$, and JaQMC validates spin counts across
the full supercell ($2 \cdot \text{scale} \cdot s_z$ must be an integer with
the same parity as the supercell electron count). An odd-electron primitive
cell (such as BCC Li or a one-atom H cell) can therefore be simulated
unpolarized with `s_z: 0` whenever $\text{scale}$ is even. To target a
specific supercell spin projection, divide it by $\text{scale}$:
floating-point fields accept unquoted rational fractions directly in YAML and
CLI overrides (for example, `s_z: 1/6` or `system.s_z=1/6` for one unpaired
electron in a 3-cell supercell). When preparing a Quantum ESPRESSO reference
for a supercell with fractional spin counts per primitive cell, enable
[smearing](reference.md#smearing-and-metallic-references).

Larger supercells reduce finite-size errors but increase computational cost,
because wavefunction evaluation scales cubically with electron count. For
production runs, start with the primitive cell and increase the supercell size
until the energy per electron converges. [Twist averaging](#twisted-boundary-conditions)
is another technique for reducing finite-size
errors without increasing the supercell.

The shortcut modules (`rock_salt`, `two_atom_chain`) accept a simplified
`supercell` shorthand, as shown in the YAML examples above.

## Evaluate a trained model

After training finishes, run evaluation to freeze the parameters and collect
samples for the final observables:

```bash
jaqmc solid evaluate --yml lih_solid.yml \
  workflow.save_path=./runs/lih_solid/eval \
  workflow.source_path=./runs/lih_solid
```

That command reuses `workflow.source_path/reference.npz`. If training used
an explicit `reference=` path, evaluation requires the same path.

To run multiple evaluations with different settings, use a different
`save_path` for each.

:::{note}
The total energy in solid simulations is complex-valued because the wavefunction
uses complex [Bloch phases](#bloch-phases-in-the-wavefunction). The reported
`total_energy` is the complex mean of the local energy; its real part, reported
as `total_energy_real`, is the variational energy, and the imaginary part is a
finite-sampling artifact whose expectation value vanishes.
:::

## Production Settings

The default training configuration uses 2,000 pretraining iterations and 200,000
training iterations so that a bare `jaqmc solid train ...` command is closer
to a real calculation than a smoke test. If that budget fits your cell size and
hardware, you can usually keep the defaults. Primitive cells and toy systems
may converge earlier, while larger supercells may need more steps.
See <project:../../guide/running-workflows.md> for the shared workflow mechanics.

When you do tune a run, start with the optimization budget, walker count, and
supercell size.

Adjust {cfgkey}`pretrain.run.iterations <systems-solid-train-cfg-pretrain-run-iterations>`
and {cfgkey}`train.run.iterations <systems-solid-train-cfg-train-run-iterations>`
based on how long the energy takes to settle. Primitive-cell smoke tests can use
much shorter runs, while larger supercells usually need longer optimization and
more careful convergence checks.

For walkers,
{cfgkey}`workflow.batch_size <systems-solid-train-cfg-workflow-batch-size>`
controls the variance of each VMC step, not the system size itself. In
practice, the default of 4,096 is usually enough for production runs, and it is
a good place to start even for larger cells. Do not increase it just because you are using more
GPUs. See <project:../../guide/sampling.md> for walker count and MCMC tuning,
and [Multi-Device](../../guide/multi-device.md) for how walkers are distributed
across GPUs.

For authoritative key definitions and effective defaults, see the
[training configuration](train.md) and use `--dry-run`
to inspect the fully resolved config for your run. For checkpointing and
resuming longer jobs, see <project:../../guide/running-workflows.md>.

:::{admonition} Checking convergence
:class: tip

Plot `total_energy_real` from `train_stats.csv` over training steps. For solids,
convergence is typically slower and noisier than for molecules. For final
energy estimates, always run an evaluation, because training energies are
biased while the parameters are still changing.
:::

:::{admonition} Multi-GPU and mixed-precision training
:class: tip

Solid simulations benefit significantly from multi-GPU parallelism and reduced-precision evaluation. See <project:/guide/multi-device.md> and <project:/guide/mixed-precision.md>.
:::

## Where To Go Next

- **Periodic boundary conditions**: [Distance functions, Bloch phases, and twisted boundary conditions](../../guide/periodic-boundaries.md)
  explains the solid-specific concepts behind PBC runs.
- **Orbital references**: <project:reference.md> explains how to prepare and
  convert reference orbitals, including PySCF and Quantum ESPRESSO solver options.
- **Configuration reference**: <project:train.md> and <project:eval.md> list the resolved
  workflow defaults and every supported key.
- **Training diagnostics**: <project:../../guide/training-stats.md>
  shows how to interpret `train_stats.csv` and judge noisy solid convergence.
- **Estimator physics**: <project:../../guide/estimators/index.md>
  covers periodic Coulomb terms such as Ewald summation.
- **Optimizer choices**: <project:../../guide/optimizers/index.md> explains the
  available training optimizers and their tradeoffs.
- **Troubleshooting**: <project:../../guide/troubleshooting.md> covers
  common failures such as unstable optimization, NaNs, and recovery steps.
- **Open-boundary systems**: <project:../molecule/index.md> is the matching entry
  point for atoms and molecules without periodic boundary conditions.

```{toctree}
:hidden:

Training <train.md>
Evaluation <eval.md>
Reference orbitals <reference.md>
```
