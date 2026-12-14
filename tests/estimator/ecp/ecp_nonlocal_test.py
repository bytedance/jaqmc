# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Tests for ECP nonlocal integral Legendre polynomial indexing.

For a constant wavefunction (psi(r')/psi(r) = 1 everywhere), Legendre
polynomial orthogonality gives exact analytical results:

    integral P_0 dOmega = 4*pi    (P_0 = 1)
    integral P_l dOmega = 0       for all l > 0

This means only the l=0 (s-wave) semi-local channel should contribute
to the nonlocal energy. In PySCF's ECP format, the s-wave semi-local
coefficient is at index 1 (index 0 is local). A previous off-by-one bug
used P_1 instead of P_0 for this channel, zeroing out the contribution.
"""

import jax
import numpy as np
import pytest
from jax import numpy as jnp
from scipy.special import eval_legendre

from jaqmc.app.molecule.data import MoleculeData
from jaqmc.estimator.base import EstimatorStats
from jaqmc.estimator.ecp.estimator import ECPEnergy
from jaqmc.estimator.ecp.nonlocal_integral import (
    legendre_polynomials,
    make_nonlocal_integral,
)
from jaqmc.estimator.ecp.quadrature import (
    ECPQuadrature,
    Icosahedron,
    Octahedron,
    Tetrahedron,
)
from jaqmc.utils.config import parse_config


def _constant_wf(flat_electrons):
    # Constant wavefunction: psi = 1 everywhere.
    return jnp.array(1.0), jnp.array(0.0)


def _evaluate_single_ecp(est: ECPEnergy, data: MoleculeData) -> jnp.ndarray:
    """Initialize and evaluate one walker, waiting for observable callbacks."""
    est.init(data, jax.random.key(0))
    energy = jax.jit(
        lambda: est.evaluate_single_walker(
            {}, data, EstimatorStats(), None, jax.random.key(9)
        )[0]["energy:ecp"]
    )()
    jax.block_until_ready(energy)
    jax.effects_barrier()
    return energy


def test_nonlocal_integral_legendre_indexing():
    """Only the l=0 (P_0) channel should contribute for a constant wf.

    With ecp_values = [0, V_s, 0, 0] (only s-wave nonzero), the nonlocal
    energy should equal V_s * (2*0+1)/(4pi) * integral(P_0 * 1) = V_s.

    If P_l indexing is off by one, the code would use P_1 (which integrates
    to 0) instead of P_0, giving zero nonlocal energy.
    """
    key = jax.random.key(42)
    electrons = jnp.array([[1.0, 0.0, 0.0]])
    atom = jnp.array([0.0, 0.0, 0.0])

    # atom_positions: nearest atom image for each electron
    atom_positions = atom[None, None, :]  # (1, 1, 3)

    v_s = 2.5
    # num_channels=4: indices [local, s-wave, p-wave, d-wave]
    # Only s-wave (index 1) is nonzero
    ecp_values = jnp.array([[[0.0, v_s, 0.0, 0.0]]])
    num_channels = 4
    quadrature = Octahedron(26)

    nonlocal_integral = make_nonlocal_integral(num_channels, quadrature)
    integrals = jax.jit(nonlocal_integral, static_argnums=0)(
        _constant_wf, electrons, atom_positions, key
    )
    energy = jnp.sum(integrals * ecp_values[..., 1:])

    # (2*0+1)/(4pi) * integral(P_0 * 1, dOmega) = 1/(4pi) * 4pi = 1
    # So nonlocal energy = V_s * 1 = V_s
    np.testing.assert_allclose(float(energy), v_s, atol=1e-5)


def test_higher_channels_zero_for_constant_wf():
    """P-wave and d-wave channels should not contribute for a constant wf.

    With ecp_values = [0, 0, V_p, 0], the nonlocal energy should be zero
    because integral(P_1 * 1, dOmega) = 0 by orthogonality.
    """
    key = jax.random.key(99)
    electrons = jnp.array([[1.0, 0.0, 0.0]])
    atom = jnp.array([0.0, 0.0, 0.0])

    # atom_positions: nearest atom image for each electron
    atom_positions = atom[None, None, :]  # (1, 1, 3)

    # Only p-wave (index 2) is nonzero
    ecp_values = jnp.array([[[0.0, 0.0, 5.0, 0.0]]])
    num_channels = 4
    quadrature = Octahedron(26)

    nonlocal_integral = make_nonlocal_integral(num_channels, quadrature)
    integrals = jax.jit(nonlocal_integral, static_argnums=0)(
        _constant_wf, electrons, atom_positions, key
    )
    energy = jnp.sum(integrals * ecp_values[..., 1:])

    np.testing.assert_allclose(float(energy), 0.0, atol=1e-5)


def test_inactive_coincident_core_preserves_integral_derivatives():
    """Masking a coincident core gives the same tangents as requesting one pair."""
    integral = make_nonlocal_integral(3, Octahedron(6), tile_size=8)
    electrons = jnp.zeros((1, 3))
    key = jax.random.key(4)

    def phase_wf(x):
        return jnp.array(1.0), -jnp.sum(x**2)

    def energy(r, **pairs):
        atoms = jnp.zeros((1, 2, 3)).at[0, 0, 0].set(r - 1).at[0, 1, 0].set(r)
        return integral(phase_wf, electrons, atoms, key, **pairs).sum()

    def masked(r):
        return energy(r, active_pair_mask=jnp.array([[False, True]]))

    def requested(r):
        return energy(r, pair_indices=jnp.array([1]))

    radius = jnp.array(1.0)
    expected = jax.grad(requested)(radius)
    np.testing.assert_allclose(jax.grad(masked)(radius), expected, atol=1e-6)
    _, tangent = jax.jit(lambda r: jax.jvp(masked, (r,), (jnp.ones_like(r),)))(radius)
    np.testing.assert_allclose(tangent, expected, atol=1e-6)


def test_nonlocal_integral_linear_wavefunction_oracle():
    r"""A linear wavefunction locks the P0/P1 signs and ``2l+1`` factors.

    For an electron at :math:`R\hat z` and
    :math:`\psi(\mathbf r)=1+c z`, spherical integration gives

    .. math::

        W_0 = \frac{1}{1+cR}, \qquad
        W_1 = \frac{cR}{1+cR}, \qquad
        W_2 = 0.
    """
    radius = 0.7
    coefficient = 0.4
    electrons = jnp.array([[0.0, 0.0, radius]])
    atom_positions = jnp.zeros((1, 1, 3))

    def linear_wf(displaced_electrons):
        value = 1.0 + coefficient * displaced_electrons[0, 2]
        return jnp.array(1.0), jnp.log(value)

    integral = make_nonlocal_integral(4, Octahedron(6))
    actual = jax.jit(integral, static_argnums=0)(
        linear_wf,
        electrons,
        atom_positions,
        jax.random.key(123),
    )[0, 0]
    denominator = 1.0 + coefficient * radius
    expected = jnp.array([1.0 / denominator, coefficient * radius / denominator, 0.0])
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("complex_reference", [False, True])
def test_periodic_bloch_phase_matches_unwrapped_complex_oracle(complex_reference):
    """PBC wrapping plus Bloch phase reproduces the unwrapped complex ratio."""
    lattice = jnp.eye(3)
    twist = jnp.array([0.25, 0.125, 0.0])
    wavevector = 2 * jnp.pi * twist
    electrons = jnp.array([[0.15, 0.55, 0.5]])
    # The nearest image is outside the primary cell, so several quadrature
    # proposals cross the boundary and exercise the phase correction.
    atom_positions = jnp.array([[[-0.05, 0.5, 0.5]]])

    def plane_wave(electron_positions):
        value = jnp.exp(1j * jnp.dot(electron_positions[0], wavevector))
        return value, jnp.array(0.0)

    def periodic_wf(electron_positions):
        if complex_reference:
            return plane_wave(electron_positions)
        return jnp.array(1.0), jnp.array(0.0)

    def extended_wf(electron_positions):
        if complex_reference:
            return plane_wave(electron_positions)
        phase = jnp.exp(1j * jnp.dot(jnp.floor(electron_positions[0]), wavevector))
        return phase, jnp.array(0.0)

    quadrature = Icosahedron(32)
    key = jax.random.key(91)

    @jax.jit
    def run():
        unwrapped = make_nonlocal_integral(4, quadrature)(
            extended_wf, electrons, atom_positions, key
        )
        periodic = make_nonlocal_integral(4, quadrature, lattice=lattice, twist=twist)(
            periodic_wf, electrons, atom_positions, key
        )
        return periodic, unwrapped

    periodic, unwrapped = run()
    np.testing.assert_allclose(periodic, unwrapped, atol=2e-6, rtol=2e-6)
    assert jnp.iscomplexobj(periodic)


@pytest.mark.x64_modes
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("pair_subset", [None, [3, 0, 4, 2]])
@pytest.mark.parametrize("tile_size", [5, 48])
def test_mixed_rules_match_separate_integrals(periodic, pair_subset, tile_size):
    """Packing preserves pair identity, rotations, channels and Bloch phases."""
    electrons = jnp.array(
        [[0.15, 0.55, 0.5], [0.8, 0.2, 0.4], [0.4, 0.7, 0.8]], dtype=jnp.float32
    )
    atom_positions = jnp.broadcast_to(
        jnp.array([[-0.05, 0.5, 0.5], [0.6, 0.3, 0.2]], dtype=jnp.float32), (3, 2, 3)
    )
    rules = (Tetrahedron(4), Icosahedron(12))
    rule_indices = jnp.array([[0, 1], [1, 0], [0, 0]])
    active = jnp.array([[True, True], [False, True], [True, False]])
    lattice = jnp.eye(3) if periodic else None
    twist = jnp.array([0.25, 0.125, 0.0]) if periodic else None
    key = jax.random.key(37)

    def phase_wf(x):
        return jnp.array(1.0), -0.3 * jnp.sum(x**2)

    pair_indices = (
        None if pair_subset is None else jnp.array(pair_subset, dtype=jnp.int32)
    )

    @jax.jit
    def compute_expected():
        total = jnp.zeros(
            (3, 2, 3),
            dtype=jnp.complex128
            if periodic and jax.config.read("jax_enable_x64")
            else jnp.complex64
            if periodic
            else rules[0].pts.dtype,
        )
        for i, rule in enumerate(rules):
            values = make_nonlocal_integral(4, rule, lattice, twist)(
                phase_wf, electrons, atom_positions, key
            )
            total += jnp.where(((rule_indices == i) & active)[..., None], values, 0)
        return total if pair_indices is None else total.reshape(-1, 3)[pair_indices]

    expected = compute_expected()

    with jax.debug_key_reuse(True):
        actual = jax.jit(
            make_nonlocal_integral(4, rules, lattice, twist, tile_size=tile_size),
            static_argnums=0,
        )(
            phase_wf,
            electrons,
            atom_positions,
            jax.random.key(37),
            pair_indices=pair_indices,
            quadrature_indices=rule_indices,
            active_pair_mask=active,
        )
    np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=3e-6)


@pytest.mark.parametrize("chunk_size", [None, 2])
@pytest.mark.parametrize("select_pairs", [False, True])
@pytest.mark.parametrize("tile_size", [20, 24])
def test_tiled_calls_follow_chunk_max_and_skip_empty_chunks(
    chunk_size, select_pairs, tile_size
):
    """Count runtime WF slots, including inactive walkers and the reference."""
    from jaqmc.utils.chunked_vmap import chunked_vmap

    calls = []

    def phase_wf(x):
        jax.debug.callback(lambda value: calls.append(float(value)), x[0, 0])
        return jnp.array(1.0), -0.2 * jnp.sum(x**2)

    electrons = jnp.ones((5, 6, 3)) * 0.4
    atoms = jnp.broadcast_to(jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), (6, 2, 3))
    rules = jnp.broadcast_to(jnp.array([0, 1]), (6, 2))
    # Active counts per walker: 0, 96, 64, 0, 0.
    active = jnp.zeros((5, 6, 2), dtype=bool).at[1].set(True).at[2, :4].set(True)
    integral = make_nonlocal_integral(
        4,
        (Tetrahedron(4), Icosahedron(12)),
        max_points_per_electron=16,
        tile_size=tile_size,
    )

    def single(x, mask):
        return integral(
            phase_wf,
            x,
            atoms,
            jax.random.key(3),
            pair_indices=jnp.array([1, 0]) if select_pairs else None,
            quadrature_indices=rules,
            active_pair_mask=mask,
        )

    values = jax.jit(chunked_vmap(single, chunk_size=chunk_size))(electrons, active)
    jax.block_until_ready(values)
    jax.effects_barrier()
    if select_pairs:
        # Selected active counts: 0, 16, 16, 0, 0.
        displaced_slots = (5 if chunk_size is None else 4) * tile_size
    else:
        # The maximum walker consumes the full 96-point capacity, including
        # the 16-point tail at width 20. The 64-point walker needs no tail.
        displaced_slots = 480 if chunk_size is None else 352 if tile_size == 20 else 336
    observed_slots = len(calls) - 5
    assert observed_slots == displaced_slots
    assert observed_slots < 5 * 6 * 2 * 12
    np.testing.assert_array_equal(np.asarray(values)[[0, 3, 4]], 0)


def test_wavefunction_receives_the_existing_rotated_grid():
    """Preserve grid coordinates: roundoff can be amplified by a sensitive WF."""
    electrons = jnp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    original = np.asarray(electrons)
    received: list[list[list[float]]] = [[], []]

    def capture(x):
        changed = np.flatnonzero(np.any(x != original, axis=1))
        if changed.size:
            assert changed.size == 1
            received[changed[0]].append(x[changed[0]].tolist())

    def phase_wf(x):
        jax.debug.callback(capture, x)
        return jnp.array(1.0), jnp.array(0.0)

    quad = Icosahedron(12)
    key = jax.random.key(37)
    expected = jax.jit(quad.sample_rotated_points, static_argnums=0)(2, key)
    result = jax.jit(make_nonlocal_integral(3, quad), static_argnums=0)(
        phase_wf, electrons, jnp.zeros((2, 1, 3)), key
    )
    jax.block_until_ready(result)
    jax.effects_barrier()
    for e in range(2):
        assert len(received[e]) == 12
        np.testing.assert_array_equal(
            sorted(received[e]), sorted(np.asarray(expected[e]).tolist())
        )


def test_ecp_wavefunction_precision_percentile_ranges():
    """ECPEnergy partitions (electron, core) pairs by descending |V_l(r)|."""
    mock_ecp = {"X": [2, [[-1, [[], [], [[1.0, 0.0]]]], [0, [[], [], [[1.0, 4.0]]]]]]}
    electrons = jnp.array(
        [[0.5, 0.0, 0.0], [1.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.0, 0.0, 0.0]]
    )
    data = MoleculeData(
        electrons=electrons, atoms=jnp.zeros((1, 3)), charges=jnp.array([2.0])
    )

    def phase_logpsi(params, data, *, precision: str | None = None):
        del params
        scale = 1.0 if precision == "fp16_mixed" else 0.0
        return jnp.array(1.0), jnp.where(
            jnp.any(data.electrons != electrons), scale, 0.0
        )

    ecp = parse_config(
        ECPEnergy,
        {},
        [
            "max_core=1",
            "wavefunction_precision.default=[0.0, 0.25]",
            "wavefunction_precision.standard=[0.25, 0.5]",
            "wavefunction_precision.fp16_mixed=[0.5, 0.75]",
        ],
    )
    ecp.ecp_coefficients = mock_ecp
    ecp.atom_symbols = ["X"]
    ecp.phase_logpsi = phase_logpsi
    energy = _evaluate_single_ecp(ecp, data)
    expected = (
        4.0 * np.exp(-(0.5**2))
        + 4.0 * np.exp(-(1.0**2))
        + 4.0 * np.exp(-(1.5**2)) * np.e
    )
    np.testing.assert_allclose(float(energy), expected, atol=1e-5)


@pytest.mark.parametrize(
    "bad_spec",
    [
        {"standard": (0.0, 0.6), "fp16_mixed": (0.5, 1.0)},
        {"standard": (-0.1, 0.5)},
        {"standard": (0.5, 0.5)},
        {"standard": (0.2, 1.1)},
        {},
    ],
)
def test_ecp_wavefunction_precision_rejects_invalid_ranges(bad_spec):
    """ECPEnergy rejects empty, out-of-bounds, degenerate, or overlapping ranges."""
    with pytest.raises(ValueError):
        ECPEnergy(
            wavefunction_precision=bad_spec,
            ecp_coefficients={"X": [2, [[-1, [[], [], [[1.0, 0.0]]]]]]},
            atom_symbols=["X"],
            phase_logpsi=lambda p, d, *, precision=None: (
                jnp.array(1.0),
                jnp.array(0.0),
            ),
        )


@pytest.mark.x64_modes
def test_radial_cancellation_preserves_coordinate_jvp():
    """A zero radial energy at one radius can have a nonzero derivative."""
    data = MoleculeData(
        electrons=jnp.array([[1.0, 0.0, 0.0]]),
        atoms=jnp.zeros((1, 3)),
        charges=jnp.ones(1),
    )

    def phase_wf(params, data, *, precision=None):
        return jnp.array(1.0), jnp.array(0.0)

    # The s-channel potential is exp(-r**2) * (1 / r - 1).
    est = ECPEnergy(
        phase_logpsi=phase_wf,
        atom_symbols=["Li"],
        ecp_coefficients={
            "Li": [
                2,
                [(-1, [[], [], [[0.0, 0.0]]]), (0, [[], [[1.0, 1.0]], [[1.0, -1.0]]])],
            ]
        },
    )
    est.init(data, jax.random.key(0))
    key = jax.random.key(4)

    def energy(r):
        walker = data.merge({"electrons": data.electrons.at[0, 0].set(r)})
        stats, _ = est.evaluate_single_walker({}, walker, EstimatorStats(), None, key)
        return stats["energy:ecp"]

    radius = jnp.array(1.0)
    value, tangent = jax.jit(lambda r: jax.jvp(energy, (r,), (jnp.ones_like(r),)))(
        radius
    )
    np.testing.assert_allclose(value, 0.0, atol=1e-6)
    np.testing.assert_allclose(tangent, -np.exp(-1.0), atol=1e-6)


def test_local_only_rules_do_not_add_wavefunction_work() -> None:
    """A local-only element's rule cannot inflate displaced WF work."""
    from pyscf import gto

    from jaqmc.array_types import Params

    symbols = ["Li", "H"]
    coefficients = {s: gto.basis.load_ecp("ccecp", s) for s in symbols}
    assert [channel for channel, _ in coefficients["H"][1]] == [-1]
    data = MoleculeData(
        electrons=jnp.array([[0.4, 0.2, 0.3], [0.9, 0.2, 0.3]]),
        atoms=jnp.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
        charges=jnp.ones(2),
    )
    energies = []
    four_points = ECPQuadrature.tetrahedron_4
    calls: list[float] = []

    def phase_logpsi(
        params: Params, data: MoleculeData, *, precision: str | None = None
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        jax.debug.callback(lambda x: calls.append(float(x)), data.electrons[0, 0])
        return jnp.array(1.0), -jnp.sum(jnp.array([0.1, 0.2, 0.3]) * data.electrons**2)

    for spec in (
        four_points,
        {"Li": four_points},
        {"Li": four_points, "H": ECPQuadrature.octahedron_50},
    ):
        calls.clear()

        est = ECPEnergy(
            phase_logpsi=phase_logpsi,
            ecp_coefficients=coefficients,
            atom_symbols=symbols,
            quadrature_id=spec,
        )
        energy = _evaluate_single_ecp(est, data)
        # One nonlocal core per electron, four points, plus one reference.
        assert len(calls) == 4 * data.electrons.shape[0] + 1
        energies.append(float(energy))
    np.testing.assert_allclose(energies, energies[0], rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize(
    ("rule_elements", "error"),
    [
        ([], "missing rules for nonlocal ECP elements: Li"),
        (["Li", "H"], "without ECP in this system: H"),
        (["Li", "C"], "without ECP in this system: C"),
    ],
)
def test_element_rules_validate_system_elements(
    rule_elements: list[str], error: str
) -> None:
    """Mappings cover present nonlocal elements and exclude unused rules."""
    from pyscf import gto

    data = MoleculeData(
        electrons=jnp.array([[0.2, 0.0, 0.0]]),
        atoms=jnp.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        charges=jnp.ones(2),
    )
    est = ECPEnergy(
        atom_symbols=["Li", "H"],
        ecp_coefficients={s: gto.basis.load_ecp("ccecp", s) for s in ("Li", "C")},
        quadrature_id=dict.fromkeys(rule_elements, ECPQuadrature.tetrahedron_4),
    )
    with pytest.raises(ValueError, match=error):
        est.init(data, jax.random.key(0))


@pytest.mark.parametrize(
    ("symbols", "max_core", "precision", "expected_energy", "expected_calls"),
    [
        (["H", "Li"], 0, None, 7.0, 0),
        (["H", "Li"], 0, {"default": (0.0, 1.0)}, 7.0, 0),
        (["H", "Li"], 1, None, 10.0, 5),
        (["H", "Li"], 1, {"default": (0.0, 1.0)}, 10.0, 5),
        (["H", "Li"], 2, None, 10.0, 5),
        (["H", "Li"], 2, {"default": (0.0, 0.5)}, 7.0, 0),
        (["H"], 2, None, 5.0, 0),
        (["H"], 2, {"default": (0.0, 1.0)}, 5.0, 0),
    ],
)
def test_local_only_ecp_does_not_consume_nonlocal_slots(
    symbols: list[str],
    max_core: int,
    precision: str | dict[str, tuple[float, float]] | None,
    expected_energy: float,
    expected_calls: int,
) -> None:
    """Local terms include all cores; selection and tiers use only nonlocal cores."""
    from jaqmc.array_types import Params

    coefficients = {
        "H": [0, [(-1, [[], [], [[0.0, 5.0]]])]],
        "Li": [2, [(-1, [[], [], [[0.0, 2.0]]]), (0, [[], [], [[0.0, 3.0]]])]],
    }
    calls: list[float] = []

    def phase_logpsi(
        params: Params, data: MoleculeData, *, precision: str | None = None
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        jax.debug.callback(lambda x: calls.append(float(x)), data.electrons[0, 0])
        return jnp.array(1.0), jnp.array(0.0)

    data = MoleculeData(
        electrons=jnp.array([[0.2, 0.0, 0.0]]),
        atoms=jnp.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])[: len(symbols)],
        charges=jnp.ones(len(symbols)),
    )
    est = ECPEnergy(
        phase_logpsi=phase_logpsi,
        ecp_coefficients={s: coefficients[s] for s in symbols},
        atom_symbols=symbols,
        max_core=max_core,
        quadrature_id={"Li": ECPQuadrature.tetrahedron_4} if "Li" in symbols else {},
        wavefunction_precision=precision,
    )
    energy = _evaluate_single_ecp(est, data)
    np.testing.assert_allclose(energy, expected_energy, rtol=2e-6, atol=2e-6)
    assert len(calls) == expected_calls


@pytest.mark.parametrize("periodic", [False, True])
def test_element_rules_select_nearest_nonlocal_cores(periodic):
    """Nearest Fe/C and C/C pairs have analytic energies and distinct grid sizes."""
    calls = []

    def phase_wf(params, data, *, precision=None):
        jax.debug.callback(lambda x: calls.append(float(x)), data.electrons[0, 0])
        return jnp.array(1.0), jnp.array(0.0)

    data = MoleculeData(
        electrons=jnp.array([[0.4, 0.2, 0.3], [1.8, 2.8, 0.2]]),
        atoms=jnp.array(
            [[0.3, 0.2, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0]]
        ),
        charges=jnp.ones(4),
    )
    est = ECPEnergy(
        phase_logpsi=phase_wf,
        atom_symbols=["H", "Fe", "C", "C"],
        ecp_coefficients={
            "H": [0, [(-1, [[], [], [[0.0, 3.0]]])]],
            "Fe": [0, [(-1, [[], [], [[0.0, 1.0]]]), (0, [[], [], [[0.0, 3.0]]])]],
            "C": [0, [(-1, [[], [], [[0.0, 2.0]]]), (0, [[], [], [[0.0, 5.0]]])]],
        },
        quadrature_id={
            "Fe": ECPQuadrature.icosahedron_12,
            "C": ECPQuadrature.tetrahedron_4,
        },
        lattice=8 * jnp.eye(3) if periodic else None,
    )
    energy = _evaluate_single_ecp(est, data)
    # Local energy includes H and all three nonlocal cores for both electrons.
    np.testing.assert_allclose(
        energy, 2 * (3 + 1 + 2 + 2) + (3 + 5) + (5 + 5), rtol=2e-6, atol=2e-6
    )
    assert len(calls) == 1 + (12 + 4) + (4 + 4)


@pytest.mark.parametrize(
    "precision",
    [None, "fp16_mixed", {"default": (0.0, 0.5), "fp16_mixed": (0.5, 0.75)}],
)
def test_element_rules_sharded_matches_single_walker(precision):
    """Batching and sharding preserve single-walker results with matching RNGs."""
    from jaqmc.data import BatchedData
    from jaqmc.utils import parallel_jax

    atoms = jnp.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    symbols = ["Fe", "C", "C"]
    local = {"Fe": 1.5, "C": 0.7}
    nonlocal_coef = {"Fe": 2.1, "C": 1.3}
    coefficients = {
        s: [
            0,
            [
                (-1, [[], [], [[0.3, local[s]]]]),
                (0, [[], [], [[0.7, nonlocal_coef[s]]]]),
            ],
        ]
        for s in local
    }
    x = jnp.array(
        [
            [[0.4, 0.2, 0.3], [1.7, 0.3, 0.2]],
            [[0.2, 2.5, 0.1], [0.5, 1.8, 0.3]],
            [[1.8, 0.1, 0.2], [0.1, 2.8, 0.2]],
        ]
    )
    x = jnp.tile(x, (jax.device_count(), 1, 1))
    data = MoleculeData(electrons=x[0], atoms=atoms, charges=jnp.ones(3))
    decay = jnp.array([0.2, 0.3, 0.4])

    def phase_wf(params, data, *, precision=None):
        scale = 1.3 if precision == "fp16_mixed" else 1.0
        return jnp.array(1.0), -scale * jnp.sum(decay * data.electrons**2)

    est = ECPEnergy(
        phase_logpsi=phase_wf,
        atom_symbols=symbols,
        ecp_coefficients=coefficients,
        quadrature_id={
            "C": ECPQuadrature.tetrahedron_4,
            "Fe": ECPQuadrature.icosahedron_12,
        },
        vmap_chunk_size=2,
        wavefunction_precision=precision,
    )
    est.init(data, jax.random.key(0))

    def evaluate(x):
        return est.evaluate_batch(
            {},
            BatchedData(data.merge({"electrons": x}), ["electrons"]),
            EstimatorStats(),
            None,
            jax.random.key(9),
        )[0].local["energy:ecp"]

    x = jax.device_put(x, parallel_jax.make_sharding(parallel_jax.DATA_PARTITION))
    actual = parallel_jax.jit_sharded(
        evaluate,
        in_specs=(parallel_jax.DATA_PARTITION,),
        out_specs=parallel_jax.DATA_PARTITION,
        check_vma=True,
    )(x)
    keys = list(jax.random.split(jax.random.key(9), 3)) * jax.device_count()
    single = jax.jit(
        lambda walker, key: est.evaluate_single_walker(
            {}, data.merge({"electrons": walker}), EstimatorStats(), None, key
        )[0]["energy:ecp"]
    )
    expected = jnp.stack(
        [single(walker, key) for walker, key in zip(np.asarray(x), keys, strict=True)]
    )
    np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=3e-6)


def test_empty_pair_subset_skips_wavefunction() -> None:
    """An empty request has the requested shape and never evaluates the WF."""

    def unused_wf(x: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        raise AssertionError("empty pair subset evaluated the wavefunction")

    integral = make_nonlocal_integral(4, Tetrahedron(4))
    result = jax.jit(integral, static_argnums=0)(
        unused_wf,
        jnp.ones((2, 3)),
        jnp.zeros((2, 1, 3)),
        jax.random.key(0),
        pair_indices=jnp.array([], dtype=jnp.int32),
    )
    assert result.shape == (0, 3)


def test_mixed_rule_default_tiles_respect_static_capacity() -> None:
    """A short final tile cannot turn 32 active mixed-rule points into 48 slots."""
    from jaqmc.array_types import Params

    calls: list[float] = []

    def phase_logpsi(
        params: Params, data: MoleculeData, *, precision: str | None = None
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        jax.debug.callback(lambda x: calls.append(float(x)), data.electrons[0, 0])
        return jnp.array(1.0), jnp.array(0.0)

    data = MoleculeData(
        electrons=jnp.array([[0.4, 0.2, 0.3], [1.6, 0.3, 0.2]]),
        atoms=jnp.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        charges=jnp.ones(2),
    )
    est = ECPEnergy(
        phase_logpsi=phase_logpsi,
        atom_symbols=["Fe", "C"],
        ecp_coefficients={
            s: [0, [(-1, [[], [], [[0.0, 0.0]]]), (0, [[], [], [[0.0, 1.0]]])]]
            for s in ("Fe", "C")
        },
        quadrature_id={
            "Fe": ECPQuadrature.icosahedron_12,
            "C": ECPQuadrature.tetrahedron_4,
        },
    )
    energy = _evaluate_single_ecp(est, data)
    np.testing.assert_allclose(energy, 4.0, rtol=2e-6, atol=2e-6)
    assert len(calls) == 1 + 2 * (12 + 4)


@pytest.mark.parametrize(
    ("tile_size", "max_points"), [(0, None), (None, 0), (None, -1)]
)
def test_nonlocal_integral_rejects_nonpositive_sizes(
    tile_size: int | None, max_points: int | None
) -> None:
    with pytest.raises(ValueError, match="positive"):
        make_nonlocal_integral(
            2, Tetrahedron(4), tile_size=tile_size, max_points_per_electron=max_points
        )


@pytest.mark.x64_modes
def test_legendre_recurrence_matches_scipy_at_poles_and_interior() -> None:
    """Pole-free recurrence matches scipy for arbitrary angular momentum."""
    x = jnp.array([-1.0, -0.99999, -0.37, 0.0, 0.73, 0.99999, 1.0])
    actual = jax.jit(lambda points: legendre_polynomials(points, 13))(x)
    expected = np.stack(
        [eval_legendre(angular_l, np.asarray(x)) for angular_l in range(13)]
    )
    tolerance = 2e-13 if x.dtype == jnp.float64 else 3e-6
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance)


@pytest.mark.x64_modes
@pytest.mark.parametrize("angular_l", [3, 4])
def test_high_channel_integral_matches_analytic_projection(angular_l: int) -> None:
    """A polynomial wavefunction isolates the f/g channel with its 2l+1 factor."""
    electrons = jnp.array([[0.0, 0.0, 1.0]])
    coefficient = 0.2

    def wavefunction(x: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        z = x[0, 2]
        polynomial = (
            (5 * z**3 - 3 * z) / 2
            if angular_l == 3
            else (35 * z**4 - 30 * z**2 + 3) / 8
        )
        return jnp.array(1.0), jnp.log1p(coefficient * polynomial)

    integral = make_nonlocal_integral(6, Octahedron(50))
    actual = jax.jit(
        lambda: integral(
            wavefunction, electrons, jnp.zeros((1, 1, 3)), jax.random.key(7)
        )
    )()
    expected = np.zeros((1, 1, 5))
    expected[0, 0, 0] = 1 / (1 + coefficient)
    expected[0, 0, angular_l] = coefficient / (1 + coefficient)
    tolerance = 2e-13 if electrons.dtype == jnp.float64 else 2e-6
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance)


def test_heavy_element_f_channel_ecp_energy_matches_analytic_constant_wf() -> None:
    """Real Bi ccECP (max l=3) evaluates cleanly and isolates local + s terms."""
    from pyscf import gto

    ecp_coefficients = {"Bi": gto.basis.load_ecp("ccecp", "Bi")}
    assert max(ang_l for ang_l, _ in ecp_coefficients["Bi"][1]) == 3

    r = 1.2
    data = MoleculeData(
        electrons=jnp.array([[r, 0.0, 0.0]]),
        atoms=jnp.zeros((1, 3)),
        charges=jnp.array([5.0]),
    )
    est = ECPEnergy(
        phase_logpsi=lambda params, walker, *, precision=None: (
            jnp.array(1.0),
            jnp.array(0.0),
        ),
        atom_symbols=["Bi"],
        ecp_coefficients=ecp_coefficients,
        quadrature_id=ECPQuadrature.octahedron_26,
    )
    actual = _evaluate_single_ecp(est, data)
    expected = sum(
        coeff * (r ** (power_idx - 2)) * np.exp(-alpha * r**2)
        for ang_l, groups in ecp_coefficients["Bi"][1]
        if ang_l in (-1, 0)
        for power_idx, group in enumerate(groups)
        for alpha, coeff in group
    )
    np.testing.assert_allclose(float(actual), expected, atol=1e-5, rtol=1e-5)
