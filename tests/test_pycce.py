import pytest
import numpy as np
import pycce as pc


@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("pulses", [1, 2])
@pytest.mark.parametrize("method", ["cce", "gcce"])
@pytest.mark.parametrize("nbstates", [None, 2])
def test_cce_gcce(order, pulses, method, nbstates):
    seed = 513

    # Bath spin array
    bath = pc.random_bath("13C", 100, 1000, seed=seed)

    # Define simulator object
    calc = pc.Simulator(
        1,
        bath=bath,
        order=order,
        r_bath=50,
        r_dipole=6,
        pulses=pulses,
        magnetic_field=0,
        alpha=[0, 1, 0],
        beta=[1, 0, 0],
        D=1e7,
    )

    ts = np.linspace(0, 0.2, 11)

    # Compute coherence
    test = np.abs(calc.compute(ts, method=method, nbstates=nbstates, seed=seed))
    ref = np.loadtxt(f"ref_order{order}_pulses{pulses}_{method}_nbstates{nbstates}.txt", dtype=np.complex128)

    assert np.allclose(test, ref)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("pulses", [1, 2])
@pytest.mark.parametrize("method", ["mecce"])
@pytest.mark.parametrize("nbstates", [None, 2])
def test_mecce(order, pulses, method, nbstates):
    seed = 528

    # Bath spin array
    bath = pc.random_bath("e", [5e3, 5e3, 5e3], density=1e16, density_units="cm-3", seed=seed)  # Density in 1/cm^3

    # Center array
    center = pc.CenterArray(spin=1 / 2, alpha=[1, 0], beta=[0, 1])

    # Define simulator object with linbladian map
    calc = pc.Simulator(
        center, bath=bath, order=order, r_bath=1.4e3, r_dipole=0.7e3, pulses=pulses, magnetic_field=300, n_clusters=None
    )
    calc.bath.linmap = pc.LindbladianMap()

    # Add one dissipative channel for each bath spin pair
    et1 = 0.5  # in ms
    decay_rate = 1 / et1 / 2  # in rad / ms
    calc.bath[0].so["p"] = np.sqrt(decay_rate)
    calc.bath[0].so["m"] = np.sqrt(decay_rate)

    ts = np.linspace(0, 2, 11)

    # Compute coherence
    test = np.abs(calc.compute(ts, method=method, nbstates=nbstates, seed=seed))
    ref = np.loadtxt(f"ref_order{order}_pulses{pulses}_{method}_nbstates{nbstates}.txt", dtype=np.complex128)

    assert np.allclose(test, ref)


def _clock_transition(ts, method, pulses, field=0, order=2, nbstates=6, dissipation=None, **kwargs):
    """
    Coherence of spin-1 with transverse zero field splitting. At zero magnetic field qubit levels have no spin projection,
    and are only sensitive to the bath in the second order.
    """
    seed = 5
    bath = pc.random_bath("13C", 46, number=188, seed=seed)
    bath = bath[bath.dist() > 5]

    parameters = dict(alpha=0, beta=1)
    parameters.update({k: kwargs.pop(k) for k in ("alpha", "beta") if k in kwargs})

    calc = pc.Simulator(
        1,
        bath=bath,
        order=order,
        r_bath=15,
        r_dipole=6,
        pulses=pulses,
        magnetic_field=field,
        D=1.334e6,
        E=18.4e3,
        **parameters,
    )

    if dissipation is not None:
        calc.bath.linmap = pc.LindbladianMap()
        for i in range(calc.bath.size):
            calc.bath[i].so["p"] = dissipation
            calc.bath[i].so["m"] = dissipation

    result = calc.compute(ts, method=method, nbstates=nbstates, seed=seed, second_order=True, **kwargs)

    return np.abs(np.ma.filled(result, np.nan))  # Masked (invalid) points should fail the comparison


def _sequence(name, ts):
    if name == "delays":
        return pc.Sequence([pc.Pulse("x", "pi", delay=0.3 * ts), pc.Pulse("x", "pi", delay=0.4 * ts)])
    if name == "unbalanced":
        return pc.Sequence([pc.Pulse("x", "pi", delay=0.3 * ts)])
    if name == "bath":
        return pc.Sequence([pc.Pulse("x", "pi", bath_names="13C", bath_axes="x", bath_angles="pi")])
    return name


@pytest.mark.parametrize("field", [0, 5])
@pytest.mark.parametrize("pulses", [0, 1, 2, "delays", "unbalanced", "bath"])
def test_mean_field(field, pulses):
    """Conventional CCE with sampled bath states should agree with gCCE."""
    ts = np.linspace(0, 0.3 if field else 0.6, 11)
    pulses = _sequence(pulses, ts)

    cce = _clock_transition(ts, "cce", pulses, field=field)
    gcce = _clock_transition(ts, "gcce", pulses, field=field)

    assert np.allclose(cce, gcce, atol=1e-3)


@pytest.mark.parametrize("pulses", [0, 1])
def test_mean_field_first_order_cluster(pulses):
    """Static noise from the mean field does not depend on the CCE order."""
    ts = np.linspace(0, 0.6, 11)

    cce = _clock_transition(ts, "cce", pulses, order=1)
    gcce = _clock_transition(ts, "gcce", pulses, order=1)

    assert np.allclose(cce, gcce, atol=1e-3)


@pytest.mark.parametrize("pulses", [0, 1])
def test_mean_field_interlaced(pulses):
    ts = np.linspace(0, 0.6, 11)

    cce = _clock_transition(ts, "cce", pulses, interlaced=True, nbstates=2)
    gcce = _clock_transition(ts, "gcce", pulses, interlaced=True, nbstates=2)

    assert np.allclose(cce, gcce, atol=1e-3)


@pytest.mark.parametrize("pulses", [0, 1])
def test_mean_field_mecce(pulses):
    ts = np.linspace(0, 0.6, 11)

    mecce = _clock_transition(ts, "mecce", pulses, order=1, dissipation=0.3)
    megcce = _clock_transition(ts, "megcce", pulses, order=1, dissipation=0.3)

    assert np.allclose(mecce, megcce, atol=1e-3)


@pytest.mark.parametrize("pulses", [0, 1])
def test_mean_field_vector_states(pulses):
    """Qubit levels, provided as vectors, should give the same result as the indexes of the eigenstates."""
    ts = np.linspace(0, 0.3, 11)

    center = pc.CenterArray(spin=1, D=1.334e6, E=18.4e3, alpha=0, beta=1)
    center.generate_states(np.array([0, 0, 5]))

    vectors = _clock_transition(ts, "cce", pulses, field=5, alpha=center.alpha, beta=center.beta)
    indexes = _clock_transition(ts, "cce", pulses, field=5)

    assert np.allclose(vectors, indexes)
