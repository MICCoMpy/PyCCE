import numpy as np
import pycce as pc
import pytest

SEED = 5
TIMES = np.linspace(0, 0.3, 11)


def _coherence(method, pulses, nbstates=None, dissipation=0.3):
    bath = pc.random_bath("13C", 46, number=188, seed=SEED)
    bath = bath[bath.dist() > 5]

    calc = pc.Simulator(
        1, bath=bath, order=1, r_bath=12, r_dipole=6, pulses=pulses, magnetic_field=300, D=1.334e6, E=0, alpha=0, beta=1
    )

    if method in ("mecce", "megcce"):
        calc.bath.linmap = pc.LindbladianMap()
        for i in range(calc.bath.size):
            calc.bath[i].so["p"] = dissipation
            calc.bath[i].so["m"] = dissipation

    result = calc.compute(TIMES, method=method, nbstates=nbstates, seed=SEED)

    return np.abs(np.ma.filled(result, np.nan))  # Masked (invalid) points should fail the comparison


def _sequences(name):
    """
    The same sequence with equispaced pulses, defined without delays and with explicit delays.
    """
    number = 1 if name == "echo" else 2
    parameters = dict(bath_names="13C", bath_axes="x", bath_angles="pi/2") if name == "bath" else {}
    delays = [TIMES / (2 * number)] + [TIMES / number] * (number - 1)

    equispaced = pc.Sequence([pc.Pulse("x", "pi", **parameters) for _ in range(number)])
    explicit = pc.Sequence([pc.Pulse("x", "pi", delay=delay, **parameters) for delay in delays])

    return equispaced, explicit


methods = pytest.mark.parametrize("method", ["cce", "gcce", "mecce", "megcce"])


@pytest.mark.parametrize("name, nbstates", [("echo", None), ("echo", 4), ("cpmg", None), ("cpmg", 4), ("bath", None)])
@methods
def test_explicit_delays(method, name, nbstates):
    equispaced, explicit = _sequences(name)

    assert np.allclose(_coherence(method, explicit, nbstates), _coherence(method, equispaced, nbstates), atol=1e-6)


@methods
def test_zero_delays(method):
    """Two pi-pulses at the start of the evolution should not change the coherence."""
    sequence = pc.Sequence([pc.Pulse("x", "pi", delay=0), pc.Pulse("x", "pi", delay=0)])

    assert np.allclose(_coherence(method, sequence), _coherence(method, 0), atol=1e-6)
