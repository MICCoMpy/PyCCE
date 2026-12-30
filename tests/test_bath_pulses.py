import numpy as np
import pycce as pc
import pytest

SEED = 5


def _sequence(name, ts):
    bath = dict(bath_names="13C", bath_axes="x", bath_angles="pi")

    if name == "bath":
        return pc.Sequence([pc.Pulse(**bath)])
    if name == "bath-delay":
        return pc.Sequence([pc.Pulse(delay=0.3 * ts, **bath)])
    if name == "bath-center":
        return pc.Sequence([pc.Pulse(**bath), pc.Pulse("x", "pi")])
    if name == "both":
        return pc.Sequence([pc.Pulse("x", "pi", **bath)])
    if name == "both-delay":
        return pc.Sequence([pc.Pulse("x", "pi", delay=0.3 * ts, **bath)])


def _coherence(method, sequence, field=300, order=2, species=("13C",)):
    """
    Coherence of spin-1, averaged over random pure states of the bath. At 300 G hyperfine-mediated interactions are
    negligible, and conventional CCE should agree with gCCE.
    """
    ts = np.linspace(0, 0.1, 11)

    bath = pc.random_bath("13C", 46, number=188, seed=SEED)
    bath = bath[bath.dist() > 5]
    bath.N[:] = np.resize(species, bath.size)

    calc = pc.Simulator(
        1,
        bath=bath,
        order=order,
        r_bath=15,
        r_dipole=6,
        pulses=_sequence(sequence, ts),
        magnetic_field=field,
        D=1.334e6,
        E=0,
        alpha=0,
        beta=1,
    )

    result = calc.compute(ts, method=method, nbstates=6, seed=SEED)

    return np.abs(np.ma.filled(result, np.nan))  # Masked (invalid) points should fail the comparison


sequences = pytest.mark.parametrize("sequence", ["bath", "bath-delay", "bath-center", "both", "both-delay"])


@sequences
@pytest.mark.parametrize("species", [("13C",), ("13C", "29Si")])
def test_gcce_bath_pulses(sequence, species):
    """Mean field of the bath spins should follow the pulses in gCCE in the same way as in conventional CCE."""
    gcce = _coherence("gcce", sequence, species=species)
    cce = _coherence("cce", sequence, species=species)

    assert np.allclose(gcce, cce, atol=2e-3)


@sequences
def test_megcce_bath_pulses(sequence):
    """Without dissipation master equation should give the same result as gCCE."""
    megcce = _coherence("megcce", sequence, order=1)
    gcce = _coherence("gcce", sequence, order=1)

    assert np.allclose(megcce, gcce)
