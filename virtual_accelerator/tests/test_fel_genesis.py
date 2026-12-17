import numpy as np
import pytest

from virtual_accelerator.tests.dependency_profiles import (
    HAS_FEL_GENESIS_DEPS,
    HAS_SURROGATE_RUNTIME_DEPS,
)

pytestmark = [
    pytest.mark.requires_surrogate,
]

if HAS_SURROGATE_RUNTIME_DEPS:
    from beamphysics import ParticleGroup

    from virtual_accelerator.surrogates.fel_genesis import (
        BEAM_INPUTS,
        FELGenesisSurrogate,
        beam_to_fel_inputs,
    )
else:
    pytest.skip(
        "requires surrogate optional dependencies: pip install virtual-accelerator[surrogate]",
        allow_module_level=True,
    )


def gaussian_beam(n: int = 5000, energy: float = 8e9, seed: int = 0) -> ParticleGroup:
    """Uncorrelated Gaussian beam with a linear energy chirp, roughly LCLS-like at the undulator."""
    rng = np.random.default_rng(seed)
    sigma_t = 20e-6 / 3e8
    t = rng.normal(0, sigma_t, n)
    pz = energy + 1e8 * (t / sigma_t)  # chirp along the bunch
    return ParticleGroup(
        data={
            "x": rng.normal(0, 30e-6, n),
            "px": rng.normal(0, 1e3, n),
            "y": rng.normal(0, 30e-6, n),
            "py": rng.normal(0, 1e3, n),
            "z": np.zeros(n),
            "pz": pz,
            "t": t,
            "weight": np.full(n, 250e-12 / n),
            "status": np.ones(n, dtype=int),
            "species": "electron",
        }
    )


def test_beam_to_fel_inputs_gaussian():
    inputs = beam_to_fel_inputs(gaussian_beam())
    assert set(inputs) == set(BEAM_INPUTS)
    assert all(np.isfinite(v) for v in inputs.values())
    assert inputs["betax"] > 0 and inputs["betay"] > 0
    assert inputs["emitx"] > 0 and inputs["emity"] > 0
    assert inputs["beam_length"] > 0
    # pz grows with t, and s = -c t, so energy falls along s
    assert inputs["chirp"] < 0


def test_beam_to_fel_inputs_sparse_beam_is_nan():
    inputs = beam_to_fel_inputs(gaussian_beam(n=20))
    assert all(np.isnan(v) for v in inputs.values())


@pytest.mark.skipif(
    not HAS_FEL_GENESIS_DEPS,
    reason="requires slac-surrogate-models[lcls_fel_genesis]",
)
def test_fel_genesis_surrogate():
    model = FELGenesisSurrogate()

    # outputs are NaN until a beam arrives
    assert np.isnan(model.get_value("fel_energy"))

    model.initial_particles = gaussian_beam()
    before = model.get(["fel_energy", "fel_peak_energy", "fel_alphax"])
    assert all(np.isfinite(v) for v in before.values())

    # The stage reports what the surrogate predicts for the beam quantities it derived
    # plus the undulator knobs. Checked for two tapers rather than asserting the energy
    # moves, since a synthetic beam far outside the training range can saturate it.
    for taper in (0.0, 0.05):
        model.set({"fel_taper": taper})
        assert model.get_value("fel_taper") == taper
        inputs = {
            name: model.get_value("fel_" + name)
            for name in (*BEAM_INPUTS, "taper", "ustart")
        }
        expected = model.model.evaluate(inputs)["energy"]
        assert model.get_value("fel_energy") == pytest.approx(float(expected))

    model.reset()
    assert model.get_value("fel_taper") == 0.0
    assert np.isnan(model.get_value("fel_energy"))
