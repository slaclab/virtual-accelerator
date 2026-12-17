"""FEL surrogate stage: Genesis4 output predicted from the beam entering the undulator.

Wraps the 10-member lume-torch ensemble from https://github.com/JenFMorgan/FEL_lume_model.
The ensemble takes Twiss, emittance, chirp and core length of the beam at the undulator
entrance plus two undulator settings, and predicts pulse energy, bandwidth, peak intensity
and photon energy. This stage derives the beam quantities from the incoming ParticleGroup the
same way the start-to-end notebook does, so it can be the last stage of a StagedModel.
"""

import glob
import os
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from beamphysics import ParticleGroup
from lume.model import LUMEModel
from lume.staged_model import InitialParticlesMixIn
from lume.variables import ScalarVariable
from lume_torch.models import TorchModel
from scipy.constants import c

# Root of a FEL_lume_model clone. The ensemble is read from
# $FEL_LUME_MODEL/lume_torch_ensemble/model, mirroring how LCLS_LATTICE locates lattices.
FEL_MODEL_ENV_VAR = "FEL_LUME_MODEL"
ENSEMBLE_RELPATH = "lume_torch_ensemble/model"

# Variable names are prefixed so they can't collide with the Bmad stage, which publishes
# plain names such as `norm_emit_x` and `sigma_z`.
PREFIX = "fel_"

# Ensemble inputs derived from the beam, in the ensemble's own names.
BEAM_INPUTS = (
    "alphax",
    "alphay",
    "betax",
    "betay",
    "emitx",
    "emity",
    "chirp",
    "beam_length",
)
# Ensemble inputs set by the user.
UNDULATOR_INPUTS = ("taper", "ustart")

# Fewer live particles than this and the core cut and current histogram are meaningless.
MIN_PARTICLES = 100


def _nan_inputs() -> dict[str, float]:
    return {name: float("nan") for name in BEAM_INPUTS}


def beam_to_fel_inputs(particles: ParticleGroup) -> dict[str, float]:
    """Twiss, emittance, chirp and core length of a beam, in the ensemble's input names.

    Follows the start-to-end notebook: the core is the central 80% in s with energy outliers
    removed by an iterated linear fit, chirp is the slope of that fit in MeV/um, and
    beam_length is the full width of the core current profile above half its median. Twiss
    and normalized emittance come from the core particles.

    Returns NaN for every input when the beam is too sparse or degenerate to analyse.
    """
    P = particles[particles.status == 1]
    if len(P) < MIN_PARTICLES:
        return _nan_inputs()

    # longitudinal position, head at larger s (Genesis convention)
    s = -c * (P.t - P["mean_t"])  # m
    E = P.energy / 1e6  # MeV
    w = P.weight

    # core: start from the central 80% in s, then drop energy outliers (the tails)
    core = (s >= np.percentile(s, 10)) & (s <= np.percentile(s, 90))
    for _ in range(5):
        if core.sum() < MIN_PARTICLES:
            return _nan_inputs()
        p = np.polyfit(s[core] * 1e6, E[core], 1, w=w[core])
        res = E - np.polyval(p, s * 1e6)
        mad = np.median(np.abs(res[core] - np.median(res[core])))
        if mad == 0:
            return _nan_inputs()
        core = np.abs(res) < 5 * 1.4826 * mad  # whole bunch, energy cut only
    if core.sum() < MIN_PARTICLES:
        return _nan_inputs()
    chirp = p[0]  # MeV/um

    # length from the core current profile
    hist, edges = np.histogram(s[core], bins=40, weights=w[core])
    current = hist * c / (edges[1] - edges[0])  # A
    occupied = np.where(current > 0)[0]
    if len(occupied) < 4:
        return _nan_inputs()
    core_current = np.median(
        current[occupied[len(occupied) // 4 : 3 * len(occupied) // 4]]
    )
    above = np.where(current >= 0.5 * core_current)[0]
    beam_length = edges[above[-1] + 1] - edges[above[0]]  # m, full length of the core

    tw = P[core].twiss("xy")
    return {
        "alphax": float(tw["alpha_x"]),
        "alphay": float(tw["alpha_y"]),
        "betax": float(tw["beta_x"]),
        "betay": float(tw["beta_y"]),
        "emitx": float(tw["norm_emit_x"]),
        "emity": float(tw["norm_emit_y"]),
        "chirp": float(chirp),
        "beam_length": float(beam_length),
    }


def _ensemble_dir(model_dir: str | None) -> str:
    if model_dir is not None:
        return model_dir
    root = os.environ.get(FEL_MODEL_ENV_VAR)
    if root is None:
        raise ValueError(
            f"{FEL_MODEL_ENV_VAR} environment variable must be set to a clone of "
            "https://github.com/JenFMorgan/FEL_lume_model, or pass model_dir"
        )
    return os.path.join(root, ENSEMBLE_RELPATH)


class FELEnsembleSurrogate(LUMEModel, InitialParticlesMixIn):
    """
    Last stage of a staged model: predicts FEL output from the beam at the undulator entrance.

    Writable variables are `fel_taper` and `fel_ustart`. Read-only variables are the eight beam
    quantities fed to the ensemble (`fel_alphax` ... `fel_beam_length`) and, for each ensemble
    output, the mean across members (`fel_energy`) and the standard deviation
    (`fel_energy_std`). Outputs are NaN until initial particles have been set.

    The ensemble is evaluated as-is: inputs outside its training ranges are not clipped, so
    check the `fel_*` beam quantities against the ranges in the model yml before trusting a
    prediction.
    """

    def __init__(
        self,
        model_dir: str | None = None,
        taper: float = 0.0,
        ustart: float = 11.0,
    ) -> None:
        """
        Parameters
        ----------
        model_dir: str, optional
            Directory holding FEL_model_*.yml. Defaults to
            $FEL_LUME_MODEL/lume_torch_ensemble/model.
        taper: float, optional
            Default undulator taper. The notebook's default hxr.lat has none.
        ustart: float, optional
            Default first undulator segment.
        """
        super().__init__()
        pattern = os.path.join(_ensemble_dir(model_dir), "FEL_model_*.yml")
        files = sorted(glob.glob(pattern))
        if not files:
            raise FileNotFoundError(f"No ensemble members found at {pattern}")
        self.models = [TorchModel.from_file(f) for f in files]

        self._defaults = {"taper": taper, "ustart": ustart}
        self._variables = self._build_variables()
        self._particles: ParticleGroup | None = None
        self.reset()

    def _build_variables(self) -> dict[str, ScalarVariable]:
        first = self.models[0]
        inputs = {v.name: v for v in first.input_variables}
        outputs = {v.name: v for v in first.output_variables}
        variables = {}
        for name in UNDULATOR_INPUTS:
            variables[PREFIX + name] = ScalarVariable(
                name=PREFIX + name,
                default_value=self._defaults[name],
                value_range=inputs[name].value_range,
                unit=inputs[name].unit,
            )
        # No value_range on the read-only variables: LUMEModel.get validates returned values
        # against it, and a beam outside the training range has to be reportable, not an error.
        for name in BEAM_INPUTS:
            variables[PREFIX + name] = ScalarVariable(
                name=PREFIX + name, read_only=True, unit=inputs[name].unit
            )
        for name in first.output_names:
            variables[PREFIX + name] = ScalarVariable(
                name=PREFIX + name, read_only=True, unit=outputs[name].unit
            )
            variables[PREFIX + name + "_std"] = ScalarVariable(
                name=PREFIX + name + "_std", read_only=True, unit=outputs[name].unit
            )
        return variables

    @property
    def supported_variables(self) -> dict[str, ScalarVariable]:
        return self._variables

    @property
    def initial_particles(self) -> ParticleGroup | None:
        return self._particles

    @initial_particles.setter
    def initial_particles(self, particles: ParticleGroup) -> None:
        self._particles = particles
        self._beam_inputs = beam_to_fel_inputs(particles)
        self._evaluate()

    def reset(self) -> None:
        self._controls = dict(self._defaults)
        self._beam_inputs = _nan_inputs()
        self._particles = None
        self._evaluate()

    def _set(self, values: Mapping[str, Any]) -> None:
        for name, value in values.items():
            self._controls[name.removeprefix(PREFIX)] = float(value)
        self._evaluate()

    def _get(self, names: list[str]) -> dict[str, Any]:
        return {name: self._state[name] for name in names}

    def _evaluate(self) -> None:
        inputs = {**self._beam_inputs, **self._controls}
        state = {PREFIX + k: v for k, v in self._controls.items()}
        state.update({PREFIX + k: v for k, v in self._beam_inputs.items()})
        with torch.no_grad():
            results = [m.evaluate(inputs) for m in self.models]
        for name in self.models[0].output_names:
            preds = torch.stack([r[name] for r in results]).flatten()
            state[PREFIX + name] = preds.mean().item()
            state[PREFIX + name + "_std"] = preds.std().item()
        self._state = state
