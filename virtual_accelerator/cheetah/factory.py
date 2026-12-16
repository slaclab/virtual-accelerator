"""Build LUMECheetahModel instances from a Cheetah lattice JSON.

Control (PV) names come from each element's ``metadata["alias"]`` in the
lattice; elements without one are skipped with a warning.
"""

import json
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from virtual_accelerator.utils.optional_dependencies import import_optional

logger = logging.getLogger(__name__)

_REQUIRED_MODULES = ("torch", "cheetah", "lume_cheetah.model", "lume_torch.variables")


@dataclass(frozen=True)
class CheetahModelSpec:
    """Where to load the lattice from, and optional screen geometry.

    Give the lattice either inline (``lattice``) or on disk
    (``lattice_env_var`` + ``lattice_relpath``).

    Attributes
    ----------
    feature : str
        Name of the model, used in error messages.
    lattice : str | Segment | None
        Lattice JSON text, a path to a lattice JSON, or a Cheetah Segment.
    lattice_env_var : str | None
        Environment variable with the lattice repository root, e.g. ``"LCLS_LATTICE"``.
    lattice_relpath : str | None
        Lattice JSON path relative to that root, e.g. ``"cheetah/nc_hxr.json"``.
    profmon_config_filename : str | None
        Profmon config in ``virtual_accelerator/utils`` with the screen geometry.
    screen_geometry : bool
        Take screen resolution and pixel size from the profmon config instead of
        the lattice.
    """

    feature: str = "Cheetah model"
    lattice: Any = None
    lattice_env_var: str | None = None
    lattice_relpath: str | None = None
    profmon_config_filename: str | None = None
    screen_geometry: bool = False


def _check_optional_modules(module_names, feature: str, extra: str) -> None:
    """Raise if any optional module is missing."""
    for module_name in module_names:
        import_optional(module_name, feature=feature, extra=extra)


def _coerce_spec(spec: "CheetahModelSpec | Mapping[str, Any]") -> CheetahModelSpec:
    """Turn a dict into a CheetahModelSpec."""
    if isinstance(spec, CheetahModelSpec):
        return spec
    return CheetahModelSpec(**spec)


def _lattice_root(spec: CheetahModelSpec) -> str | None:
    """Read the lattice repository root from the environment."""
    if spec.lattice_env_var is None:
        return None

    root = os.environ.get(spec.lattice_env_var)
    if root is None:
        raise ValueError(
            f"{spec.feature} requires the {spec.lattice_env_var} environment "
            f"variable to be set, or an inline lattice."
        )
    return root


def _segment_from_lattice_json_text(lattice_json: str, dtype):
    """Load a Segment from lattice JSON text.

    Cheetah only loads from a file, so write the text to a temp file first.
    """
    from cheetah.accelerator import Segment

    fd, tmp_path = tempfile.mkstemp(suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(lattice_json)
        return Segment.from_lattice_json(tmp_path, dtype=dtype)
    finally:
        os.remove(tmp_path)


def _resolve_segment(spec: CheetahModelSpec, dtype):
    """Load the lattice described by ``spec`` as a Segment."""
    from cheetah.accelerator import Segment

    if spec.lattice is not None:
        if isinstance(spec.lattice, Segment):
            return spec.lattice
        if not isinstance(spec.lattice, str):
            raise TypeError(
                f"{spec.feature}: 'lattice' must be a lattice-JSON string, a path, "
                f"or a cheetah Segment; got {type(spec.lattice).__name__}."
            )
        if spec.lattice.lstrip().startswith("{"):
            return _segment_from_lattice_json_text(spec.lattice, dtype)
        return Segment.from_lattice_json(spec.lattice, dtype=dtype)

    if spec.lattice_relpath is None:
        raise ValueError(
            f"{spec.feature} has no lattice: set 'lattice' (inline JSON, a path, "
            f"or a Segment) or both 'lattice_env_var' and 'lattice_relpath'."
        )

    root = _lattice_root(spec)
    if root is None:
        raise ValueError(
            f"{spec.feature} sets 'lattice_relpath' without 'lattice_env_var'; "
            f"the lattice repository root is unknown."
        )
    return Segment.from_lattice_json(
        os.path.join(root, spec.lattice_relpath), dtype=dtype
    )


def _slice_segment(segment, start_element, end_element, start_mode, end_mode):
    """Return the part of ``segment`` from ``start_element`` to ``end_element``.

    ``start_mode="end"`` drops the start element, ``end_mode="beginning"`` drops
    the end element.
    """
    if start_mode not in ("beginning", "end"):
        raise ValueError(
            f"Invalid start_mode: {start_mode}. Must be 'beginning' or 'end'."
        )
    if end_mode not in ("beginning", "end"):
        raise ValueError(f"Invalid end_mode: {end_mode}. Must be 'beginning' or 'end'.")

    sliced = segment.subcell(
        start=start_element,
        end=end_element,
        include_start=start_mode == "beginning",
        include_end=end_mode == "end",
    )
    if not sliced.elements:
        raise ValueError(
            f"No elements between '{start_element}' and '{end_element}'. "
            f"Check that the start element comes before the end element."
        )
    return sliced


def load_profmon_config(filename: str) -> dict[str, dict[str, Any]]:
    """Load a profmon config from ``virtual_accelerator/utils`` (or an absolute path).

    Returns screen element name -> ``{"name", "shape", "pixel_size"}``.
    """
    path = Path(filename)
    if not path.is_absolute():
        path = Path(__file__).parent.parent / "utils" / filename
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_screen_geometry(
    segment,
    profmon_config: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """Set screen resolution and pixel size in ``segment`` from a profmon config.

    Overwrites the lattice values (config ``pixel_size`` is in micrometers) and
    returns the names of the screens it updated. The ``shape`` axis order differs
    between profmon files, so this is opt-in.
    """
    import torch
    from cheetah.accelerator import Screen

    updated: list[str] = []
    for element in segment.elements:
        if not isinstance(element, Screen):
            continue

        screen = profmon_config.get(element.name.split("#", 1)[0].upper())
        if screen is None:
            screen = profmon_config.get(element.name.split("#", 1)[0])
        if screen is None:
            logger.warning(
                "Screen %s is missing from the profmon configuration; keeping the "
                "lattice's resolution and pixel size.",
                element.name,
            )
            continue

        if "shape" in screen:
            element.resolution = tuple(int(n) for n in screen["shape"])
        if "pixel_size" in screen:
            element.pixel_size = torch.full_like(
                element.pixel_size, float(screen["pixel_size"]) * 1e-6
            )
        # Clear the cached reading, its size depends on the resolution.
        element.set_read_beam(None)
        updated.append(element.name)

    return updated


def build_cheetah_model(
    spec: "CheetahModelSpec | Mapping[str, Any] | None" = None,
    *,
    energy: float | None = None,
    initial_beam_distribution=None,
    initial_particle_group=None,
    element_attr_mapping: Mapping[str, Any] | None = None,
    dtype=None,
    start_element: str | None = None,
    end_element: str | None = None,
    start_mode: str = "beginning",
    end_mode: str = "end",
    **spec_fields,
):
    """Build a LUMECheetahModel from a lattice.

    Parameters
    ----------
    spec : CheetahModelSpec | Mapping[str, Any], optional
        A CheetahModelSpec or a dict of its fields. Alternatively pass the fields
        as keyword arguments.
    energy : float, optional
        Reference energy p0c [eV]. Used to make a one-particle placeholder beam
        when no beam is given (GPSR replaces the beam on every forward pass, so
        a placeholder is enough there).
    initial_beam_distribution : Beam, optional
        Incoming beam.
    initial_particle_group : ParticleGroup, optional
        Incoming beam as an openPMD-beamphysics ParticleGroup.
    element_attr_mapping : Mapping[str, Any], optional
        Element type -> PV suffix -> variable class. Defaults to the SLAC
        variable configuration.
    dtype : torch.dtype, optional
        Data type of the lattice elements. Defaults to Cheetah's default.
    start_element, end_element : str, optional
        Slice the lattice between these elements. Default to the first and last.
    start_mode : str, optional
        ``"beginning"`` (default) keeps ``start_element``; ``"end"`` starts
        right after it.
    end_mode : str, optional
        ``"end"`` (default) keeps ``end_element``; ``"beginning"`` stops right
        before it. Non-default modes drop the cut element, so the sliced lattice
        can't be sliced again with the same arguments (e.g. when a GPSR
        checkpoint rebuilds the model).
    **spec_fields
        CheetahModelSpec fields as keyword arguments, in place of ``spec``.

    Returns
    -------
    LUMECheetahModel
        Model with action variables for every supported element.
    """
    if spec_fields:
        if spec is not None:
            raise ValueError(
                f"build_cheetah_model got both a 'spec' and spec fields as keyword "
                f"arguments ({', '.join(sorted(spec_fields))}); pass one or the other."
            )
        spec = spec_fields
    if spec is None:
        raise ValueError(
            "build_cheetah_model requires a spec: pass a CheetahModelSpec, a mapping "
            "of its fields, or those fields as keyword arguments."
        )

    spec = _coerce_spec(spec)

    _check_optional_modules(_REQUIRED_MODULES, feature=spec.feature, extra="cheetah")

    import torch
    from cheetah.particles import ParticleBeam
    from lume_cheetah.model import LUMECheetahModel
    from lume_cheetah.simulator import CheetahSimulator

    from virtual_accelerator.cheetah.variables import get_variables_from_segment

    segment = _resolve_segment(spec, dtype)

    if start_element is not None or end_element is not None:
        segment = _slice_segment(
            segment, start_element, end_element, start_mode, end_mode
        )

    profmon_config = (
        load_profmon_config(spec.profmon_config_filename)
        if spec.profmon_config_filename is not None
        else None
    )

    if spec.screen_geometry:
        if profmon_config is None:
            raise ValueError(
                f"{spec.feature} sets 'screen_geometry' without a "
                f"'profmon_config_filename'; there is no geometry to apply."
            )
        apply_screen_geometry(segment, profmon_config)

    if initial_beam_distribution is None and initial_particle_group is None:
        if energy is None:
            raise ValueError(
                f"{spec.feature} needs an incoming beam: pass "
                f"'initial_beam_distribution', 'initial_particle_group', or "
                f"'energy' for a placeholder beam."
            )
        initial_beam_distribution = ParticleBeam(
            torch.zeros(1, 7),
            energy=torch.tensor(energy, dtype=dtype or torch.float32),
        )

    simulator = CheetahSimulator(
        segment=segment,
        initial_beam_distribution=initial_beam_distribution,
        initial_particle_group=initial_particle_group,
    )

    variables = get_variables_from_segment(
        segment,
        element_attr_mapping=element_attr_mapping,
    )

    return LUMECheetahModel(
        simulator=simulator,
        action_variables=list(variables.values()),
    )


def build_cheetah_model_from_json(path: str, **kwargs):
    """Build a model from a JSON file of CheetahModelSpec fields.

    Parameters
    ----------
    path : str
        Path to the JSON file.
    **kwargs
        Passed to :func:`build_cheetah_model`.
    """
    with open(path) as f:
        return build_cheetah_model(json.load(f), **kwargs)
