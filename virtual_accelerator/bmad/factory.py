import os
from dataclasses import dataclass
from pathlib import Path
import yaml
import warnings


from virtual_accelerator.bmad.variables import (
    get_all_element_types,
    get_variables,
)
from virtual_accelerator.utils.optional_dependencies import import_optional
from virtual_accelerator.utils.variables import get_element_attr_mapping

import logging

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BmadModelSpec:
    feature: str
    lattice_env_var: str
    tao_init_relpath: str
    profmon_config_filename: str
    mapping_beampath: str | None = None
    default_track_start: str | None = None
    default_beam_relpath: str | None = None


def _check_optional_modules(module_names: list[str], feature: str, extra: str) -> None:
    """Validate all optional modules for a feature in a single gate check."""
    for module_name in module_names:
        import_optional(module_name, feature=feature, extra=extra)


def build_bmad_model(
    spec: BmadModelSpec,
    start_element: str,
    end_element: str,
    track_beam: bool,
    custom_beam_path: str | None,
    custom_tao_commands: list[str] | None = None,
    custom_aliases: dict[str, str] | None = None,
    pv_name_overrides: dict[str, dict[str, str]] | None = None,
    end_mode: str = "end",
    start_mode: str = "beginning",
    extra_dump_locations: list[str] | None = None,
    comb_ds_save: float | None = None,
):
    """

    Build a lattice-specific LUMEBmadModel from a shared implementation

    Parameters
    ----------
    spec : BmadModelSpec
        Specification for the Bmad model to be built.
    start_element : str
        Name of the starting element in the lattice.
    end_element : str
        Name of the ending element in the lattice.
    track_beam : bool
        Whether to enable beam tracking.
    custom_beam_path : str | None
        Path to a custom openPMD ParticleGroup HDF5 file, if any.
    custom_tao_commands : list[str] | None, optional
        List of custom Tao commands to apply, by default None.
    custom_aliases : dict[str, str] | None, optional
        Dictionary of custom element aliases, by default None.
    pv_name_overrides : dict[str, dict[str, str]] | None, optional
        Mapping of element name -> {attr suffix: full PV name} used to
        hard-code PV names that don't follow the standard alias-based
        naming, by default None.
    end_mode : str, optional
        Mode for determining the end of the lattice slice, by default "end".
    start_mode : str, optional
        Mode for determining the start of the lattice slice, by default "beginning".
    extra_dump_locations : list[str] | None, optional
        Elements besides the screens at which the tracked beam is saved and published as
        ``<element>_beam``, by default None.
    comb_ds_save : float | None, optional
        Spacing in metres of the tracked-beam statistics along s (``comb:*``). None keeps
        lume-bmad's default of 0.1 m. Coarser spacing makes tracking cheaper: at 1 m a
        1.5 km line tracks in about half the time.


    """

    _check_optional_modules(
        [
            "pytao",
            "lume_bmad.model",
            "beamphysics.interfaces.bmad",
            "virtual_accelerator.bmad.variables",
        ],
        feature=spec.feature,
        extra="bmad",
    )

    from pytao import Tao
    from lume_bmad.model import LUMEBmadModel
    from beamphysics import ParticleGroup

    lattice_root = os.environ[spec.lattice_env_var]
    init_file = os.path.join(lattice_root, spec.tao_init_relpath)
    tao = Tao(f"-init {init_file} -noplot -slice_lattice {start_element}:{end_element}")

    # modify the end element if end_mode is "beginning"
    if end_mode not in ["beginning", "end"]:
        raise ValueError(f"Invalid end_mode: {end_mode}. Must be 'beginning' or 'end'.")

    if end_mode == "beginning":
        # stop tao at second to last element
        element_list = tao.lat_list("*", "ele.name")
        end_element = element_list[element_list.index(end_element) - 1]
        tao = Tao(
            f"-init {init_file} -noplot -slice_lattice {start_element}:{end_element}"
        )

    # modify the start element if start_mode is "end"
    if start_mode not in ["beginning", "end"]:
        raise ValueError(
            f"Invalid start_mode: {start_mode}. Must be 'beginning' or 'end'."
        )

    if start_mode == "end":
        element_list = tao.lat_list("*", "ele.name")
        start_element = element_list[element_list.index(start_element) + 1]
        tao = Tao(
            f"-init {init_file} -noplot -slice_lattice {start_element}:{end_element}"
        )

    # set tracking start
    tao.cmd(f"set beam track_start = {start_element}")

    # apply any custom tao commands (e.g. for setting up custom aliases or other tao configuration needed for the model)
    if custom_tao_commands is not None:
        for cmd in custom_tao_commands:
            tao.cmd(cmd)

    # handle custom aliases if provided
    if custom_aliases is not None:
        for element, alias in custom_aliases.items():
            try:
                tao.cmd(f"set ele {element} alias = {alias}")
            except Exception as e:
                logger.warning(f"Failed to set custom alias for element {element}: {e}")

    # get screen configuration for the model based on the provided spec
    config_path = Path(__file__).parent / ".." / "utils" / spec.profmon_config_filename
    with config_path.open("r", encoding="utf-8") as f:
        screen_config_dict = yaml.safe_load(f)

    # get variables for all elements in the lattice based on the element attribute mapping and screen configuration for the model
    variables = get_variables(
        tao, get_element_attr_mapping(), screen_config_dict, pv_name_overrides
    )

    # get list of screens that are present in the lattice
    element_types = get_all_element_types(tao)
    active_screens = tuple(
        element
        for element, element_type in element_types.items()
        if element_type == "Screen"
    )

    # create LUMEBmadModel with the Tao instance, variables, and active screens for beam dumping
    dump_locations = list(active_screens)
    for element in extra_dump_locations or []:
        if element not in dump_locations:
            dump_locations.append(element)
    model = LUMEBmadModel(
        tao=tao,
        action_variables=variables,
        dump_locations=dump_locations,
        **({} if comb_ds_save is None else {"comb_ds_save": comb_ds_save}),
    )

    # if tracking is enabled, set up the beam in the model based on the provided custom beam path or default beam path in the spec
    if track_beam:
        if custom_beam_path is not None:
            particles = ParticleGroup(h5=Path(custom_beam_path).expanduser())
        elif (
            spec.default_track_start is not None
            and spec.default_beam_relpath is not None
            and start_element == spec.default_track_start
        ):
            particles = ParticleGroup(
                h5=Path(__file__).parent / spec.default_beam_relpath
            )

        else:
            warnings.warn(
                "track_beam=True for start_element "
                f"!= {spec.default_track_start} without providing custom_beam_path; "
                "using a single reference particle at the origin"
            )
            reference = tao.ele_orbit("BEGINNING")
            particles = ParticleGroup(
                data={
                    "x": [0.0],
                    "px": [0.0],
                    "y": [0.0],
                    "py": [0.0],
                    "z": [0.0],
                    "pz": [reference["p0c"]],
                    "t": [0.0],
                    "weight": [5e-12],
                    "status": [1],
                    "species": reference["species"].lower(),
                }
            )

        # Do not track the old beam before the model installs the new particles.
        model.tao.cmd("set global lattice_calc_on = F")
        model.tao.cmd("set global track_type = beam")
        model.initial_particles = particles

    return model
