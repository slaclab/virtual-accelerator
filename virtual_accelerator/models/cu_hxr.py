from copy import copy
import os

from lume.staged_model import StagedModel

from virtual_accelerator.models.staged import SelectiveStagedModel

IMPACT_GROUP_PV_MAPPING = {
    "group:L0A_phase": {"pv": "ACCL:IN20:300:L0A_PDES", "element": "L0A_entrance"},
    "group:L0B_phase": {"pv": "ACCL:IN20:400:L0B_PDES", "element": "L0B_entrance"},
    "group:L0A_scale": {
        "pv": "ACCL:IN20:300:L0A_ADES",
        "scale": 1e6,
        "element": "L0A_entrance",
    },
    "group:L0B_scale": {
        "pv": "ACCL:IN20:400:L0B_ADES",
        "scale": 1e6,
        "element": "L0B_entrance",
    },
    "group:GUN_phase": {"pv": "GUN:IN20:1:GN1_PDES", "element": "GUN"},
    "group:GUN_scale": {"pv": "GUN:IN20:1:GN1_ADES", "scale": 1e6, "element": "GUN"},
}

IMPACT_ELEMENT_PV_MAPPING = {
    "SOL1": "SOLN:IN20:121",
    "SQ01": "QUAD:IN20:122",
    "CQ01": "QUAD:IN20:121",
    "YAG01": "YAGS:IN20:211",  # commented out in Impact-T file (inactive)
    "YAG02": "YAGS:IN20:241",
    "YAG03": "YAGS:IN20:351",
    "QA01": "QUAD:IN20:361",
    "QA02": "QUAD:IN20:371",
    "QE01": "QUAD:IN20:425",
    "QE02": "QUAD:IN20:441",
    "QE03": "QUAD:IN20:511",
    "QE04": "QUAD:IN20:525",
    "OTR1": "OTRS:IN20:541",
    "OTR2": "OTRS:IN20:571",
}

# the lattice alias for TCAV0 doesn't match the real PVs, so these are hard-coded
BMAD_PV_OVERRIDES = {
    "TCAV0": {
        "ADES": "TCAV:IN20:490:TC0_ADES",
        "AREQ": "TCAV:IN20:490:TC0_AREQ",
        "AFBENB": "TCAV:IN20:490:TC0_AMPL_FB",
        "AFBST": "TCAV:IN20:490:TC0_AMPL_FB",
        "AMPL_W0CH0": "TCAV:IN20:490:TC0_ADES",
        "MODECFG": "KLYS:LI20:51:BEAMCODE1_TCTL",
        "PDES": "TCAV:IN20:490:TC0_PDES",
        "PRE": "TCAV:IN20:490:TC0_PDES",
        "PACT_AVGNT": "TCAV:IN20:490:TC0_PDES",
        "PFBENB": "TCAV:IN20:490:TC0_PHAS_FB",
        "PFBST": "TCAV:IN20:490:TC0_PHAS_FB",
        "RF_ENABLE": "KLYS:LI20:51:BEAMCODE1_TCTL",
    }
}


def get_cu_hxr_bmad_model(
    start_element="OTR2",
    end_element="END",
    track_beam=False,
    custom_beam_path=None,
    end_mode="end",
    start_mode="beginning",
    wakes=False,
    extra_dump_locations=None,
    comb_ds_save=None,
):
    """
    Get the LUMEBmadModel for the CU_HXR lattice from OTR2 to END.

    Parameters
    -------------
    start_element: str, optional
        The starting element for the model. Default is "OTR2".
    end_element: str, optional
        The ending element for the model. Default is "END".
    track_beam: bool, optional
        Whether to enable beam tracking in the model. Default is False.
    custom_beam_path: str, optional
        Path to custom beam file for tracking. If None, will use default design beam. Default is None.
    end_mode: str, optional
        The mode for determining the end of the lattice element. Must be either "beginning" or "end". Default is "end".
    start_mode: str, optional
        The mode for determining the start of the lattice element. Must be either "beginning" or "end". Default is "beginning".
    wakes: bool, optional
        Whether to turn on short- and long-range wakefields in Bmad. Default is False.
    extra_dump_locations: list[str], optional
        Elements besides the screens at which the tracked beam is published as
        ``<element>_beam``. Default is None.
    comb_ds_save: float, optional
        Spacing in metres of the tracked-beam statistics along s. Default is None,
        lume-bmad's 0.1 m.


    Returns
    -------
    LUMEBmadModel
        Instance of the LUMEBmadModel for the CU_HXR lattice.
    """

    from virtual_accelerator.bmad.factory import BmadModelSpec, build_bmad_model

    spec = BmadModelSpec(
        feature="CU HXR Bmad model",
        lattice_env_var="LCLS_LATTICE",
        tao_init_relpath="bmad/models/cu_hxr/tao.init",
        profmon_config_filename="cu_hxr_profmon_info.yaml",
        default_beam_relpath="bmad_set_beam2000_pg.h5",
        default_track_start="OTR2",
    )
    wake_flag = "true" if wakes else "false"
    return build_bmad_model(
        spec=spec,
        start_element=start_element,
        end_element=end_element,
        track_beam=track_beam,
        custom_beam_path=custom_beam_path,
        end_mode=end_mode,
        start_mode=start_mode,
        custom_tao_commands=[
            f"set bmad_com lr_wakes_on={wake_flag}",
            f"set bmad_com sr_wakes_on={wake_flag}",
        ],
        pv_name_overrides=BMAD_PV_OVERRIDES,
        extra_dump_locations=extra_dump_locations,
        comb_ds_save=comb_ds_save,
    )


def get_cu_hxr_injector_surrogate_model(
    n_particles: int = 1000,
):
    """
    Get the surrogate model for the CU_HXR injector to OTR2.
    Parameters
    ----------
    n_particles: int
        Number of particles to simulate.
    """

    from virtual_accelerator.surrogates.injector_surrogate import InjectorSurrogate

    injector_surrogate = InjectorSurrogate(n_particles=n_particles)
    return injector_surrogate


# get lume model instances for each stage of the accelerator
def get_cu_hxr_staged_model(n_particles: int = 1000, **kwargs) -> StagedModel:
    """

    Parameters
    ----------
    n_particles: int
        Number of particles to simulate.
    **kwargs:
        Keyword arguments to be passed to the bmad LUMEModel instances as needed.

    Returns
    -------
    StagedModel
        Instance of the StagedModel for the CU_HXR lattice.
    """

    injector_surrogate = get_cu_hxr_injector_surrogate_model(n_particles=n_particles)
    cu_hxr_bmad_model = get_cu_hxr_bmad_model(
        track_beam=True, start_element="OTR2", **kwargs
    )

    staged_model = StagedModel([injector_surrogate, cu_hxr_bmad_model])

    return staged_model


# Quad settings from the start-to-end example notebook (Start-to-end-VA-example,
# matching_solutions/matched_quads_OTR2.json and matched_quads_HXR14BEG.json): QE01-QE04
# matched at OTR2 and the LTU quads matched into the undulator, both with Xopt. With the
# lattice design values the beam reaches HXR14BEG at over 10 um normalized emittance, far
# outside what the FEL surrogate was trained on.
S2E_MATCHED_QUADS = {
    "QUAD:IN20:425:BCTRL": -1.8166772665,
    "QUAD:IN20:441:BCTRL": 4.1631458578,
    "QUAD:IN20:511:BCTRL": 4.1613111364,
    "QUAD:IN20:525:BCTRL": -4.0724772852,
    "QUAD:LTUH:620:BCTRL": -48.0790887567,
    "QUAD:LTUH:640:BCTRL": 55.3606542455,
    "QUAD:LTUH:660:BCTRL": -48.1088438361,
    "QUAD:LTUH:680:BCTRL": 33.8206030518,
}

# Where the beam entering the undulator is published as a ParticleGroup. BEGUNDH is the
# start of the undulator hall, 4.4 m of drift before HXR14BEG, the first undulator cell in
# the cu_hxr lattice and the default `end_element`, which is published too.
S2E_DUMP_ELEMENTS = ("BEGUNDH",)


def _set_stage_defaults(staged_model: StagedModel, values: dict[str, float]) -> None:
    """Make `values` the default of the stage variables that own them, and apply them.

    A client that starts from defaults (lume-model-api writes every default on each
    evaluate) then gets the matched machine without sending anything. The BDES alias of a
    BCTRL is given the same default so the two still describe one control.
    """
    for model in staged_model.lume_model_instances:
        variables = model.supported_variables
        owned = {name: value for name, value in values.items() if name in variables}
        if not owned:
            continue
        for name, value in owned.items():
            variables[name].default_value = value
            alias = name.rsplit(":", 1)[0] + ":BDES"
            if alias in variables and not variables[alias].read_only:
                variables[alias].default_value = value
        model.set(owned)


def get_fast_cu_hxr_s2e_model(
    n_particles: int = 1000,
    end_element: str = "HXR14BEG",
    wakes: bool = True,
    matched_quads: dict[str, float] | None = S2E_MATCHED_QUADS,
    dump_elements: tuple[str, ...] = S2E_DUMP_ELEMENTS,
    comb_ds_save: float = 1.0,
    **kwargs,
) -> StagedModel:
    """
    Fast start-to-end test model: injector surrogate, Bmad to the undulator entrance, FEL
    Genesis surrogate.

    The cheapest stand-in for the Impact-T + Bmad + Genesis4 chain in the start-to-end
    example notebook: one surrogate replaces Impact-T and another replaces Genesis4.
    Each evaluate tracks the beam through the linac with wakes on, then predicts FEL output
    from the beam at `end_element`. See `get_cu_hxr_s2e_model` for the Impact-T version,
    which gives a realistic bunch at the undulator; the surrogate beam does not compress
    like the Impact-T one and lands outside the FEL surrogate's training range.

    Parameters
    ----------
    n_particles: int
        Number of particles to simulate.
    end_element: str
        Where the Bmad stage ends and the FEL stage reads the beam. Default is the start
        of the first undulator cell.
    wakes: bool
        Short- and long-range wakefields in the Bmad stage. Default is on, as in the
        notebook.
    matched_quads: dict, optional
        Quad settings made the model's defaults. Default is `S2E_MATCHED_QUADS` from the
        notebook; None keeps the lattice design values.
    dump_elements: tuple[str, ...], optional
        Elements where the tracked beam is published as ``<element>_beam``, besides the
        screens and `end_element`. Default is the start of the undulator hall.
    comb_ds_save: float, optional
        Spacing of the tracked-beam statistics along s. Default is 1 m, which halves
        the Bmad tracking time against lume-bmad's 0.1 m and still gives ~1500 points.
    **kwargs:
        Keyword arguments passed to the Bmad stage.

    Returns
    -------
    StagedModel
        Injector surrogate, Bmad and FEL surrogate stages, in that order, as a
        `SelectiveStagedModel` so a set() only re-runs the stages it touches.
    """
    from virtual_accelerator.surrogates.fel_genesis import FELGenesisSurrogate

    injector_surrogate = get_cu_hxr_injector_surrogate_model(n_particles=n_particles)
    cu_hxr_bmad_model = get_cu_hxr_bmad_model(
        start_element="OTR2",
        end_element=end_element,
        track_beam=True,
        wakes=wakes,
        extra_dump_locations=[*dump_elements, end_element],
        comb_ds_save=comb_ds_save,
        **kwargs,
    )
    fel_model = FELGenesisSurrogate()

    staged_model = SelectiveStagedModel(
        [injector_surrogate, cu_hxr_bmad_model, fel_model]
    )
    if matched_quads:
        _set_stage_defaults(staged_model, matched_quads)
    return staged_model


def get_cu_hxr_s2e_model(
    n_particles: int = 1000,
    end_element: str = "HXR14BEG",
    wakes: bool = True,
    matched_quads: dict[str, float] | None = S2E_MATCHED_QUADS,
    dump_elements: tuple[str, ...] = S2E_DUMP_ELEMENTS,
    comb_ds_save: float = 1.0,
    handoff_element: str = "YAG03",
    space_charge: bool = True,
    numprocs: int = 1,
    mpi_run: str | None = None,
    workdir: str | None = None,
    header: dict | None = None,
    **kwargs,
) -> StagedModel:
    """
    Start-to-end test model: Impact-T injector, Bmad to the undulator entrance, FEL
    Genesis surrogate.

    The chain from the start-to-end example notebook with the surrogate in place of
    Genesis4. Impact-T runs from the cathode to `handoff_element` on every evaluate, so
    this is about a minute per evaluate rather than seconds; `get_fast_cu_hxr_s2e_model` swaps the
    injector for the surrogate.

    Parameters
    ----------
    n_particles: int
        Number of particles to simulate.
    end_element: str
        Where the Bmad stage ends and the FEL stage reads the beam. Default is the start
        of the first undulator cell.
    wakes: bool
        Short- and long-range wakefields in the Bmad stage. Default is on, as in the
        notebook.
    matched_quads: dict, optional
        Quad settings made the model's defaults. Default is `S2E_MATCHED_QUADS` from the
        notebook; None keeps the lattice design values.
    dump_elements: tuple[str, ...], optional
        Elements where the tracked beam is published as ``<element>_beam``, besides the
        screens and `end_element`. Default is the start of the undulator hall.
    comb_ds_save: float, optional
        Spacing of the tracked-beam statistics along s. Default is 1 m, which halves
        the Bmad tracking time against lume-bmad's 0.1 m and still gives ~1500 points.
    handoff_element: str
        Last element of the Impact-T stage. The Bmad stage starts at the element after it.
    space_charge: bool
        Space charge in Impact-T. Default is on, as in the notebook.
    numprocs: int
        MPI ranks for Impact-T. With 1, Impact-T runs serially and `mpi_run` is unused.
    mpi_run: str, optional
        Template for the MPI launcher, e.g. "mpirun -n {nproc} {command_mpi}".
    workdir: str, optional
        Where Impact-T writes its run directories. Defaults to a system temp location.
    header: dict, optional
        Impact-T header overrides, e.g. {"Nx": 32, "Ny": 32, "Nz": 32}.
    **kwargs:
        Keyword arguments passed to the Bmad stage.

    Returns
    -------
    StagedModel
        Impact-T, Bmad and FEL surrogate stages, in that order, as a
        `SelectiveStagedModel` so a set() only re-runs the stages it touches.
    """
    from virtual_accelerator.surrogates.fel_genesis import FELGenesisSurrogate

    impact_model = get_cu_inj_impact_model(
        n_particles=n_particles,
        end_element=handoff_element,
        numprocs=numprocs,
        workdir=workdir,
        mpi_run=mpi_run,
        header=header,
        space_charge=space_charge,
    )
    cu_hxr_bmad_model = get_cu_hxr_bmad_model(
        start_element=handoff_element,
        start_mode="end",
        end_element=end_element,
        track_beam=True,
        wakes=wakes,
        extra_dump_locations=[*dump_elements, end_element],
        comb_ds_save=comb_ds_save,
        **kwargs,
    )
    fel_model = FELGenesisSurrogate()

    staged_model = SelectiveStagedModel([impact_model, cu_hxr_bmad_model, fel_model])
    if matched_quads:
        _set_stage_defaults(staged_model, matched_quads)
    return staged_model


def get_cu_hxr_cheetah_model(
    n_particles: int = 1000,
    start_element="otr2",
    end_element="enddmph_2",
    start_mode="beginning",
    end_mode="end",
):
    """
    Get the LUMECheetahModel for the CU_HXR lattice.

    Parameters
    ----------
    n_particles: int, optional
        Number of particles to simulate, by default 1000.
    start_element: str, optional
        Name of the starting element in the lattice, by default "otr2".
    end_element: str, optional
        Name of the ending element in the lattice, by default "enddmph_2".
    start_mode: str, optional
        Mode for determining the start of the lattice slice, by default "beginning".
    end_mode: str, optional
        Mode for determining the end of the lattice slice, by default "end".


    Returns
    -------
    LUMECheetahModel
        Instance of the LUMECheetahModel for the CU_HXR lattice.
    """
    import torch
    from cheetah.accelerator import Segment
    from cheetah.particles import ParticleBeam
    from lume_cheetah import LUMECheetahModel, CheetahSimulator
    from virtual_accelerator.cheetah.variables import get_variables_from_segment

    # Get path to beam distributions
    # beam_dist = os.environ.get(
    #    'BEAM_DISTRIBUTION',
    #    '/sdf/group/ad/sw/machine-learning/
    # Linac-Simulation-Server/simulation_server/beams'
    # )
    # Create Cheetah particle Beam from file

    incoming_beam = ParticleBeam.from_twiss(
        beta_x=torch.tensor(9.34),
        alpha_x=torch.tensor(-1.6946),
        emittance_x=torch.tensor(1e-7),
        beta_y=torch.tensor(9.34),
        alpha_y=torch.tensor(-1.6946),
        emittance_y=torch.tensor(1e-7),
        num_particles=n_particles,
        energy=torch.tensor(90e6),
    )
    incoming_beam.particle_charges = torch.tensor(1.0)

    # Get path to lattice files
    lcls_lattice = os.environ.get("LCLS_LATTICE")
    if lcls_lattice is None:
        raise ValueError("LCLS_LATTICE environment variable must be set")

    # Create lattice from file
    segment = Segment.from_lattice_json(
        os.path.join(lcls_lattice, "cheetah/nc_hxr.json")
    )

    # check start mode and end mode arguments
    if start_mode not in ["beginning", "end"]:
        raise ValueError(
            f"Invalid start_mode: {start_mode}. Must be 'beginning' or 'end'."
        )
    if end_mode not in ["beginning", "end"]:
        raise ValueError(f"Invalid end_mode: {end_mode}. Must be 'beginning' or 'end'.")

    # get subsegment
    segment = segment.subcell(
        start=start_element.lower(),
        end=end_element.lower(),
        include_start=start_mode == "beginning",
        include_end=end_mode == "end",
    )

    # Define the simulator using lattice and particle beam
    simulator = CheetahSimulator(
        segment=segment,
        initial_beam_distribution=incoming_beam,
    )

    # Get supported control system variables
    # for the model
    variables = get_variables_from_segment(segment)

    # Create model using action-based variable integration.
    model = LUMECheetahModel(
        simulator=simulator,
        action_variables=list(variables.values()),
    )

    return model


def get_cu_inj_impact_model(
    n_particles: int = 100,
    end_element="OTR2",
    include_end_element: bool = True,
    numprocs: int = 1,
    workdir: str | None = None,
    mpi_run: str | None = None,
    command_mpi: str | None = None,
    header: dict | None = None,
    space_charge: bool = False,
):
    from virtual_accelerator.impact.factory import (
        ImpactModelSpec,
        build_impact_model,
        get_actions_from_groups,
    )

    spec = ImpactModelSpec(
        lattice_env_var="LCLS_LATTICE",
        distgen_file="distgen/models/cu_inj/v0/distgen.yaml",
        impact_yaml_file="impact/models/cu_inj/v0/ImpactT.yaml",
        profmon_config_filename="cu_hxr_profmon_info.yaml",
        element_name_to_base_pv_mapping=IMPACT_ELEMENT_PV_MAPPING,
        n_particles=n_particles,
        numprocs=numprocs,
        workdir=workdir,
        mpi_run=mpi_run,
        command_mpi=command_mpi,
        header=header if header is not None else {},
        space_charge=space_charge,
        stop_location=end_element,
        include_stop_element=include_end_element,
    )
    model = build_impact_model(spec)

    # register custom actions for linac L0A and L0B sections
    group_actions = get_actions_from_groups(model.impact_model.simulator, spec)

    for action in group_actions:
        old_name = copy(action.name)
        action.name = IMPACT_GROUP_PV_MAPPING[old_name]["pv"]
        action.scale = IMPACT_GROUP_PV_MAPPING[old_name].get("scale", 1.0)

        if (
            IMPACT_GROUP_PV_MAPPING[old_name]["element"]
            in model.impact_model.simulator.ele
        ):
            model.register_impact_action_variable(action)

    return model
