"""A StagedModel that only re-runs the stages a set() actually touches."""

from typing import Any

from lume.staged_model import FinalParticlesMixIn, StagedModel


class SelectiveStagedModel(StagedModel):
    """
    StagedModel whose set() hands particles downstream only from a stage that ran.

    lume's StagedModel re-assigns every downstream stage's initial_particles on each
    set(), whether or not anything upstream changed. For a Bmad stage that assignment
    is a full re-track (the beam file is rewritten and Tao tracks again), so changing an
    FEL knob behind a 1.5 km Bmad line, or nothing at all, cost as much as a quad change.
    Here a stage receives new initial particles only when an upstream stage received
    values in this call, or itself received new particles. The result is the same
    state; only the redundant work goes away.
    """

    def _set(self, values: dict[str, Any]) -> None:
        self.coerce_evaluated_once()
        incoming_particles = None
        upstream_ran = False
        for i, model in enumerate(self.lume_model_instances):
            model_values = {
                k: v for k, v in values.items() if k in model.supported_variables
            }
            received_particles = (
                i > 0 and incoming_particles is not None and upstream_ran
            )
            if received_particles:
                model.initial_particles = incoming_particles
            if model_values:
                model.set(model_values)
            if isinstance(model, FinalParticlesMixIn):
                incoming_particles = model.final_particles
            upstream_ran = bool(model_values) or received_particles
