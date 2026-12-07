"""What-if replanning that stops where the answer stops reading.

X-CPS answers a what-if question by editing the scene and running the predictor and planner
again (`xcps.explain.counterfactual.replan.replan`) from the edit's frame to the scene's last
frame. Default mode then reads only the 2 s after the edit (`horizon_frames`: f+1 to f+20): the
plan change that picks the evaluated frame, the safety check, the behaviour comparison and the
attribution at the evaluated frame. On the short CARLA scenes the rest cost little; on a 120 s
nuPlan drive with hundreds of road users the predictor takes about 2.4 s a frame, so an edit at
5 s replanned some 1,150 frames (about 45 minutes) to use 21.

`replan` here runs the models for f to f+`HORIZON_FRAMES` only and keeps the edited scene's
carried outputs on every other frame, so the frames default mode reads are exactly the ones the
full replan gives. Its predictor (`run_predictor`) batches the road users instead of running
the network once per road user per frame. Every road user is still forecast: the what-if
evidence lists the forecasts of all road users observed at the evaluated frame (`_forecasts`),
not only the 19 the planner reads. Study-compat never replans (it reads the study's recorded runs), so it is
unaffected. `install()` puts it in place of the one the what-if answer calls; the X-CPS package
itself (`external/xcps-shared`) is left as it is.
"""

from __future__ import annotations

import numpy as np
import torch

from xcps.data.frames import positions_to_scene_frame, to_model_frame
from xcps.data.schema import FrameOutOfRange
from xcps.data.windows import agent_history, full_history
from xcps.explain.counterfactual.replan import HORIZON_FRAMES, model_outputs
from xcps.inference.outputs import ModelOutputs
from xcps.inference.run import run_planner


def run_predictor(scene, predictor, frames) -> dict[int, dict[int, np.ndarray]]:
    """`xcps.inference.run.run_predictor` with one batched network call per road-user type.

    The original calls the LSTM once per road user per frame (~2.4 s a frame on nu_01's hundreds
    of road users); here every (road user, frame) history of a type goes through it together.
    Same histories, same normalization and the same arithmetic per row as
    `AgentPredictor.predict`, so the forecasts agree with it to float32 rounding.
    """
    model_scene = to_model_frame(scene)
    rows: dict[str, list] = {}  # type -> [(agent id, frame, history)]
    for agent in scene.agents:
        for frame in frames:
            if full_history(scene, agent.track, frame):
                rows.setdefault(agent.type, []).append(
                    (agent.id, frame, agent_history(model_scene, agent.id, frame)))
    predictions: dict[int, dict[int, np.ndarray]] = {}
    for kind, entries in rows.items():
        if kind not in predictor.models:
            raise ValueError(f"unknown agent type {kind!r}; the known types are "
                             f"{', '.join(predictor.models)}")
        stats = predictor.stats[kind]
        features = np.stack([history for _, _, history in entries]).astype(np.float64)
        if not np.all(np.isfinite(features)):
            raise ValueError("history must hold finite numbers")
        features_norm = (features - stats.mean) / stats.std
        inputs = torch.tensor(features_norm, dtype=torch.float32, device=predictor.device)
        with torch.no_grad():
            delta = predictor.models[kind](inputs).cpu().numpy()
        paths = (delta + features_norm[:, -1:, :2]) * stats.pos_std + stats.pos_mean
        for (agent_id, frame, _), path in zip(entries, paths):
            predictions.setdefault(agent_id, {})[frame] = positions_to_scene_frame(scene, path)
    return predictions


def replan(ctx_edited, from_frame: int, *, planner=None, predictor=None,
           horizon: int = HORIZON_FRAMES) -> ModelOutputs:
    """`xcps...replan.replan`, with the models run again for `from_frame` to
    `from_frame + horizon` (or the scene's last frame) instead of to the scene's end."""
    scene = ctx_edited.scene
    if not 0 <= from_frame < scene.num_frames:
        raise FrameOutOfRange(
            f"frame {from_frame} is outside the scene's frames 0 to {scene.num_frames - 1}"
        )
    if planner is None:
        from xcps.models.planner import Planner

        planner = Planner.from_config()
    if predictor is None:
        from xcps.models.predictor import AgentPredictor

        predictor = AgentPredictor.from_config()
    # A default-mode context holds its outputs as `outputs`; reading them directly saves walking
    # every frame and road user through its accessors (~6 s on nu_01), which only copy them.
    carried = getattr(ctx_edited, "outputs", None)
    if not isinstance(carried, ModelOutputs):
        carried = model_outputs(ctx_edited)
    frames = range(from_frame, min(from_frame + horizon, scene.num_frames - 1) + 1)
    new_predictions = run_predictor(scene, predictor, frames=frames)
    new_plan = run_planner(scene, new_predictions, planner, frames=frames)
    predictions = {}
    for agent in scene.agents:
        per_frame = {frame: p for frame, p in (carried.predictions or {}).get(agent.id, {}).items()
                     if frame not in frames}
        per_frame.update(new_predictions.get(agent.id, {}))
        if per_frame:
            predictions[agent.id] = per_frame
    plan = {frame: p for frame, p in carried.plan.items() if frame not in frames}
    plan.update(new_plan)
    return ModelOutputs(predictions=predictions, plan=plan, red_score=carried.red_score)


def install() -> None:
    """Make X-CPS's what-if answer replan with `replan` above (idempotent)."""
    from xcps.explain.answers import what_if

    what_if.replan = replan
