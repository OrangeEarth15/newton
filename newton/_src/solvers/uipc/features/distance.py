# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Distance joints whose distance has a range or one bound (:ref:`uipc-distance-joints`).

libuipc's stitch holds one distance. libuipc-warp's extension ``uipc_warp.ext.joints`` has a stitch free inside a
range: a distance joint whose bounds are a range, or one bound (a negative bound is none), is a ``RangeStitches`` stitch
between the origins of its joint frames, free inside the range and held to it by Newton's linear spring of a limit,
DOF 0's ``joint_limit_ke``, as SolverUIPC takes every limit, with ``joint_limit_kd`` past it.

``joints._map_joints`` offers such a joint here (``take_distance``) and builds, drives and stores nothing of it: the
stitches are made for every engine (``engine_inputs``), their terms written at every step (``prepare``), and they give
``BODY_PARENT_F`` their terms (``parent_terms``). A distance whose lower bound is above its upper is refused, and so is
what a distance joint does not take of its degrees of freedom (``joint_refusal``). The other hooks are those of
``features`` (its docstring).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import warp as wp

from newton import MAXVAL, JointTargetMode, JointType, ModelFlags

if TYPE_CHECKING:
    from newton import Control, Model, State

    from ..joints import _JointDofs
    from ..solver_uipc import SolverUIPC

# Newton's default joint_velocity_limit, which bounds nothing
_VELOCITY_LIMIT = 1.0e6
# a distance joint's upper bound that is none
_NO_BOUND = wp.constant(wp.float64(MAXVAL))
# the DOF flags of notify_model_changed that change a distance joint's bounds
_DOF_FLAGS = (
    ModelFlags.JOINT_DOF_PROPERTIES
    | ModelFlags.JOINT_DOF_FORCE_PROPERTIES
    | ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES
    | ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES
)


def take_distance(model: Model, joint: int, lower, upper) -> None:
    """Take the distance joint ``joint``, whose distance has the range ``[lower, upper]`` (a negative bound is none),
    or ``NotImplementedError`` for a lower bound above the upper."""
    if lower >= 0.0 and upper >= 0.0 and lower > upper:
        raise NotImplementedError(
            f"SolverUIPC: the DISTANCE joint {joint} bounds its distance to [{float(lower)!r}, {float(upper)!r}], the "
            "lower bound above the upper; make the lower bound at most the upper, or negative for none."
        )


# ---------------------------------------------------------------- kernels
@wp.kernel
def _range_terms(
    joints: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_enabled: wp.array[wp.bool],
    limit_lower: wp.array[wp.float32],
    limit_upper: wp.array[wp.float32],
    limit_ke: wp.array[wp.float32],
    limit_kd: wp.array[wp.float32],
    lower: wp.array[wp.float64],
    upper: wp.array[wp.float64],
    stiffness: wp.array[wp.float64],
    damping: wp.array[wp.float64],
):
    """The range of distance joint ``k`` (``joints[k]``) for the next step (:ref:`uipc-distance-joints`): its DOF 0's
    bounds, 0 for a negative lower one and ``MAXVAL`` for a negative upper one; the limit's ``joint_limit_ke``, and
    ``joint_limit_kd`` past it; nothing for a disabled joint or one whose bounds are both negative."""
    k = wp.tid()
    j = joints[k]
    d = joint_qd_start[j]
    zero = wp.float64(0.0)
    a = wp.float64(limit_lower[d])
    b = wp.float64(limit_upper[d])
    lo = wp.where(a >= zero, a, zero)
    hi = wp.where(b >= zero, b, _NO_BOUND)
    ke = wp.float64(limit_ke[d])
    on = joint_enabled[j] and ke > zero and (a >= zero or b >= zero)
    lower[k] = lo
    upper[k] = hi
    stiffness[k] = wp.where(on, ke, zero)
    damping[k] = wp.where(on, wp.float64(limit_kd[d]), zero)


# ---------------------------------------------------------------- the plan of a solve
@dataclass
class _Ranges:
    """The distance joints with a range of a solve: the joint of every stitch (``joints``, ``rows``), the bodies of
    its two ends (-1 for the world) and the origins of its joint frames in their frames; ``stitches``, the
    ``RangeStitches`` of the last engine made."""

    joints: np.ndarray
    rows: wp.array
    pairs: np.ndarray
    points: np.ndarray
    stitches: object = None


def _range_joints(model: Model) -> np.ndarray:
    """The distance joints of ``model`` whose bounds are a range or one bound: those ``joints._map_joints`` offers."""
    if model.joint_count == 0:
        return np.zeros(0, np.int64)
    distance = np.flatnonzero(model.joint_type.numpy() == int(JointType.DISTANCE))
    first = model.joint_qd_start.numpy()[distance]
    lo, hi = model.joint_limit_lower.numpy()[first], model.joint_limit_upper.numpy()[first]
    return distance[((lo >= 0.0) | (hi >= 0.0)) & (lo != hi)]


def _planned(solver: SolverUIPC) -> _Ranges | None:
    """The distance ranges of the solve, None where it has none or was not built."""
    return solver._features.distance


def build(solver: SolverUIPC, scene) -> None:
    """Plan the distance joints with a range (``_Ranges``): the bodies of their two ends and their frames' origins in
    the bodies' frames, from the model's joint frames."""
    model, device = solver.model, solver.model.device
    solver._features.distance = None
    if model.joint_count == 0:
        return
    joints = _range_joints(model)
    if not len(joints):
        return
    parent, child = model.joint_parent.numpy(), model.joint_child.numpy()
    X_p, X_c = model.joint_X_p.numpy().astype(np.float64), model.joint_X_c.numpy().astype(np.float64)
    pairs = np.stack([np.where(parent[joints] >= 0, parent[joints], -1), child[joints]], axis=1)
    points = np.stack([X_p[joints, :3], X_c[joints, :3]], axis=1)  # the parent's in the world for -1
    solver._features.distance = _Ranges(
        joints, wp.array(joints.astype(np.int32), dtype=wp.int32, device=device), pairs, points
    )


def engine_inputs(solver: SolverUIPC, inputs: dict) -> None:
    """The distance ranges' element groups of an engine made from the scene."""
    ranges = _planned(solver)
    if ranges is None:
        return
    from uipc_warp.ext import joints as ext  # noqa: PLC0415 (libuipc-warp is imported lazily)

    ranges.stitches = ext.RangeStitches(
        ranges.pairs, 0.0, 0.0, 0.0, inputs["affine_bodies"], solver.model.device, points=ranges.points
    )
    inputs["elements"] += ranges.stitches.groups


def _write_terms(solver: SolverUIPC, control: Control, dt: float) -> None:
    """The ranges of the distance joints for the next step, on the device."""
    model = solver.model
    ranges = _planned(solver)
    s = ranges.stitches
    wp.launch(
        _range_terms,
        len(ranges.joints),
        inputs=[
            ranges.rows,
            model.joint_qd_start,
            model.joint_enabled,
            model.joint_limit_lower,
            model.joint_limit_upper,
            model.joint_limit_ke,
            model.joint_limit_kd,
        ],
        outputs=[s.lower, s.upper, s.limit_ke, s.limit_kd],
        device=model.device,
    )


def prepare(solver: SolverUIPC, state_in: State, control: Control, dt: float) -> None:
    """The step's ranges."""
    if _planned(solver) is not None:
        _write_terms(solver, control, dt)


def notify(solver: SolverUIPC, flags: ModelFlags | int) -> bool:
    """A distance joint that gains or loses its range (a DOF flag) needs the solve built again."""
    model = solver.model
    if flags & _DOF_FLAGS and model.joint_count:
        ranges = _planned(solver)
        planned = np.zeros(0, np.int64) if ranges is None else ranges.joints
        return not np.array_equal(_range_joints(model), planned)
    return False


def parent_terms(solver: SolverUIPC, engine) -> list:
    """The distance joints' range stitches of ``engine``, the engine being made, by stencil size, with the joint of
    every stitch."""
    ranges = _planned(solver)
    if ranges is None:
        return []
    return [(group, ranges.joints[group.rows]) for group in ranges.stitches.groups]


def joint_refusal(category: str, dofs: _JointDofs) -> tuple[int, str] | None:
    """What a distance joint does not take of its degrees of freedom: friction (``"friction"``), an armature
    (``"armature"``), gains, a passive spring or damping or a target mode other than NONE (``"drive"``), a limit on a
    degree of freedom other than the first, whose bounds are the distance (``"limit"``), and a velocity limit below
    Newton's default (``"velocity"``). A distance joint's ``joint_q``, ``joint_qd`` and ``joint_f`` are a free joint's;
    it holds a distance and has no coordinate for a drive to act on."""
    distance = dofs.joint_type[dofs.joint] == int(JointType.DISTANCE)
    if not distance.any():
        return None
    remedy = "SolverUIPC holds the distance of a distance joint and nothing else of it"
    if category == "friction":
        friction = dofs.value("joint_friction")
        return dofs.refusal(
            np.flatnonzero(distance & (friction != 0.0)),
            lambda d: f"joint_friction {float(friction[d])!r}",
            f"set it to 0. {remedy}",
        )
    if category == "armature":
        armature = dofs.value("joint_armature")
        return dofs.refusal(
            np.flatnonzero(distance & (armature != 0.0)),
            lambda d: f"joint_armature {float(armature[d])!r}",
            f"set it to 0. {remedy}",
        )
    if category == "drive":
        ke, kd = dofs.value("joint_target_ke"), dofs.value("joint_target_kd")
        ks, c = dofs.value("joint_stiffness"), dofs.value("joint_damping")
        model = dofs.model
        mode = model.joint_target_mode.numpy() if model.joint_target_mode is not None else np.zeros(len(ke), np.int32)
        actuated = np.isin(
            mode,
            [int(m) for m in (JointTargetMode.POSITION, JointTargetMode.VELOCITY, JointTargetMode.POSITION_VELOCITY)],
        )

        def drive(d: int) -> str:
            if actuated[d]:
                return f"the target mode {JointTargetMode(int(mode[d])).name}"
            return (
                f"target_ke {float(ke[d])!r}, target_kd {float(kd[d])!r}, stiffness {float(ks[d])!r} "
                f"and damping {float(c[d])!r}"
            )

        driven = actuated | (ke != 0.0) | (kd != 0.0) | (ks != 0.0) | (c != 0.0)
        return dofs.refusal(
            np.flatnonzero(distance & driven),
            drive,
            "set the gains, stiffness and damping to 0 and the target mode to NONE, and apply forces through "
            f"Control.joint_f. {remedy}",
        )
    if category == "limit":
        lo, hi = dofs.value("joint_limit_lower"), dofs.value("joint_limit_upper")
        limit_k = dofs.value("joint_limit_ke")
        limited = ((lo > -MAXVAL) | (hi < MAXVAL)) & (limit_k > 0.0)
        limited[dofs.qd_start[:-1][dofs.joint_type == int(JointType.DISTANCE)]] = False  # the bounds of the distance
        return dofs.refusal(
            np.flatnonzero(distance & limited),
            lambda d: f"the limits [{float(lo[d])!r}, {float(hi[d])!r}] with limit_ke {float(limit_k[d])!r}",
            f"set limit_ke to 0, or the bounds to -MAXVAL and MAXVAL. {remedy}; the bounds of its first degree of "
            "freedom are the distance's",
        )
    if category == "velocity":
        velocity = dofs.value("joint_velocity_limit")
        return dofs.refusal(
            np.flatnonzero(distance & (velocity < _VELOCITY_LIMIT)),
            lambda d: f"joint_velocity_limit {float(velocity[d])!r}",
            f"raise it to {_VELOCITY_LIMIT:g}, Newton's default. {remedy}",
        )
    return None
