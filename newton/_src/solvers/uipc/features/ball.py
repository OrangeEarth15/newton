# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The drives, springs, damping, armature, friction, limits and velocity limits of ball joints and of free joints'
rotations (:ref:`uipc-ball`).

libuipc's ball joint holds the anchors only. libuipc-warp's ball terms (``uipc_warp.ext.ball.BallTerms``) add, per
axis of the parent's joint frame, a drive on the rotation vector of the joint's rotation, a spring toward a rest
rotation, limits of the rotation vector (as SolverKamino bounds a spherical joint), damping, an armature, friction and
a bound of the angular velocity on the rotation of the step, and the drive's effort limit. A BALL joint whose degrees of
freedom have a term (``joints._dof_terms``) gets them, and so does a FREE joint with a term on its rotation (DOFs 3 to
5), whose rotation is a ball joint's: from its degree of freedom ``a``, ``joint_target_ke``, ``joint_target_kd``,
``joint_stiffness``, ``joint_damping``, ``joint_armature``, ``joint_friction``, ``joint_effort_limit``, the limits
(``joint_limit_lower``, ``joint_limit_upper`` with Newton's linear spring ``joint_limit_ke`` and ``joint_limit_kd``,
as SolverUIPC takes every limit) and ``joint_velocity_limit`` (held with the joint's penalty, ``joint_strength_ratio``
times the mass of the bodies it joins that move), in Newton's units, read at every step, from its coordinates the
targets ``joint_target_q`` (a quaternion, of which the terms take the rotation vector, as SolverMuJoCo does) and
``joint_rest_q``, and from its degrees of freedom ``joint_target_qd``; ``joint_target_mode`` is not read, as for
revolute joints. Every step writes them on the device, so a captured step takes new values at its next replay. The
hooks are those of ``features`` (its docstring).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import warp as wp

from newton import JointType, ModelFlags

from ..kernels_forces import _EFFORT_BOUND
from ..rotations import _quat_to_matrix_np

if TYPE_CHECKING:
    from newton import Control, Model, State

    from ..solver_uipc import SolverUIPC

# Newton's default joint_velocity_limit, which bounds nothing
_VELOCITY_BOUND = wp.constant(wp.float64(1.0e6))


def _with_terms(model: Model, options) -> np.ndarray:
    """The BALL joints with a term on one of their degrees of freedom and the FREE joints with a term on one of their
    rotation's (``joints._dof_terms``), in their order."""
    from ..joints import _dof_terms, _free_with_terms  # noqa: PLC0415 (joints imports this module)

    if model.joint_count == 0:
        return np.zeros(0, np.int32)
    balls = np.flatnonzero(model.joint_type.numpy() == int(JointType.BALL))
    terms = _dof_terms(model, options)
    start = model.joint_qd_start.numpy()
    balls = [j for j in balls if terms[start[j] : start[j] + 3].any()]
    joints = np.concatenate([balls, _free_with_terms(model, options, "angular")]).astype(np.int32)
    return np.sort(joints)


@dataclass
class _State:
    """The ball joints and free joints' rotations with terms of a solve (``solver._features.ball``): the joints
    (``joints``, also on the device as ``rows``), the first degree of freedom of each one's rotation within the joint
    (``offset``: 0 for a ball joint, 3 for a free joint), their bodies (the parent, or the fixed body that stands for
    the world, and the child), their joint frames' rotations in the bodies' frames (parent's, child's), and the
    ``BallTerms`` of the last engine made from the scene (``terms``)."""

    joints: np.ndarray
    rows: wp.array
    offset: wp.array
    bodies: np.ndarray
    frames: tuple
    terms: object = None


def build(solver: SolverUIPC, scene) -> None:
    """The ball joints and free joints with terms on their rotation (``_with_terms``, ``_State``; None without one):
    their bodies and their joint frames in the bodies' frames."""
    model = solver.model
    solver._features.ball = None
    joints = _with_terms(model, solver._joint_options)
    if not len(joints):
        return
    parent, child = model.joint_parent.numpy(), model.joint_child.numpy()
    bodies = np.stack([np.where(parent[joints] >= 0, parent[joints], solver._joints.world_body), child[joints]], axis=1)
    free = model.joint_type.numpy()[joints] == int(JointType.FREE)
    X_p, X_c = model.joint_X_p.numpy().astype(np.float64), model.joint_X_c.numpy().astype(np.float64)
    device = model.device
    solver._features.ball = _State(
        joints=joints,
        rows=wp.array(joints, dtype=wp.int32, device=device),
        offset=wp.array(np.where(free, 3, 0).astype(np.int32), dtype=wp.int32, device=device),
        bodies=bodies,
        frames=tuple(np.array([_quat_to_matrix_np(q) for q in X[joints, 3:7]]) for X in (X_p, X_c)),
    )


def engine_inputs(solver: SolverUIPC, inputs: dict) -> None:
    """The ball terms of the joints with terms (``uipc_warp.ext.ball.BallTerms``), appended to ``inputs["elements"]``."""
    state = solver._features.ball
    if state is None:
        return
    from uipc_warp.ext.ball import BallTerms  # noqa: PLC0415 (libuipc-warp is imported lazily)

    terms = BallTerms(
        solver._scene.layout(), state.bodies, *state.frames, solver.model.device,
        affine_bodies=inputs["affine_bodies"], strength_ratio=solver._joint_strength_ratio,
    )  # fmt: skip
    inputs["elements"].append(terms)
    state.terms = terms


def _inputs(terms) -> tuple:
    """The inputs of libuipc-warp's ``BallTerms`` that a step writes, in the order of ``_ball_inputs``' outputs."""
    return (
        terms.target_ke, terms.target_q, terms.stiffness, terms.rest_q, terms.target_kd, terms.target_qd, terms.damping,
        terms.armature, terms.friction, terms.effort_limit, terms.limit_lower, terms.limit_upper, terms.limit_ke,
        terms.limit_kd, terms.velocity_limit,
    )  # fmt: skip


def parent_terms(solver: SolverUIPC, engine) -> list:
    """The ball terms of ``engine`` and the joint of each of their elements, for ``BODY_PARENT_F`` (``observables``):
    they are terms of the ball joint, whose wrench on its child they are part of."""
    state = solver._features.ball
    if state is None or state.terms is None:
        return []
    return [(state.terms, state.joints)]


@wp.func
def _rotation_vector(q: wp.array[wp.float32], i: int) -> wp.vec3d:
    """The principal rotation vector of the quaternion ``q[i : i + 4]`` (x, y, z, w), as SolverMuJoCo converts a ball
    joint's target (``_target_quat_to_axis_angle``), in float64; 0 for a quaternion of length 0."""
    x = wp.float64(q[i])
    y = wp.float64(q[i + 1])
    z = wp.float64(q[i + 2])
    w = wp.float64(q[i + 3])
    out = wp.vec3d()
    length = wp.sqrt(x * x + y * y + z * z + w * w)
    if length > wp.float64(1.0e-20):
        v = wp.vec3d(x, y, z) / length
        s = wp.length(v)
        if s > wp.float64(0.0):
            angle = wp.float64(2.0) * wp.atan2(s, w / length)
            if angle > wp.float64(wp.pi):
                angle = angle - wp.float64(2.0 * wp.pi)
            out = v * (angle / s)
    return out


@wp.func
def _axes(values: wp.array[wp.float32], d: int, on: bool) -> wp.vec3d:
    """``values[d : d + 3]`` in float64, 0 where ``values`` is None or the joint is disabled."""
    out = wp.vec3d()
    if values and on:
        out = wp.vec3d(wp.float64(values[d]), wp.float64(values[d + 1]), wp.float64(values[d + 2]))
    return out


@wp.kernel
def _ball_inputs(
    joints: wp.array[wp.int32],
    offset: wp.array[wp.int32],
    joint_q_start: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_enabled: wp.array[wp.bool],
    target_ke: wp.array[wp.float32],
    target_kd: wp.array[wp.float32],
    stiffness: wp.array[wp.float32],
    rest_q: wp.array[wp.float32],
    damping: wp.array[wp.float32],
    armature: wp.array[wp.float32],
    friction: wp.array[wp.float32],
    effort_limit: wp.array[wp.float32],
    limit_lower: wp.array[wp.float32],
    limit_upper: wp.array[wp.float32],
    limit_ke: wp.array[wp.float32],
    limit_kd: wp.array[wp.float32],
    velocity_limit: wp.array[wp.float32],
    velocity: int,
    target_q: wp.array[wp.float32],
    target_qd: wp.array[wp.float32],
    ke: wp.array[wp.vec3d],
    target: wp.array[wp.vec3d],
    ks: wp.array[wp.vec3d],
    rest: wp.array[wp.vec3d],
    kd: wp.array[wp.vec3d],
    target_velocity: wp.array[wp.vec3d],
    c: wp.array[wp.vec3d],
    a: wp.array[wp.vec3d],
    F: wp.array[wp.vec3d],
    bound: wp.array[wp.vec3d],
    lower: wp.array[wp.vec3d],
    upper: wp.array[wp.vec3d],
    s: wp.array[wp.vec3d],
    kl: wp.array[wp.vec3d],
    v_limit: wp.array[wp.vec3d],
):
    """The ball terms of joint ``joints[k]`` for the next step, from Newton's model and control, of the degrees of
    freedom of its rotation (from ``offset`` within the joint), in Newton's units: their gains, stiffness, damping,
    armature and friction (0 when the joint is disabled), the rotation vectors of its target and rest quaternions, its
    target velocities, its effort limits below Newton's default (infinite otherwise: no bound), its
    limits, Newton's linear spring ``joint_limit_ke``, with ``joint_limit_kd``, and with
    ``velocity`` its velocity limits below Newton's default, which the terms hold with the joint's penalty."""
    k = wp.tid()
    j = joints[k]
    d = joint_qd_start[j] + offset[k]
    i = joint_q_start[j] + offset[k]
    on = joint_enabled[j]
    ke[k] = _axes(target_ke, d, on)
    kd[k] = _axes(target_kd, d, on)
    ks[k] = _axes(stiffness, d, on)
    c[k] = _axes(damping, d, on)
    a[k] = _axes(armature, d, on)
    F[k] = _axes(friction, d, on)
    t = wp.vec3d()
    if target_q:
        t = _rotation_vector(target_q, i)
    target[k] = t
    r = wp.vec3d()
    if rest_q:
        r = _rotation_vector(rest_q, i)
    rest[k] = r
    target_velocity[k] = _axes(target_qd, d, True)
    inf = wp.float64(wp.inf)
    limit = wp.vec3d(inf, inf, inf)
    lo = wp.vec3d(-inf, -inf, -inf)
    hi = wp.vec3d(inf, inf, inf)
    sk = wp.vec3d()
    dk = wp.vec3d()
    vl = wp.vec3d(inf, inf, inf)
    for axis in range(3):
        value = wp.float64(effort_limit[d + axis])
        if value < _EFFORT_BOUND:
            limit[axis] = value
        if on:
            lo[axis] = wp.float64(limit_lower[d + axis])
            hi[axis] = wp.float64(limit_upper[d + axis])
            sk[axis] = wp.float64(limit_ke[d + axis])
            dk[axis] = wp.float64(limit_kd[d + axis])
            if velocity != 0 and wp.float64(velocity_limit[d + axis]) < _VELOCITY_BOUND:
                vl[axis] = wp.float64(velocity_limit[d + axis])
    bound[k] = limit
    lower[k] = lo
    upper[k] = hi
    s[k] = sk
    kl[k] = dk
    v_limit[k] = vl


def prepare(solver: SolverUIPC, state_in: State, control: Control, dt: float) -> None:
    """The ball terms of the step (``_ball_inputs``), on the device."""
    state = solver._features.ball
    if state is None or state.terms is None:
        return
    terms, model, options = state.terms, solver.model, solver._joint_options
    wp.launch(
        _ball_inputs,
        terms.n,
        inputs=[
            state.rows,
            state.offset,
            model.joint_q_start,
            model.joint_qd_start,
            model.joint_enabled,
            model.joint_target_ke,
            model.joint_target_kd,
            model.joint_stiffness,
            model.joint_rest_q,
            model.joint_damping,
            model.joint_armature,
            model.joint_friction,
            model.joint_effort_limit,
            model.joint_limit_lower,
            model.joint_limit_upper,
            model.joint_limit_ke,
            model.joint_limit_kd,
            model.joint_velocity_limit,
            int(options.velocity_limit),
            control.joint_target_q,
            control.joint_target_qd,
        ],
        outputs=list(_inputs(terms)),
        device=model.device,
    )


def masses_changed(solver: SolverUIPC, mass: np.ndarray) -> None:
    """New masses give the joints new penalties (``BallTerms.set_body_masses``)."""
    state = solver._features.ball
    if state is not None and state.terms is not None:
        state.terms.set_body_masses(mass[: len(state.terms.body_moving)])


def notify(solver: SolverUIPC, flags: ModelFlags | int) -> bool:
    """A ball joint or a free joint's rotation without terms when the solve was built that has one now (a flag of the
    joints' degrees of freedom) needs the solve built again with its terms (new masses are ``masses_changed``'s)."""
    state = solver._features.ball
    dof_flags = (
        ModelFlags.JOINT_DOF_PROPERTIES
        | ModelFlags.JOINT_DOF_FORCE_PROPERTIES
        | ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES
        | ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES
    )
    if not flags & dof_flags:
        return False
    planned = set() if state is None else set(state.joints.tolist())
    return not set(_with_terms(solver.model, solver._joint_options).tolist()) <= planned
