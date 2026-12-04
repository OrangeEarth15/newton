# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Revolute, prismatic and D6 joints of any axes, and the terms of free joints' translations (:ref:`uipc-d6-joints`).

libuipc-warp's D6 joints (``uipc_warp.ext.joints.D6Joints``) free any set of linear and angular axes, with Newton's
coordinates of them and the terms of a degree of freedom on every coordinate. ``joints._map_joints`` gives this module
every revolute and prismatic joint and every D6 joint of an axis (``take_d6``; a D6 joint of no axis is a fixed joint):

- a revolute or prismatic joint becomes a ``D6Joints`` element of one angular or linear axis, a D6 joint one of its
  axes, at its frames ``joint_X_p`` and ``joint_X_c``, holding what its axes do not free with a ball joint's penalty
  (``joint_strength_ratio`` times the mass of the bodies it joins that move, libuipc-warp's rule);
- a free joint with terms on its translation (``joints._free_with_terms``) becomes a ``D6Joints`` element of three
  linear axes x, y, z and three angular ones, whose angles take no terms: the ball module gives its rotation the ball
  joint's terms.

Every coordinate takes its degree of freedom's terms, read on the device at every step (``_d6_terms``), in Newton's
units, which libuipc-warp multiplies by the step's ``dt^2``: the drive's gains and targets (``joint_target_q`` at the
coordinate, ``joint_target_qd``), the passive spring toward ``joint_rest_q`` and damping, the armature, the friction,
the effort limit (below Newton's default 1e6), the limits, Newton's linear spring
``joint_limit_ke`` with ``joint_limit_kd`` past them, the velocity limit held with the
joint's penalty (below Newton's default, with ``joint_velocity_limits``), and ``joint_f``, a generalized force
on the coordinate; ``joint_target_mode`` is not read. A disabled joint holds and drives nothing (``enabled``).

``joint_q`` of these joints is the group's coordinates, its angles multi-turn; ``joint_qd`` the rates of
:func:`newton.eval_ik` (``_store_d6``), on axes that are not orthonormal those whose forward kinematics give the bodies'
velocities. A free joint keeps a free joint's ``joint_q``, ``joint_qd`` and ``joint_f``. The hooks are those of
``features`` (its docstring).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import warp as wp

from newton import JointType, ModelFlags

from ..kernels_forces import _EFFORT_BOUND, _drive_inputs
from ..kernels_state import _joint_point_velocity
from ..rotations import _quat_to_matrix_np

if TYPE_CHECKING:
    from newton import Control, Model, State
    from newton.solvers import SolverBase

    from ..solver_uipc import SolverUIPC

_INFINITY = wp.constant(wp.float64(np.inf))
# Newton's default joint_velocity_limit, which bounds nothing
_VELOCITY_BOUND = wp.constant(wp.float64(1.0e6))
# how far from perpendicular the middle of three angular axes may be to the other two, and how far from degenerate a
# set of axes must stay (libuipc-warp's d6_joint takes the same)
_AXIS_TOLERANCE = 1.0e-6
_DEGENERATE = 1.0e-3
# the DOF flags of notify_model_changed that change which free joints have terms
_DOF_FLAGS = (
    ModelFlags.JOINT_DOF_PROPERTIES
    | ModelFlags.JOINT_DOF_FORCE_PROPERTIES
    | ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES
    | ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES
)
_X3 = np.eye(3)


def take_d6(joint: int, linear: np.ndarray, angular: np.ndarray) -> None:
    """Take the D6 joint ``joint`` of the ``linear`` and ``angular`` axes (rows), or ``NotImplementedError`` for axes
    whose coordinates are not defined: linear axes that are not independent, two parallel angular axes, and three
    whose middle axis is not perpendicular to the other two or whose outer axes are parallel."""
    linear = np.asarray(linear, np.float64).reshape(-1, 3)
    angular = np.asarray(angular, np.float64).reshape(-1, 3)
    if len(linear) and np.linalg.svd(linear, compute_uv=False).min() < _DEGENERATE:
        raise NotImplementedError(
            f"SolverUIPC: the linear axes of the D6 joint {joint} are not independent; make them independent. The "
            "joint's coordinates along them are not defined."
        )
    a = angular / np.linalg.norm(angular, axis=1, keepdims=True) if len(angular) else angular
    if len(a) == 2 and np.linalg.norm(np.cross(a[0], a[1])) < _DEGENERATE:
        raise NotImplementedError(
            f"SolverUIPC: the two angular axes of the D6 joint {joint} are parallel; make them span a plane."
        )
    if len(a) == 3:
        if abs(a[0] @ a[1]) > _AXIS_TOLERANCE or abs(a[1] @ a[2]) > _AXIS_TOLERANCE:
            raise NotImplementedError(
                f"SolverUIPC: the middle of the three angular axes of the D6 joint {joint} is not perpendicular to the "
                "other two; make it so. Then every rotation has the three angles (Davenport's, Newton's for "
                "orthonormal axes); with other axes the joint reaches only some rotations, and holding it to them "
                "would take a limit of the angle between its outer axes, which SolverUIPC does not have."
            )
        if np.linalg.norm(np.cross(a[0], a[2])) < _DEGENERATE:
            raise NotImplementedError(
                f"SolverUIPC: the first and the last angular axes of the D6 joint {joint} are parallel, so the joint is "
                "at gimbal lock where its angles are 0; turn one of them."
            )


def _d6_joints(model: Model) -> np.ndarray:
    """The joints of ``model`` that this module takes: the revolute and prismatic joints and the D6 joints of an
    axis."""
    if model.joint_count == 0:
        return np.zeros(0, np.int64)
    joint_type = model.joint_type.numpy()
    dim = model.joint_dof_dim.numpy()
    d6 = (joint_type == int(JointType.D6)) & (dim.sum(axis=1) > 0)
    return np.flatnonzero(d6 | np.isin(joint_type, [int(JointType.REVOLUTE), int(JointType.PRISMATIC)]))


# ---------------------------------------------------------------- kernels
@wp.kernel
def _d6_terms(
    joints: wp.array[wp.int32],
    free: wp.array[wp.int32],
    start: wp.array[wp.int32],
    joint_q_start: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_enabled: wp.array[wp.bool],
    target_ke: wp.array[wp.float32],
    target_kd: wp.array[wp.float32],
    stiffness: wp.array[wp.float32],
    rest_q: wp.array[wp.float32],
    damping: wp.array[wp.float32],
    joint_armature: wp.array[wp.float32],
    joint_friction: wp.array[wp.float32],
    effort_limit: wp.array[wp.float32],
    limit_lower: wp.array[wp.float32],
    limit_upper: wp.array[wp.float32],
    limit_ke: wp.array[wp.float32],
    limit_kd: wp.array[wp.float32],
    velocity_limit: wp.array[wp.float32],
    velocity: int,
    target_q: wp.array[wp.float32],
    target_qd: wp.array[wp.float32],
    joint_f: wp.array[wp.float32],
    enabled: wp.array[wp.int32],
    ke_out: wp.array[wp.float64],
    target_out: wp.array[wp.float64],
    kd_out: wp.array[wp.float64],
    target_velocity_out: wp.array[wp.float64],
    ks_out: wp.array[wp.float64],
    rest_out: wp.array[wp.float64],
    damping_out: wp.array[wp.float64],
    armature_out: wp.array[wp.float64],
    friction_out: wp.array[wp.float64],
    effort_limit_out: wp.array[wp.float64],
    limit_lower_out: wp.array[wp.float64],
    limit_upper_out: wp.array[wp.float64],
    limit_ke_out: wp.array[wp.float64],
    limit_kd_out: wp.array[wp.float64],
    force_out: wp.array[wp.float64],
    velocity_limit_out: wp.array[wp.float64],
):
    """The terms of element ``e`` (joint ``joints[e]``) for the next step, per coordinate from its degree of freedom
    (module docstring), in Newton's units: whether the joint acts (``joint_enabled``), the drive's gains and targets,
    the passive spring and damping, the armature, the friction, the effort limit (below Newton's default 1e6; else
    none), the limits with Newton's ``joint_limit_ke`` and ``joint_limit_kd``,
    the velocity limit (below Newton's default, with ``velocity``) and ``joint_f``; the angles of a free joint
    (``free``) take nothing."""
    e = wp.tid()
    j = joints[e]
    on = joint_enabled[j]
    zero = wp.float64(0.0)
    enabled[e] = wp.where(on, 1, 0)
    for k in range(start[e + 1] - start[e]):
        c = start[e] + k
        d = joint_qd_start[j] + k
        i = joint_q_start[j] + k
        ke = zero
        target = zero
        kd = zero
        target_velocity = zero
        ks = zero
        rest = zero
        cd = zero
        armature = zero
        friction = zero
        bound = _INFINITY
        lower = -_INFINITY
        upper = _INFINITY
        k_l = zero
        kl = zero
        tau = zero
        v_limit = _INFINITY
        if not (free[e] != 0 and k >= 3):
            ke, kd, ks, cd, rest, target, target_velocity = _drive_inputs(
                d, i, target_ke, target_kd, stiffness, rest_q, damping, target_q, target_qd
            )
            armature = wp.float64(joint_armature[d])
            if joint_friction:
                friction = wp.float64(joint_friction[d])
            if wp.float64(effort_limit[d]) < _EFFORT_BOUND:
                bound = wp.float64(effort_limit[d])
            lower = wp.float64(limit_lower[d])
            upper = wp.float64(limit_upper[d])
            k_l = wp.float64(limit_ke[d])
            kl = wp.float64(limit_kd[d])
            if velocity != 0 and wp.float64(velocity_limit[d]) < _VELOCITY_BOUND:
                v_limit = wp.float64(velocity_limit[d])
            if joint_f and free[e] == 0:
                tau = wp.float64(joint_f[d])
        ke_out[c] = ke
        target_out[c] = target
        kd_out[c] = kd
        target_velocity_out[c] = target_velocity
        ks_out[c] = ks
        rest_out[c] = rest
        damping_out[c] = cd
        armature_out[c] = armature
        friction_out[c] = friction
        effort_limit_out[c] = bound
        limit_lower_out[c] = lower
        limit_upper_out[c] = upper
        limit_ke_out[c] = k_l
        limit_kd_out[c] = kl
        force_out[c] = tau
        velocity_limit_out[c] = v_limit


@wp.kernel
def _adopt_coordinates(
    joints: wp.array[wp.int32],
    free: wp.array[wp.int32],
    start: wp.array[wp.int32],
    joint_q_start: wp.array[wp.int32],
    joint_q: wp.array[wp.float32],
    written: wp.array[wp.float32],
    current: wp.array[wp.float64],
):
    """A D6 joint whose ``state_in.joint_q`` is not what the solver wrote takes it as the coordinates the next unwrap
    starts from (``compute_current_angles``), which therefore keeps the angles' turns."""
    e = wp.tid()
    if free[e] != 0:
        return
    i = joint_q_start[joints[e]]
    for k in range(start[e + 1] - start[e]):
        q = joint_q[i + k]
        if q != written[i + k]:
            current[start[e] + k] = wp.float64(q)


@wp.func
def _axis_turn(axis: wp.vec3, angle: wp.float32) -> wp.mat33:
    return wp.quat_to_matrix(wp.quat_from_axis_angle(axis, angle))


@wp.kernel
def _store_d6(
    joints: wp.array[wp.int32],
    free: wp.array[wp.int32],
    start: wp.array[wp.int32],
    current: wp.array[wp.float64],
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_dof_dim: wp.array2d[wp.int32],
    joint_q_start: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    joint_q: wp.array[wp.float32],
    joint_qd: wp.array[wp.float32],
    written: wp.array[wp.float32],
):
    """``joint_q`` and ``joint_qd`` of the D6 joint of element ``e``: its coordinates (``current``, the angles
    multi-turn), and the rates of :func:`newton.eval_ik`: of the linear axes ``l`` the velocity difference ``v`` of the
    joint frames' origins in the parent's joint frame resolved on them, ``(L^T L)^-1 L^T v`` (the projections on
    orthonormal axes), and of the angular axes the angular velocity difference ``w`` resolved on the axes carried by
    the angles before them, ``a_0``, ``R(a_0, q_0) a_1``, ``R(a_0, q_0) R(a_1, q_1) a_2`` (Newton's
    ``transform_3d_rotational_axes``), by least squares (the dual basis of three axes); ``written`` keeps the
    coordinates."""
    e = wp.tid()
    if free[e] != 0:
        return
    j = joints[e]
    p = joint_parent[j]
    c = joint_child[j]
    i = joint_q_start[j]
    d = joint_qd_start[j]
    lin = joint_dof_dim[j, 0]
    ang = joint_dof_dim[j, 1]
    for k in range(lin + ang):
        joint_q[i + k] = wp.float32(current[start[e] + k])
        written[i + k] = joint_q[i + k]
    X_wpj = joint_X_p[j]
    w_p = wp.vec3()
    if p >= 0:
        X_wpj = body_q[p] * X_wpj
        w_p = wp.spatial_bottom(body_qd[p])
    X_wcj = body_q[c] * joint_X_c[j]
    q_p = wp.transform_get_rotation(X_wpj)
    if lin > 0:
        x_p = wp.transform_get_translation(X_wpj)
        x_c = wp.transform_get_translation(X_wcj)
        v = wp.quat_rotate_inv(
            q_p,
            _joint_point_velocity(c, body_q, body_qd, body_com, x_c)
            - _joint_point_velocity(p, body_q, body_qd, body_com, x_p),
        )
        G = wp.mat33()
        b = wp.vec3()
        for r in range(lin):
            b[r] = wp.dot(joint_axis[d + r], v)
            for s in range(lin):
                G[r, s] = wp.dot(joint_axis[d + r], joint_axis[d + s])
        for r in range(lin, 3):
            G[r, r] = 1.0
        rates = wp.inverse(G) * b
        for r in range(lin):
            joint_qd[d + r] = rates[r]
    if ang > 0:
        w = wp.quat_rotate_inv(q_p, wp.spatial_bottom(body_qd[c]) - w_p)
        a0 = joint_axis[d + lin]
        a1 = wp.vec3()
        a2 = wp.vec3()
        if ang > 1:
            R0 = _axis_turn(a0, joint_q[i + lin])
            a1 = R0 * joint_axis[d + lin + 1]
            if ang > 2:
                a2 = R0 * _axis_turn(joint_axis[d + lin + 1], joint_q[i + lin + 1]) * joint_axis[d + lin + 2]
        A = wp.matrix_from_cols(a0, a1, a2)
        G = wp.transpose(A) * A
        for r in range(ang, 3):
            G[r, r] = 1.0
        rates = wp.inverse(G) * (wp.transpose(A) * w)
        for r in range(ang):
            joint_qd[d + lin + r] = rates[r]


# ---------------------------------------------------------------- the plan of a solve
@dataclass
class _State:
    """The revolute, prismatic and D6 joints and the free joints with terms on their translation of a solve
    (``solver._features.d6``, None without any): per element its joint (``joints``, also on the device as ``rows``),
    whether it is a free joint (``free``), the scene's bodies of its two sides, its frames' origins and rotations in
    their frames, its axes, its first coordinate in the group (``start``), the element of every joint (``element``,
    -1 for none) and the ``D6Joints`` of the last engine made (``group``)."""

    joints: np.ndarray
    rows: wp.array
    free: wp.array
    bodies: np.ndarray
    positions: np.ndarray  # (n, 2, 3)
    rotations: np.ndarray  # (n, 2, 3, 3)
    linear: list
    angular: list
    start: wp.array
    element: np.ndarray  # (joint_count,)
    free_joints: np.ndarray  # the free joints among joints, which decide a rebuild (notify)
    group: object = None


def element_of(solver: SolverUIPC) -> np.ndarray:
    """(joint_count,) the element of every joint in the D6 group, -1 for a joint of no element."""
    state = solver._features.d6
    return np.full(solver.model.joint_count, -1, np.int64) if state is None else state.element


def _free_joints(solver: SolverUIPC) -> np.ndarray:
    from ..joints import _free_with_terms  # noqa: PLC0415 (joints imports this module)

    return _free_with_terms(solver.model, solver._joint_options, "linear")


def build(solver: SolverUIPC, scene) -> None:
    """Plan the D6 joints and the free joints with terms on their translation (``_State``)."""
    model, device = solver.model, solver.model.device
    solver._features.d6 = None
    if model.joint_count == 0:
        return
    d6, free = _d6_joints(model), _free_joints(solver)
    joints = np.concatenate([d6, free]).astype(np.int64)
    if not len(joints):
        return
    parent, child = model.joint_parent.numpy(), model.joint_child.numpy()
    X_p, X_c = model.joint_X_p.numpy().astype(np.float64), model.joint_X_c.numpy().astype(np.float64)
    qd_start, dim = model.joint_qd_start.numpy(), model.joint_dof_dim.numpy()
    axis = model.joint_axis.numpy().astype(np.float64)
    bodies = np.stack([np.where(parent[joints] >= 0, parent[joints], solver._joints.world_body), child[joints]], axis=1)
    linear, angular, counts = [], [], []
    for j in joints:
        if model.joint_type.numpy()[j] == int(JointType.FREE):
            lin, ang = _X3, _X3
        else:
            s, nl, na = int(qd_start[j]), int(dim[j, 0]), int(dim[j, 1])
            lin, ang = axis[s : s + nl], axis[s + nl : s + nl + na]
        linear.append(lin)
        angular.append(ang)
        counts.append(len(lin) + len(ang))
    rotations = np.stack(
        [np.array([_quat_to_matrix_np(X[j, 3:7]) for j in joints]) for X in (X_p, X_c)], axis=1
    )  # (n, 2, 3, 3)
    flags = np.zeros(len(joints), np.int32)
    flags[len(d6) :] = 1
    element = np.full(model.joint_count, -1, np.int64)
    element[d6] = np.arange(len(d6))
    solver._features.d6 = _State(
        joints=joints,
        rows=wp.array(joints.astype(np.int32), dtype=wp.int32, device=device),
        free=wp.array(flags, dtype=wp.int32, device=device),
        bodies=bodies,
        positions=np.stack([X_p[joints, :3], X_c[joints, :3]], axis=1),
        rotations=rotations,
        linear=linear,
        angular=angular,
        start=wp.array(np.concatenate([[0], np.cumsum(counts)]).astype(np.int32), dtype=wp.int32, device=device),
        element=element,
        free_joints=free,
    )


def engine_inputs(solver: SolverUIPC, inputs: dict) -> None:
    """The D6 joints' element group of an engine made from the scene (``uipc_warp.ext.joints.D6Joints``), its penalty
    ``joint_strength_ratio`` times the masses of the bodies a joint joins that move."""
    state = solver._features.d6
    if state is None:
        return
    from uipc_warp.ext.joints import D6Joints  # noqa: PLC0415 (libuipc-warp is imported lazily)

    p, R = state.positions, state.rotations
    group = D6Joints(
        state.bodies, p[:, 0], p[:, 1], R[:, 0], R[:, 1], state.linear, state.angular, inputs["affine_bodies"],
        solver.model.device, strength_ratio=solver._joint_strength_ratio,
    )  # fmt: skip
    state.group = group
    inputs["elements"].append(group)


def _write_terms(solver: SolverUIPC, control: Control, dt: float) -> None:
    """The terms of the D6 joints for the next step, on the device (``_d6_terms``)."""
    model, options, state = solver.model, solver._joint_options, solver._features.d6
    g = state.group
    wp.launch(
        _d6_terms,
        len(state.joints),
        inputs=[
            state.rows,
            state.free,
            state.start,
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
            control.joint_f,
        ],
        outputs=[
            g.enabled, g.target_ke, g.target_q, g.target_kd, g.target_qd, g.stiffness, g.rest_q, g.damping,
            g.armature, g.friction, g.effort_limit, g.limit_lower, g.limit_upper, g.limit_ke, g.limit_kd, g.force,
            g.velocity_limit,
        ],
        device=model.device,
    )  # fmt: skip


def prepare(solver: SolverUIPC, state_in: State, control: Control, dt: float) -> None:
    """The step's terms; the coordinates at the step's start: those of the bodies' state just loaded, the angles
    unwrapped against the angles they had, or against ``state_in.joint_q`` where that is not what the solver wrote."""
    state = solver._features.d6
    if state is None:
        return
    group, model = state.group, solver.model
    if state_in.joint_q is not None:
        wp.launch(
            _adopt_coordinates,
            len(state.joints),
            inputs=[
                state.rows,
                state.free,
                state.start,
                model.joint_q_start,
                state_in.joint_q,
                solver._joints.q_written,
            ],
            outputs=[group.current],
            device=model.device,
        )
    group.compute_current_angles(solver._engine.vm.x)
    _write_terms(solver, control, dt)


def finish(solver: SolverUIPC, state_out: State, observables: SolverBase.Observables | None) -> None:
    """``joint_q`` and ``joint_qd`` of the D6 joints (``_store_d6``)."""
    state = solver._features.d6
    if state is None or state_out is None or state_out.joint_q is None:
        return
    model = solver.model
    wp.launch(
        _store_d6,
        len(state.joints),
        inputs=[
            state.rows,
            state.free,
            state.start,
            state.group.current,
            model.joint_parent,
            model.joint_child,
            model.joint_X_p,
            model.joint_X_c,
            model.joint_axis,
            model.joint_dof_dim,
            model.joint_q_start,
            model.joint_qd_start,
            state_out.body_q,
            state_out.body_qd,
            model.body_com,
        ],
        outputs=[state_out.joint_q, state_out.joint_qd, solver._joints.q_written],
        device=model.device,
    )


def masses_changed(solver: SolverUIPC, mass: np.ndarray) -> None:
    """New masses of the scene's affine bodies give the joints new penalties (``D6Joints.set_body_masses``)."""
    state = solver._features.d6
    if state is not None and state.group is not None:
        state.group.set_body_masses(mass[: len(state.group.moving_mass)])


def notify(solver: SolverUIPC, flags: ModelFlags | int) -> bool:
    """A free joint that gains or loses terms on its translation (a DOF flag) needs the solve built again (new masses
    are ``masses_changed``'s)."""
    state = solver._features.d6
    if flags & _DOF_FLAGS and solver.model.joint_count:
        planned = np.zeros(0, np.int64) if state is None else state.free_joints
        return not np.array_equal(_free_joints(solver), planned)
    return False


def parent_terms(solver: SolverUIPC, engine) -> list:
    """The D6 joints' group of ``engine``, the engine being made, with the joint of every element: its forces are the
    joint's on its child."""
    state = solver._features.d6
    if state is None or state.group is None:
        return []
    return [(state.group, state.joints)]
