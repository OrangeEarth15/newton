# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Warp kernels writing external forces, joint drives/wrenches, and stitch/distance stiffnesses for :class:`SolverUIPC`."""

from __future__ import annotations

import warp as wp

from newton import JointType

from .kernels_state import _to64

# Newton's default joint_effort_limit, which bounds no drive
_EFFORT_LIMIT = 1.0e6
_EFFORT_BOUND = wp.constant(wp.float64(_EFFORT_LIMIT))


@wp.kernel
def _particle_accelerations(
    particle_f: wp.array[wp.vec3],
    particle_mass: wp.array[wp.float32],
    free: wp.array[wp.int32],
    acc: wp.array[wp.vec3d],
):
    """``f / m`` of the free particles, the first rows of the external accelerations; 0 without ``particle_f``."""
    k = wp.tid()
    a = wp.vec3d()
    if particle_f:
        i = free[k]
        a = _to64(particle_f[i]) / wp.float64(particle_mass[i])
    acc[k] = a


@wp.kernel
def _write_body_wrenches(
    body_f: wp.array[wp.spatial_vector],
    joint_wrench: wp.array[wp.spatial_vector],
    dynamic_body: wp.array[wp.int32],
    force: wp.array[wp.vec3d],
    torque: wp.array[wp.vec3d],
):
    """The force at each dynamic body's centre of mass and torque in the world frame, from ``body_f`` (None being none)
    plus the wrench of the ``joint_f`` of its free and ball joints (``_joint_wrenches``), for libuipc-warp's
    ``ExternalWrench``."""
    j = wp.tid()
    b = dynamic_body[j]
    wrench = joint_wrench[b]
    if body_f:
        wrench = wrench + body_f[b]
    force[j] = _to64(wp.spatial_top(wrench))
    torque[j] = _to64(wp.spatial_bottom(wrench))


@wp.kernel
def _joint_wrenches(
    joints: wp.array[wp.int32],
    joint_type: wp.array[wp.int32],
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    joint_X_p: wp.array[wp.transform],
    joint_qd_start: wp.array[wp.int32],
    joint_enabled: wp.array[wp.bool],
    joint_f: wp.array[wp.float32],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    wrench: wp.array[wp.spatial_vector],
):
    """The ``joint_f`` of a free or ball joint as wrenches at the centres of mass of its bodies: a free joint's is a
    world-frame wrench at the child's centre of mass, a ball joint's a torque in the parent's joint frame; the parent
    takes the reaction (``SolverXPBD``'s ``apply_joint_forces`` for a free joint)."""
    k = wp.tid()
    j = joints[k]
    if not joint_enabled[j]:
        return
    c = joint_child[j]
    p = joint_parent[j]
    s = joint_qd_start[j]
    if joint_type[j] == JointType.FREE:
        f = wp.vec3(joint_f[s], joint_f[s + 1], joint_f[s + 2])
        t = wp.vec3(joint_f[s + 3], joint_f[s + 4], joint_f[s + 5])
        wp.atomic_add(wrench, c, wp.spatial_vector(f, t))
        if p >= 0:
            # the reaction, moved to the parent's centre of mass
            r = wp.transform_point(body_q[c], body_com[c]) - wp.transform_point(body_q[p], body_com[p])
            wp.atomic_sub(wrench, p, wp.spatial_vector(f, t + wp.cross(r, f)))
    else:
        X_wpj = joint_X_p[j]
        if p >= 0:
            X_wpj = body_q[p] * X_wpj
        t = wp.transform_vector(X_wpj, wp.vec3(joint_f[s], joint_f[s + 1], joint_f[s + 2]))
        wp.atomic_add(wrench, c, wp.spatial_vector(wp.vec3(), t))
        if p >= 0:
            wp.atomic_sub(wrench, p, wp.spatial_vector(wp.vec3(), t))


@wp.func
def _drive_inputs(
    d: int,
    i: int,
    target_ke: wp.array[wp.float32],
    target_kd: wp.array[wp.float32],
    stiffness: wp.array[wp.float32],
    rest_q: wp.array[wp.float32],
    damping: wp.array[wp.float32],
    target_q: wp.array[wp.float32],
    target_qd: wp.array[wp.float32],
):
    """The target gains ``ke`` and ``kd``, the passive stiffness ``ks`` and damping ``c``, the rest coordinate and the
    targets of the degree of freedom ``d`` (coordinate ``i``) of a joint of one coordinate per degree of freedom, in
    float64: 0 where the model or the control has none (None)."""
    zero = wp.float64(0.0)
    ke = wp.float64(target_ke[d])
    kd = wp.float64(target_kd[d])
    ks = zero
    c = zero
    q_rest = zero
    if stiffness and rest_q and damping:
        ks = wp.float64(stiffness[d])
        c = wp.float64(damping[d])
        q_rest = wp.float64(rest_q[i])
    q_target = zero
    if target_q:
        q_target = wp.float64(target_q[i])
    qd_target = zero
    if target_qd:
        qd_target = wp.float64(target_qd[d])
    return ke, kd, ks, c, q_rest, q_target, qd_target


@wp.kernel
def _enable_anchor_joints(
    joints: wp.array[wp.int32],
    joint_enabled: wp.array[wp.bool],
    strength: wp.array[wp.float64],
    kappa: wp.array[wp.float64],
):
    """The stiffness of a fixed or ball joint for the next step, 0 when it is disabled."""
    e = wp.tid()
    kappa[e] = wp.where(joint_enabled[joints[e]], strength[e], wp.float64(0.0))


@wp.kernel
def _stitch_stiffness(
    source: wp.array[wp.int32],
    stiffness: wp.array[wp.float32],
    enabled: wp.array[wp.bool],
    hard: wp.array[wp.float64],
    spring_stiffness: wp.array[wp.float32],
    inv_dt2: wp.float64,
    kappa: wp.array[wp.float64],
):
    """The stiffness [N/m] of every row of a stitch group for the next step (:ref:`uipc-attachments`): ``source`` holds
    the row's attachment, or -1 less its spring. An attachment takes its stiffness, 0 when it is disabled, and a hard
    one (infinite stiffness) the penalty ``hard`` of a ball joint over ``dt^2``; a spring of rest length 0 takes its
    ``spring_stiffness``."""
    r = wp.tid()
    s = source[r]
    k = wp.float64(0.0)
    if s >= 0:
        if enabled[s]:
            ks = stiffness[s]
            if wp.isinf(ks):
                k = hard[s] * inv_dt2
            else:
                k = wp.float64(ks)
    else:
        k = wp.float64(spring_stiffness[-1 - s])
    kappa[r] = k


@wp.kernel
def _distance_stiffness(
    source: wp.array[wp.int32],
    joints: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_enabled: wp.array[wp.bool],
    joint_limit_lower: wp.array[wp.float32],
    hard: wp.array[wp.float64],
    inv_dt2: wp.float64,
    kappa: wp.array[wp.float64],
    rest_length: wp.array[wp.float64],
):
    """The stiffness [N/m] and rest length of every row of a stitch group of distance joints for the next step
    (:ref:`uipc-distance-joints`): ``source`` holds the row's distance joint among ``joints``, whose penalty ``hard`` is
    a ball joint's, over ``dt^2``, 0 when the joint is disabled; its rest length the joint's distance, the bounds of its
    first degree of freedom."""
    r = wp.tid()
    k = source[r]
    j = joints[k]
    kappa[r] = wp.where(joint_enabled[j], hard[k] * inv_dt2, wp.float64(0.0))
    rest_length[r] = wp.float64(joint_limit_lower[joint_qd_start[j]])
