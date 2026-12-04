# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Warp kernels moving Newton particle/body/joint state into libuipc-warp and back, plus resets and status flags."""

from __future__ import annotations

from typing import Any

import warp as wp

from newton import JointType
from newton.math import velocity_at_point

# Relative tolerance for matching a caller-written pose against the start the solver recorded in float32
_START_ROUNDING = wp.constant(1.0e-6)


@wp.func
def _to64(a: wp.vec3) -> wp.vec3d:
    return wp.vec3d(wp.float64(a[0]), wp.float64(a[1]), wp.float64(a[2]))


@wp.func
def _to32(a: wp.vec3d) -> wp.vec3:
    return wp.vec3(float(a[0]), float(a[1]), float(a[2]))


@wp.func
def _differs(a: wp.vec3, b: wp.vec3) -> bool:
    return a[0] != b[0] or a[1] != b[1] or a[2] != b[2]


@wp.func
def _near_point(a: wp.vec3, b: wp.vec3) -> bool:
    """Whether ``a`` is ``b`` up to the rounding of float32 positions (``_START_ROUNDING``)."""
    near = True
    for k in range(3):
        if wp.abs(a[k] - b[k]) > _START_ROUNDING * wp.max(wp.abs(b[k]), 1.0):
            near = False
    return near


@wp.func
def _near_pose(a: wp.transform, b: wp.transform) -> bool:
    """Whether pose ``a`` is ``b`` up to the rounding of float32 (``_START_ROUNDING``), a quaternion either sign."""
    qa = wp.transform_get_rotation(a)
    qb = wp.transform_get_rotation(b)
    same = True
    opposite = True
    for k in range(4):
        if wp.abs(qa[k] - qb[k]) > _START_ROUNDING:
            same = False
        if wp.abs(qa[k] + qb[k]) > _START_ROUNDING:
            opposite = False
    return _near_point(wp.transform_get_translation(a), wp.transform_get_translation(b)) and (same or opposite)


@wp.func
def _rotation64(q: wp.quat) -> wp.mat33d:
    qd = wp.quatd(wp.float64(q[0]), wp.float64(q[1]), wp.float64(q[2]), wp.float64(q[3]))
    return wp.quat_to_matrix(wp.normalize(qd))


@wp.kernel
def _load_particles(
    q: wp.array[wp.vec3],
    qd: wp.array[wp.vec3],
    quiet: wp.array[wp.int32],
    hold: wp.array[wp.int32],
    subscene: wp.array[wp.int32],
    placing: wp.array[wp.int32],
    start: wp.array[wp.vec3],
    shift: wp.array[wp.vec3d],
    shifted: int,
    x: wp.array[wp.vec3d],
    v: wp.array[wp.vec3d],
    changed: wp.array[wp.int32],
    written: wp.array[wp.int32],
    request: wp.array[wp.int32],
):
    """Keep the float64 state where ``state_in`` holds its float32 rounding, take ``state_in`` elsewhere. Where
    ``shifted``, a particle taken at its start position (``start``, the model's, up to the rounding of float32) takes
    the move that parts the surfaces of the start too (``shift``, SolverUIPC's ``_start_shift``).

    ``changed[s]`` is set where the state of a particle of subscene ``s`` was taken that ``quiet`` does not mark (one
    entry, 0, with one world): a free particle that is no coupled solver's proxy. ``written[i]`` says whether the step
    takes particle ``i``'s position from ``state_in`` without sweeping its move, so that the frame start checks it
    (libuipc-warp's ``StartCheck``, which ``request[0]`` asks for): a particle that ``quiet`` does not mark, whose moves
    nothing sweeps, or a fixed particle or proxy that the step places (``placing`` of its subscene). A particle that
    ``hold`` holds (a kinematic particle moving toward its aims, ``kinematic_motion="aim"``) keeps its state.
    """
    i = wp.tid()
    if hold[i] != 0:
        written[i] = 0
        return
    taken = int(0)
    moved = int(0)
    if _differs(_to32(x[i]), q[i]):
        x[i] = _to64(q[i])
        if shifted != 0:
            if _near_point(q[i], start[i]):
                x[i] = x[i] + shift[i]
        taken = 1
        moved = 1
    if _differs(_to32(v[i]), qd[i]):
        v[i] = _to64(qd[i])
        taken = 1
    if taken != 0 and quiet[i] == 0:
        changed[subscene[i]] = 1
    if moved != 0 and (quiet[i] == 0 or placing[subscene[i]] != 0):
        written[i] = 1
        request[0] = 1
    else:
        written[i] = 0


@wp.kernel
def _load_bodies(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    written_q: wp.array[wp.transform],
    written_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    base: wp.array[wp.int32],
    quiet: wp.array[wp.int32],
    swept: wp.array[wp.int32],
    hold: wp.array[wp.int32],
    subscene: wp.array[wp.int32],
    placing: wp.array[wp.int32],
    start: wp.array[wp.transform],
    shift: wp.array[wp.vec3d],
    shifted: int,
    x: wp.array[wp.vec3d],
    v: wp.array[wp.vec3d],
    changed: wp.array[wp.int32],
    written: wp.array[wp.int32],
    request: wp.array[wp.int32],
    taken: wp.array[wp.int32],
):
    """Keep the affine state of a body whose ``state_in`` pose and twist are what the solver wrote last, or that
    ``hold`` holds (a kinematic body moving toward its aim, ``kinematic_motion="aim"``); give another the rigid state
    of ``state_in``: q = (p, rows of R) and its rate from Newton's COM twist. Where ``shifted``, a body taken at its
    start pose (``start``, as the solve was laid out from it, up to the rounding of float32, as forward kinematics
    writes it again) takes the move that parts the surfaces of the start too (``shift``, SolverUIPC's ``_start_shift``).

    ``changed[s]`` is set where a body of subscene ``s`` that ``quiet`` does not mark took ``state_in``: a dynamic
    body that is no coupled solver's proxy; ``taken[0]`` counts those bodies. ``written`` at the body's first pseudo-vertex says whether the step takes
    its pose from ``state_in`` without sweeping its move, so that the frame start checks it (libuipc-warp's
    ``StartCheck``, which ``request[0]`` asks for): a body that ``swept`` does not mark (a dynamic one, or a kinematic
    one moving toward its aims), or a kinematic body or proxy that the step places (``placing`` of its subscene).
    """
    b = wp.tid()
    o = base[b]
    written[o] = 0
    if hold[b] != 0:
        return
    tf = body_q[b]
    tw = body_qd[b]
    seen = written_q[b]
    seen_tw = written_qd[b]
    same = int(1)
    for k in range(7):
        if tf[k] != seen[k]:
            same = 0
    pose = same
    for k in range(6):
        if tw[k] != seen_tw[k]:
            same = 0
    if same != 0:
        return
    if pose == 0 and (swept[b] == 0 or placing[subscene[b]] != 0):
        written[o] = 1
        request[0] = 1
    R = _rotation64(wp.transform_get_rotation(tf))
    x[o] = _to64(wp.transform_get_translation(tf))
    if shifted != 0:
        if _near_pose(tf, start[b]):
            x[o] = x[o] + shift[b]
    for i in range(3):
        x[o + 1 + i] = wp.vec3d(R[i, 0], R[i, 1], R[i, 2])
    w = _to64(wp.spatial_bottom(tw))
    # Newton's linear velocity is the COM's; p is the body origin's position
    v[o] = _to64(wp.spatial_top(tw)) - wp.cross(w, R * _to64(body_com[b]))
    A_dot = wp.skew(w) * R
    for i in range(3):
        v[o + 1 + i] = wp.vec3d(A_dot[i, 0], A_dot[i, 1], A_dot[i, 2])
    if quiet[b] == 0:
        changed[subscene[b]] = 1
        wp.atomic_add(taken, 0, 1)


@wp.kernel
def _store_particles(
    x: wp.array[wp.vec3d],
    v: wp.array[wp.vec3d],
    through: wp.array[wp.int32],
    qd_in: wp.array[wp.vec3],
    q: wp.array[wp.vec3],
    qd: wp.array[wp.vec3],
):
    """Newton's particle state from the engine's; a particle that ``through`` marks (a kinematic particle moving toward
    its aims) takes the velocity of ``qd_in``, the caller's, which Newton's solvers pass through."""
    i = wp.tid()
    q[i] = _to32(x[i])
    qd[i] = _to32(v[i])
    if through:
        if through[i] != 0:
            qd[i] = qd_in[i]


@wp.kernel
def _finish_stored_bodies(
    through: wp.array[wp.int32],
    body_q_in: wp.array[wp.transform],
    body_qd_in: wp.array[wp.spatial_vector],
    al_sweep: int,
    kinematic: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    written_q: wp.array[wp.transform],
    written_qd: wp.array[wp.spatial_vector],
):
    """Apply kinematic passthrough after ``BodyPoses.read`` wrote the engine's poses and twists into ``written_q`` and
    ``written_qd``, copy into ``body_q`` and ``body_qd`` when given, and forget AL-IPC swept kinematic bodies.

    ``through[b]`` 1 takes the pose and the twist of ``state_in`` instead (a kinematic body that jumps), 2 its twist
    (a kinematic body moving toward its aims or swept by AL-IPC): a kinematic body's twist is the caller's, which
    Newton's solvers pass through. Under ``al_sweep``, kinematic bodies are forgotten in ``written_q`` / ``written_qd``
    so the next step loads their pose from ``state_in`` again.
    """
    b = wp.tid()
    tf = written_q[b]
    tw = written_qd[b]
    mode = through[b]
    if mode == 1:
        tf = body_q_in[b]
        tw = body_qd_in[b]
    elif mode == 2:
        tw = body_qd_in[b]
    if body_q:
        body_q[b] = tf
    if body_qd:
        body_qd[b] = tw
    if al_sweep != 0 and kinematic[b] != 0:
        nan = wp.nan
        tf = wp.transform(wp.vec3(nan, nan, nan), wp.quat(nan, nan, nan, nan))
        tw = wp.spatial_vector(nan, nan, nan, nan, nan, nan)
    written_q[b] = tf
    written_qd[b] = tw


@wp.kernel
def _aim_kinematic_bodies(
    bodies: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    written_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    base: wp.array[wp.int32],
    x: wp.array[wp.vec3d],
    dt: wp.float64,
    bdf2: int,
    q_aim: wp.array[wp.vec3d],
    active: wp.array[wp.int32],
    v: wp.array[wp.vec3d],
    x_nm1: wp.array[wp.vec3d],
    v_nm1: wp.array[wp.vec3d],
    hold: wp.array[wp.int32],
    residual: wp.array[wp.spatial_vector],
):
    """The aim of every kinematic body of the soft transform constraint's rows (``kinematic_motion="aim"``,
    :ref:`uipc-kinematic-bodies`): its ``state_in`` pose advanced by its twist over the step, the centre of mass by ``v
    dt``, the rotation by the exponential of ``omega dt``, as ``q_aim = (p, rows of R)``; the constraint on; the body's
    affine velocity ``(q_aim - q) / dt`` from its state ``q``, so that the step's prediction ``q + v dt`` is the aim,
    and with ``bdf2`` the history of a restart from that velocity (``x_nm1 = q - dt v``, ``v_nm1 = v``), whose
    prediction is the same; and the body held from the next step on, so that it starts where it ends.

    A held body whose ``state_in`` pose is the one the solver wrote (``written_q``, the pose it reached) was not posed
    by the caller: its aim goes on from its last aim, advanced by the twist in the same way, and not from the pose it
    reached, which a load holds short of the aim. A body the caller leaves where it is then stays on its aim, where
    aiming from the pose it reached would let a load push it on by its lag at every step.

    ``residual[k]`` is the twist the solver wrote for the body while it was dynamic, before a notification made it
    kinematic (NaN for none): a ``state_in`` twist equal to it is no twist the caller wrote, and the body takes a zero
    twist instead; any other twist ends that, and ``residual[k]`` becomes NaN."""
    k = wp.tid()
    b = bodies[k]
    tf = body_q[b]
    tw = body_qd[b]
    left = residual[k]
    same = int(1)
    for i in range(6):
        if tw[i] != left[i]:
            same = 0
    if same != 0:
        tw = wp.spatial_vector()
    else:
        nan = wp.nan
        residual[k] = wp.spatial_vector(nan, nan, nan, nan, nan, nan)
    R0 = _rotation64(wp.transform_get_rotation(tf))
    p0 = _to64(wp.transform_get_translation(tf))
    if hold[b] != 0:
        seen = written_q[b]
        posed = int(0)
        for i in range(7):
            if tf[i] != seen[i]:
                posed = 1
        if posed == 0:  # the caller left the body: its last aim, not the pose it reached
            p0 = q_aim[4 * k]
            R0 = wp.matrix_from_rows(q_aim[4 * k + 1], q_aim[4 * k + 2], q_aim[4 * k + 3])
    c = _to64(body_com[b])
    com = p0 + R0 * c + _to64(wp.spatial_top(tw)) * dt
    w = _to64(wp.spatial_bottom(tw))
    R = R0
    turn = wp.length(w) * dt
    if turn > wp.float64(0.0):
        R = wp.quat_to_matrix(wp.quat_from_axis_angle(wp.normalize(w), turn)) * R0
    o = base[b]
    for r in range(4):
        aim = com - R * c
        if r > 0:
            aim = wp.vec3d(R[r - 1, 0], R[r - 1, 1], R[r - 1, 2])
        q_aim[4 * k + r] = aim
        rate = (aim - x[o + r]) / dt
        v[o + r] = rate
        if bdf2 != 0:
            x_nm1[o + r] = x[o + r] - dt * rate
            v_nm1[o + r] = rate
    active[k] = 1
    hold[b] = 1


@wp.kernel
def _aim_kinematic_particles(
    particles: wp.array[wp.int32],
    q: wp.array[wp.vec3],
    qd: wp.array[wp.vec3],
    x: wp.array[wp.vec3d],
    dt: wp.float64,
    bdf2: int,
    aim: wp.array[wp.vec3d],
    active: wp.array[wp.int32],
    v: wp.array[wp.vec3d],
    x_nm1: wp.array[wp.vec3d],
    v_nm1: wp.array[wp.vec3d],
    hold: wp.array[wp.int32],
):
    """The aim of every kinematic particle of the soft position constraint's rows (``kinematic_motion="aim"``,
    :ref:`uipc-kinematic-bodies`): its ``state_in`` position advanced by its velocity over the step; the constraint on;
    its velocity ``(aim - x) / dt``, so that the step's prediction is the aim, and with ``bdf2`` the history of a
    restart from that velocity; and the particle held from the next step on, so that it starts where it ends. A held
    particle whose ``state_in`` position is the one the solver wrote (the rounding of the position it reached) was not
    moved by the caller: its aim goes on from its last aim, as a body's does (``_aim_kinematic_bodies``)."""
    k = wp.tid()
    i = particles[k]
    base = _to64(q[i])
    if hold[i] != 0 and not _differs(_to32(x[i]), q[i]):
        base = aim[k]
    a = base + _to64(qd[i]) * dt
    aim[k] = a
    active[k] = 1
    rate = (a - x[i]) / dt
    v[i] = rate
    if bdf2 != 0:
        x_nm1[i] = x[i] - dt * rate
        v_nm1[i] = rate
    hold[i] = 1


@wp.kernel
def _release_held(
    world_mask: wp.array[wp.bool],
    entry: wp.array[wp.int32],
    bodies: wp.array[wp.int32],
    hold: wp.array[wp.int32],
):
    """A kinematic body of the soft transform constraint, or a kinematic particle of the soft position constraint
    (``kinematic_motion="aim"``; ``bodies`` its rows, ``entry`` and ``hold`` per body or particle), whose world
    ``world_mask`` selects takes its ``state_in`` at the next step (``SolverUIPC.reset``)."""
    k = wp.tid()
    b = bodies[k]
    if world_mask[entry[b]]:
        hold[b] = 0


@wp.func
def _joint_point_velocity(
    b: int,
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    point: wp.vec3,
):
    """The velocity of a point fixed to body ``b`` (-1: the world, at rest)."""
    if b < 0:
        return wp.vec3()
    return velocity_at_point(body_qd[b], point - wp.transform_point(body_q[b], body_com[b]))


@wp.kernel
def _store_joints(
    joint_type: wp.array[wp.int32],
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_q_start: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    joint_q: wp.array[wp.float32],
    joint_qd: wp.array[wp.float32],
    written: wp.array[wp.float32],
):
    """``joint_q`` and ``joint_qd`` of every ball and free joint (``joint_type``: the type the joint is stored as) from
    the bodies' state, as ``newton.eval_ik`` computes them; ``written`` keeps the positions. The revolute, prismatic
    and D6 joints are stored as fixed ones here, skipped: the d6 module writes them (``features.d6``)."""
    j = wp.tid()
    t = joint_type[j]
    if t == JointType.FIXED:
        return
    p = joint_parent[j]
    c = joint_child[j]
    i = joint_q_start[j]
    d = joint_qd_start[j]
    X_wpj = joint_X_p[j]
    w_p = wp.vec3()
    if p >= 0:
        X_wpj = body_q[p] * X_wpj
        w_p = wp.spatial_bottom(body_qd[p])
    X_wcj = body_q[c] * joint_X_c[j]
    x_p = wp.transform_get_translation(X_wpj)
    x_c = wp.transform_get_translation(X_wcj)
    q_p = wp.transform_get_rotation(X_wpj)
    q_c = wp.transform_get_rotation(X_wcj)
    w_err = wp.spatial_bottom(body_qd[c]) - w_p
    if t == JointType.BALL:
        q_pc = wp.quat_inverse(q_p) * q_c
        for k in range(4):
            joint_q[i + k] = q_pc[k]
        w = wp.quat_rotate_inv(q_p, w_err)
        for k in range(3):
            joint_qd[d + k] = w[k]
    else:  # FREE: the child's joint frame relative to the parent's, its centre of mass's velocity, in that frame
        q_pc = wp.quat_inverse(q_p) * q_c
        x_err = wp.quat_rotate_inv(q_p, x_c - x_p)
        com = wp.transform_point(body_q[c], body_com[c])
        v_err = wp.quat_rotate_inv(
            q_p, wp.spatial_top(body_qd[c]) - _joint_point_velocity(p, body_q, body_qd, body_com, com)
        )
        w = wp.quat_rotate_inv(q_p, w_err)
        for k in range(3):
            joint_q[i + k] = x_err[k]
            joint_qd[d + k] = v_err[k]
            joint_qd[d + 3 + k] = w[k]
        for k in range(4):
            joint_q[i + 3 + k] = q_pc[k]
    for k in range(joint_q_start[j + 1] - i):
        written[i + k] = joint_q[i + k]


@wp.kernel
def _copy_status(
    entries: wp.array[wp.int32],
    status_in: wp.array[wp.int32],
    residual_in: wp.array[wp.float32],
    status: wp.array[wp.int32],
    residual: wp.array[wp.float32],
):
    """The status bits and the residual of the one solve, written into every world entry that owns content; ``status``
    or ``residual`` None: not requested."""
    k = wp.tid()
    if status:
        status[entries[k]] = status_in[0]
    if residual:
        residual[entries[k]] = residual_in[0]


@wp.kernel
def _keep_status(step: wp.array[wp.int32], kept: wp.array[wp.int32]):
    """The status bits of a step joined into those kept since ``check_status()`` last read them (an entry of a coupled
    solver, which steps the solver without observables): one word, or one per world entry with independent worlds."""
    k = wp.tid()
    kept[k] = kept[k] | step[k]


@wp.kernel
def _reset_rows(
    world_mask: wp.array[wp.bool],
    world_count: int,
    entity_world: wp.array[wp.int32],
    default: wp.array[Any],
    state: wp.array[Any],
):
    """Row ``i`` of ``state`` back to the model's ``default``, where ``world_mask`` selects its entity's world (the last
    entry for the global world -1; every row without a mask) (``SolverUIPC.reset``)."""
    i = wp.tid()
    if world_mask:
        w = entity_world[i]
        if not world_mask[wp.where(w < 0, world_count, w)]:
            return
    state[i] = default[i]


@wp.kernel
def _reset_joints(
    world_mask: wp.array[wp.bool],
    world_count: int,
    joint_world: wp.array[wp.int32],
    joint_q_start: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    default_q: wp.array[wp.float32],
    default_qd: wp.array[wp.float32],
    joint_q: wp.array[wp.float32],
    joint_qd: wp.array[wp.float32],
):
    """The coordinates (``joint_q``, if given) and rates (``joint_qd``, if given) of joint ``j`` back to the model's,
    where ``world_mask`` selects its world (``SolverUIPC.reset``)."""
    j = wp.tid()
    if world_mask:
        w = joint_world[j]
        if not world_mask[wp.where(w < 0, world_count, w)]:
            return
    if joint_q:
        for k in range(joint_q_start[j], joint_q_start[j + 1]):
            joint_q[k] = default_q[k]
    if joint_qd:
        for k in range(joint_qd_start[j], joint_qd_start[j + 1]):
            joint_qd[k] = default_qd[k]


@wp.kernel
def _place_where(selected: wp.array[wp.int32], placing: wp.array[wp.int32]):
    """The subscenes a reset selects place their kinematic bodies and particles at the next step."""
    k = wp.tid()
    if selected[k] != 0:
        placing[k] = 1


@wp.kernel
def _count_step(count: wp.array[wp.int64]):
    """One more step taken, counted on the device, so that a step captured in a graph counts at every replay."""
    count[0] = count[0] + wp.int64(1)


@wp.kernel
def _gravity_changed(
    now: wp.array[wp.vec3d],
    subscene: wp.array[wp.int32],
    last: wp.array[wp.vec3d],
    restart: wp.array[wp.int32],
):
    """``integrator="bdf2"``: ``restart[subscene[w]]`` = 1 where the gravity of world entry ``w`` that the step takes,
    ``now[w]``, differs from the one the step before took, ``last[w]``, which then takes it; ``subscene[w]`` is -1 for
    an entry without particles or bodies."""
    w = wp.tid()
    g, h = now[w], last[w]
    if g[0] != h[0] or g[1] != h[1] or g[2] != h[2]:
        last[w] = g
        if subscene[w] >= 0:
            restart[subscene[w]] = 1


@wp.kernel
def _any_selected(world_mask: wp.array[wp.bool], entries: wp.array[wp.int32], selected: wp.array[wp.int32]):
    """``selected[0]`` = 1 when ``world_mask`` selects a world the solver simulates."""
    s = int(0)
    for k in range(entries.shape[0]):
        if world_mask[entries[k]]:
            s = 1
    selected[0] = s


@wp.kernel
def _subscenes_selected(
    world_mask: wp.array[wp.bool], entry: wp.array[wp.int32], first: int, selected: wp.array[wp.int32]
):
    """``selected[s]`` = 1 where ``world_mask`` selects the world of subscene ``s`` (several worlds): its entry
    ``entry[s]``, the global entities' (the mask's last) for subscene 0, the k-th local world with content for
    subscene k + 1. Subscenes below ``first`` are never selected: with independent worlds the global entry selects
    nothing (``first`` 1), since the global entities are no unknowns."""
    s = wp.tid()
    selected[s] = wp.where(s >= first and world_mask[entry[s]], 1, 0)
