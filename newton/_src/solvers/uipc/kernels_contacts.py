# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Warp kernels exporting libuipc-warp contact records into Newton's rigid and soft contact rows."""

from __future__ import annotations

import warp as wp


@wp.kernel
def _records_due(count: wp.array[wp.int64], records_of: wp.array[wp.int64], due: wp.array[wp.int32]):
    """``due[0]`` 1 when the contact records are not those of the last step (``records_of``, the step count when they
    were written), else 0."""
    due[0] = wp.where(records_of[0] != count[0], 1, 0)


@wp.kernel
def _records_written(count: wp.array[wp.int64], records_of: wp.array[wp.int64]):
    """The contact records are those of the last step."""
    records_of[0] = count[0]


@wp.func
def _record_count(rec_counts: wp.array[wp.int32]) -> int:
    """The live records of libuipc-warp's ``ContactForces``: the sum of the counts of its 10 segments, the active and
    the friction terms of kinds PT, EE, PE, PP and PH."""
    total = int(0)
    for k in range(10):
        total += rec_counts[k]
    return total


@wp.func
def _record_at(rec_counts: wp.array[wp.int32], rec_offsets: wp.array[wp.int32], idx: int):
    """The segment of the ``idx``-th live record of libuipc-warp's ``ContactForces``, counting the live records of the
    segments in their order, and its row among the records."""
    seg = int(0)
    i = idx
    while seg < 9 and i >= rec_counts[seg]:
        i -= rec_counts[seg]
        seg += 1
    return seg, rec_offsets[seg] + i


@wp.func
def _term_sides(kind: int):
    """(vertices of the first primitive, vertices of the term) of a contact term of libuipc-warp's ``ContactForces``
    kind PT, EE, PE, PP or PH (0 ... 4): the point, the first edge or the vertex comes first; a half-plane term's
    second side is its half plane."""
    first = int(1)
    count = int(4)
    if kind == 1:
        first = 2
    elif kind == 2:
        count = 3
    elif kind == 3:
        count = 2
    elif kind == 4:
        count = 1
    return first, count


@wp.func
def _record_force(forces: wp.array2d[wp.vec3], r: int, k: int) -> wp.vec3d:
    f = forces[r, k]
    return wp.vec3d(wp.float64(f[0]), wp.float64(f[1]), wp.float64(f[2]))


@wp.func
def _side_force(forces: wp.array2d[wp.vec3], r: int, k0: int, k1: int) -> wp.vec3d:
    """The force on the vertices ``k0 .. k1 - 1`` of record ``r`` together."""
    f = wp.vec3d()
    for k in range(k0, k1):
        f += _record_force(forces, r, k)
    return f


@wp.func
def _side_point(x: wp.array[wp.vec3d], q: wp.vec4i, forces: wp.array2d[wp.vec3], r: int, k0: int, k1: int) -> wp.vec3d:
    """The force-weighted mean of the vertices ``k0 .. k1 - 1`` of record ``r``: the closest point of their primitive
    where the force splits by the barycentric weights of that point, as a barrier's and a friction term's do (their
    plain mean where no force acts on them)."""
    p = wp.vec3d()
    mean = wp.vec3d()
    w = wp.float64(0.0)
    for k in range(k0, k1):
        a = wp.float64(wp.length(forces[r, k]))
        p += a * x[q[k]]
        mean += x[q[k]]
        w += a
    if w > wp.float64(0.0):
        return p / w
    return mean / wp.float64(k1 - k0)


@wp.func
def _record_point(x: wp.array[wp.vec3d], q: wp.vec4i, levers: wp.array2d[wp.vec3], r: int, k: int) -> wp.vec3d:
    """Where the force on vertex ``k`` of record ``r`` acts: the vertex, moved by its lever (the friction of a sphere
    or capsule acts at the point of its surface that touches the other side)."""
    lever = levers[r, k]
    return x[q[k]] + wp.vec3d(wp.float64(lever[0]), wp.float64(lever[1]), wp.float64(lever[2]))


@wp.func
def _side_torque(
    x: wp.array[wp.vec3d],
    q: wp.vec4i,
    forces: wp.array2d[wp.vec3],
    levers: wp.array2d[wp.vec3],
    r: int,
    k0: int,
    k1: int,
    c: wp.vec3d,
) -> wp.vec3d:
    """The torque about ``c`` of the forces on the vertices ``k0 .. k1 - 1`` of record ``r``, each where it acts (its
    vertex, or the surface point its lever reaches): exact also where a force does not split by barycentric weights
    (the mollified edge-edge barrier)."""
    t = wp.vec3d()
    for k in range(k0, k1):
        t += wp.cross(_record_point(x, q, levers, r, k) - c, _record_force(forces, r, k))
    return t


@wp.func
def _body_frame(shape: int, shape_body: wp.array[wp.int32], body_q: wp.array[wp.transform]) -> wp.transform:
    """The frame of ``shape``'s body in ``body_q``, the world's for a static shape."""
    b = shape_body[shape]
    X = wp.transform_identity()
    if b >= 0:
        X = body_q[b]
    return X


@wp.func
def _body_centre(
    shape: int, shape_body: wp.array[wp.int32], body_q: wp.array[wp.transform], body_com: wp.array[wp.vec3]
) -> wp.vec3d:
    """The centre of mass of ``shape``'s body at the pose ``body_q``, the world origin for a static shape."""
    b = shape_body[shape]
    c = wp.vec3d()
    if b >= 0:
        p = wp.transform_point(body_q[b], body_com[b])
        c = wp.vec3d(wp.float64(p[0]), wp.float64(p[1]), wp.float64(p[2]))
    return c


@wp.func
def _in_frame(X: wp.transform, p: wp.vec3d) -> wp.vec3:
    """World point ``p`` in the frame ``X``, its offset from the frame's origin taken in float64."""
    o = wp.transform_get_translation(X)
    d = p - wp.vec3d(wp.float64(o[0]), wp.float64(o[1]), wp.float64(o[2]))
    return wp.quat_rotate_inv(
        wp.transform_get_rotation(X), wp.vec3(wp.float32(d[0]), wp.float32(d[1]), wp.float32(d[2]))
    )


@wp.func
def _to32v(a: wp.vec3d) -> wp.vec3:
    return wp.vec3(wp.float32(a[0]), wp.float32(a[1]), wp.float32(a[2]))


@wp.func
def _row_normal(barrier: bool, push: wp.vec3d, d: wp.vec3d) -> wp.vec3:
    """The normal of a row from its first side toward its second: against ``push``, the force on the first side, for
    a barrier term, whose force is the distance's gradient (closest points of two parallel edges, which the mollified
    edge-edge barrier takes, are not unique: their difference can lie in the plane of contact); along ``d``, from the
    first side's point to the second's, for a friction term, whose force is tangential. The other where one has no
    length."""
    n = -push
    if not barrier or wp.length(n) == wp.float64(0.0):
        n = d
        if wp.length(n) == wp.float64(0.0):
            n = -push
    if wp.length(n) > wp.float64(0.0):
        n = wp.normalize(n)
    return _to32v(n)


@wp.kernel
def _contact_rows(
    rec_vertices: wp.array[wp.vec4i],
    rec_forces: wp.array2d[wp.vec3],
    rec_levers: wp.array2d[wp.vec3],
    rec_counts: wp.array[wp.int32],
    rec_offsets: wp.array[wp.int32],
    nthreads: int,
    x: wp.array[wp.vec3d],
    n_particles: int,
    vertex_shape: wp.array[wp.int32],
    plane_shape: wp.array[wp.int32],
    plane_P: wp.array[wp.vec3d],
    plane_N: wp.array[wp.vec3d],
    shape_body: wp.array[wp.int32],
    shape_margin: wp.array[wp.float32],
    shape_core: wp.array[wp.float32],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    rigid_max: int,
    soft_max: int,
    rigid_count: wp.array[wp.int32],
    rigid_shape0: wp.array[wp.int32],
    rigid_shape1: wp.array[wp.int32],
    rigid_point0: wp.array[wp.vec3],
    rigid_point1: wp.array[wp.vec3],
    rigid_normal: wp.array[wp.vec3],
    rigid_margin0: wp.array[wp.float32],
    rigid_margin1: wp.array[wp.float32],
    rigid_offset0: wp.array[wp.vec3],
    rigid_offset1: wp.array[wp.vec3],
    rigid_surface_velocity: wp.array[wp.vec3],
    soft_count: wp.array[wp.int32],
    soft_shape: wp.array[wp.int32],
    soft_indices: wp.array[wp.vec3i],
    soft_barycentric: wp.array[wp.vec3],
    soft_particle: wp.array[wp.int32],
    soft_body_pos: wp.array[wp.vec3],
    soft_body_vel: wp.array[wp.vec3],
    soft_normal: wp.array[wp.vec3],
    soft_rigid_indices: wp.array[wp.vec3i],
    contact_f: wp.array[wp.spatial_vector],
):
    """One row of ``Contacts`` per contact term with a force, from libuipc-warp's ``ContactForces`` records
    (:ref:`uipc-contact-output`): a rigid row for a term between two shapes, a soft row for a term between a particle
    feature and a shape, none between particle features. Grid-stride over the live records; a row takes its index from
    the rigid or the soft count, which counts every row, and is written only below its capacity. ``shape_core`` is the
    radius of a sphere or capsule laid out as its centre point or segment (0 for a triangulated shape): a rigid row's
    point is on that centre and its margin the radius plus ``shape_margin``, as Newton's narrow phase writes a sphere's
    and a capsule's, and a soft row's body point is on the shape's surface, the radius out along the normal."""
    tid = wp.tid()
    for idx in range(tid, _record_count(rec_counts), nthreads):
        seg, r = _record_at(rec_counts, rec_offsets, idx)
        kind = seg % 5
        first, count = _term_sides(kind)
        q = rec_vertices[r]
        # the owner of each side: a shape, or a particle feature (cloth, tetrahedra, free particles)
        shape_a = vertex_shape[q[0]]
        particle_a = q[0] < n_particles
        shape_b = int(-1)
        particle_b = bool(False)
        if kind == 4:
            shape_b = plane_shape[q[1]]
        else:
            shape_b = vertex_shape[q[first]]
            particle_b = q[first] < n_particles
        if (shape_a < 0 and not particle_a) or (shape_b < 0 and not particle_b):
            continue  # a vertex of no shape and no particle: not a contact primitive
        if shape_a < 0 and shape_b < 0:
            continue  # between particle features: not exported
        f_a = _side_force(rec_forces, r, 0, first)
        f_b = wp.vec3d()
        if kind == 4:
            f_b = _record_force(rec_forces, r, 1)
        else:
            f_b = _side_force(rec_forces, r, first, count)
        if wp.length(f_a) == wp.float64(0.0) and wp.length(f_b) == wp.float64(0.0):
            continue  # no force
        p_a = _side_point(x, q, rec_forces, r, 0, first)
        p_b = wp.vec3d()
        if kind == 4:
            # the point of the half plane under the vertex, on the plane's raw surface: the engine's half plane is
            # moved out by the shape's margin
            n_p = plane_N[q[1]]
            raw = plane_P[q[1]] - wp.float64(shape_margin[shape_b]) * n_p
            p_b = p_a - wp.dot(p_a - raw, n_p) * n_p
        else:
            p_b = _side_point(x, q, rec_forces, r, first, count)
        if shape_a >= 0 and shape_b >= 0:
            row = wp.atomic_add(rigid_count, 0, 1)
            if row < rigid_max:
                X0 = _body_frame(shape_a, shape_body, body_q)
                X1 = _body_frame(shape_b, shape_body, body_q)
                n = _row_normal(seg < 5, f_a, p_b - p_a)
                m0 = shape_margin[shape_a] + shape_core[shape_a]
                m1 = shape_margin[shape_b] + shape_core[shape_b]
                rigid_shape0[row] = shape_a
                rigid_shape1[row] = shape_b
                rigid_point0[row] = _in_frame(X0, p_a)
                rigid_point1[row] = _in_frame(X1, p_b)
                rigid_normal[row] = n
                rigid_margin0[row] = m0
                rigid_margin1[row] = m1
                rigid_offset0[row] = wp.quat_rotate_inv(wp.transform_get_rotation(X0), m0 * n)
                rigid_offset1[row] = wp.quat_rotate_inv(wp.transform_get_rotation(X1), -m1 * n)
                if rigid_surface_velocity:
                    rigid_surface_velocity[row] = wp.vec3()
                c = _body_centre(shape_a, shape_body, body_q, body_com)
                torque = _side_torque(x, q, rec_forces, rec_levers, r, 0, first, c)
                contact_f[row] = wp.spatial_vector(_to32v(f_a), _to32v(torque))
        else:
            row = wp.atomic_add(soft_count, 0, 1)
            if row < soft_max:
                # the shape takes shape 0's role: the force on its body by the particle feature
                shape = shape_a
                p_shape = p_a
                p_soft = p_b
                f_shape = f_a
                k0 = first
                k1 = count
                if shape_a < 0:
                    shape = shape_b
                    p_shape = p_b
                    p_soft = p_a
                    f_shape = f_b
                    k0 = 0
                    k1 = first
                c = _body_centre(shape, shape_body, body_q, body_com)
                torque = wp.cross(p_shape - c, f_shape)
                if kind != 4:
                    if shape_a < 0:
                        torque = _side_torque(x, q, rec_forces, rec_levers, r, first, count, c)
                    else:
                        torque = _side_torque(x, q, rec_forces, rec_levers, r, 0, first, c)
                indices = wp.vec3i(-1, -1, -1)
                weights = wp.vec3()
                w = wp.float32(0.0)
                for k in range(k0, k1):
                    w += wp.length(rec_forces[r, k])
                for k in range(k0, k1):
                    indices[k - k0] = q[k]
                    if w > wp.float32(0.0):
                        weights[k - k0] = wp.length(rec_forces[r, k]) / w
                    else:
                        weights[k - k0] = wp.float32(1.0) / wp.float32(k1 - k0)
                soft_shape[row] = shape
                soft_indices[row] = indices
                soft_barycentric[row] = weights
                particle = int(-1)
                if k1 - k0 == 1:
                    particle = q[k0]
                soft_particle[row] = particle
                n_soft = _row_normal(seg < 5, f_shape, p_soft - p_shape)
                n_out = wp.vec3d(wp.float64(n_soft[0]), wp.float64(n_soft[1]), wp.float64(n_soft[2]))
                surface = p_shape + wp.float64(shape_core[shape]) * n_out
                soft_body_pos[row] = _in_frame(_body_frame(shape, shape_body, body_q), surface)
                soft_body_vel[row] = wp.vec3()
                soft_normal[row] = n_soft
                soft_rigid_indices[row] = wp.vec3i(-1, -1, -1)
                contact_f[rigid_max + row] = wp.spatial_vector(_to32v(f_shape), _to32v(torque))


@wp.kernel
def _proxy_wrenches(
    rec_vertices: wp.array[wp.vec4i],
    rec_forces: wp.array2d[wp.vec3],
    rec_levers: wp.array2d[wp.vec3],
    rec_counts: wp.array[wp.int32],
    rec_offsets: wp.array[wp.int32],
    nthreads: int,
    x: wp.array[wp.vec3d],
    vertex_body: wp.array[wp.int32],
    proxy_of_body: wp.array[int],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    out: wp.array[wp.spatial_vector],
):
    """A coupled solver's proxy-body feedback (:ref:`uipc-coupling`): the force of every contact term of the step on a
    vertex of a proxy body, and its torque about the body's centre of mass at the end of the step, added at the proxy's
    index ``proxy_of_body[b]``. Grid-stride over the live records of libuipc-warp's ``ContactForces``."""
    tid = wp.tid()
    for idx in range(tid, _record_count(rec_counts), nthreads):
        seg, r = _record_at(rec_counts, rec_offsets, idx)
        q = rec_vertices[r]
        _first, count = _term_sides(seg % 5)  # a half-plane term holds its plane after its one vertex
        for k in range(count):
            b = vertex_body[q[k]]
            if b < 0:
                continue
            g = proxy_of_body[b]
            if g < 0:
                continue
            f = _record_force(rec_forces, r, k)
            c = wp.transform_point(body_q[b], body_com[b])
            arm = _record_point(x, q, rec_levers, r, k) - wp.vec3d(wp.float64(c[0]), wp.float64(c[1]), wp.float64(c[2]))
            wp.atomic_add(out, g, wp.spatial_vector(_to32v(f), _to32v(wp.cross(arm, f))))


@wp.kernel
def _proxy_particle_forces(
    rec_vertices: wp.array[wp.vec4i],
    rec_forces: wp.array2d[wp.vec3],
    rec_counts: wp.array[wp.int32],
    rec_offsets: wp.array[wp.int32],
    nthreads: int,
    n_particles: int,
    proxy_of_particle: wp.array[int],
    out: wp.array[wp.vec3],
):
    """A coupled solver's proxy-particle feedback (:ref:`uipc-coupling`): the force of every contact term of the step on
    a proxy particle, added at the proxy's index ``proxy_of_particle[p]``. Grid-stride over the live records of
    libuipc-warp's ``ContactForces``."""
    tid = wp.tid()
    for idx in range(tid, _record_count(rec_counts), nthreads):
        seg, r = _record_at(rec_counts, rec_offsets, idx)
        q = rec_vertices[r]
        _first, count = _term_sides(seg % 5)
        for k in range(count):
            p = q[k]
            if p >= n_particles:
                continue
            g = proxy_of_particle[p]
            if g < 0:
                continue
            wp.atomic_add(out, g, rec_forces[r, k])
