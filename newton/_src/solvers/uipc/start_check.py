# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""SolverUIPC's start: the model's state measured whole, the surfaces that start crossed or at or inside their contact
thickness moved apart, the gaps of the start that bound the default ``d_hat``, and the check of every state a step
takes from ``state_in`` without a sweep.

Every solve that the solver builds measures the model's state with libuipc-warp's ``StartCheck``, on the device, in one
pass over its bounding-volume trees (``_measure_start``). Where surfaces cross, start at or inside their contact
thickness, start inside a solid or under a height field, ``_separate_start`` moves them apart by the smallest
translations of the parts that move as one (``_start_units``: a body with every body its joints and attachments tie to
it, a cloth or a soft body), weighted by their masses, and warns, naming what moved and by how much; what cannot be so
moved is refused (``ValueError``). The solve is then laid out at the moved start (``SolverUIPC._start_shift``), and
every step that takes the model's start from ``state_in`` takes those moves too. ``_start_d_hat_caps`` bounds the
default ``d_hat`` of the parts that start inside their barrier. The positions a step takes from its ``state_in``
without a sweep, those of the first step among them, are checked on the device by the same ``StartCheck``, which the
solver gives its engine (``SolverUIPC._make_engine``); ``_written_failure`` says why such a step failed.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import warp as wp

from newton import GeoType, JointType, NewtonWarning

from .rotations import _quat_rotate_np
from .scene import _D_HAT_GAP_SHARE, _own_elements

if TYPE_CHECKING:
    from .solver_uipc import SolverUIPC


# the gap a separated pair is given, as a share of its d_hat: far inside the barrier's reach, so that the default
# d_hat, which stays below the gaps of the start, keeps most of its value; with a d_hat the solver was given, which it
# keeps, just outside it, so that the barrier holds no energy at the start
_SEPARATION_SHARE = 0.1
_GIVEN_D_HAT_SHARE = 1.01
# how much heavier than its mass a part held by a joint to the world or to a kinematic body counts in the separation:
# such a part moves only where nothing free can, and then its joint takes the move back over the first steps
_ANCHORED_WEIGHT = 1.0e6
# the largest move of a part, as a share of its size (the diagonal of its contact surface's box and twice its
# thickness): a start that needs more is a modelling error, such as a nut threaded through its bolt
_SEPARATION_LIMIT = 0.5
# the parts a warning names before it counts the others
_NAMED = 3


@dataclass
class _StartGaps:
    """The model's state as ``_measure_start`` finds it: libuipc-warp's ``StartMeasurement`` (``measured``), and the
    parts it measured the smallest gaps of.

    A part is the contact points of one contact body (a body, a static shape, a cloth or a soft body; the particles on
    no surface taken as one) in one shape, one contact element and one subscene."""

    measured: object
    # per engine vertex its part (-1: none), and per part its contact body and the largest d_hat of its contact points
    vertex_part: np.ndarray
    part_group: np.ndarray
    part_d_hat: np.ndarray
    # the engine's contact points and the part of each
    points: np.ndarray
    point_part: np.ndarray


def _share(solver: SolverUIPC) -> float:
    """The gap a separated pair is given, as a share of its ``d_hat``: ``_SEPARATION_SHARE``, but just outside a
    ``d_hat`` the solver was given under the barrier (``_GIVEN_D_HAT_SHARE``), which it keeps."""
    if solver._d_hat_given and solver._config.contact_constitution == "ipc":
        return _GIVEN_D_HAT_SHARE
    return _SEPARATION_SHARE


def _contact_groups(solver: SolverUIPC) -> tuple[np.ndarray, np.ndarray]:
    """The engine's contact bodies, with the particles on no surface (each a body of its own) taken as one, per vertex;
    and those particles. The surface vertices are those of the contact triangles and edges: the engine's own list holds
    the particles too where the scene gives it the contact surface (with springs, stitches or the edges of capsules)."""
    eng, layout = solver._engine, solver._scene.layout()
    points = np.asarray(eng.contact_points, np.int64)
    body = eng.body.numpy().astype(np.int64)
    tris = np.asarray(eng.surface["triangles"], np.int64).reshape(-1, 3)
    edges = np.asarray(eng.surface["edges"], np.int64).reshape(-1, 2)
    surface_vertices = np.unique(np.concatenate([tris.reshape(-1), edges.reshape(-1)]))
    codim = np.setdiff1d(points, surface_vertices)
    lone = codim[codim < layout.n_fem]
    group = body.copy()
    group[lone] = int(group.max(initial=-1)) + 1
    return group, lone


def _posed_vertices(solver: SolverUIPC) -> np.ndarray:
    """The engine vertices of the bodies whose start the caller writes into the state (``_Parts.posed_body``), which
    the first step checks on the device."""
    layout = solver._scene.layout()
    posed = np.zeros(layout.n, bool)
    offsets = layout.body_vertex_offsets
    for b in np.flatnonzero(solver._parts.posed_body):
        posed[offsets[b] : offsets[b + 1]] = True
        posed[layout.body_base[b] : layout.body_base[b] + 4] = True
    return posed


def _parts(solver: SolverUIPC) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The parts of the engine's contact points: per vertex its part (-1 for a vertex that is no contact point), per
    part its contact body and largest d_hat, and the contact points with their parts."""
    eng = solver._engine
    points = np.asarray(eng.contact_points, np.int64)
    group, _ = _contact_groups(solver)
    cid, sid = solver._cids, solver._scids
    n_el, n_sub, n_shape = len(solver._enabled), len(solver._subscene_enabled), solver.model.shape_count + 1
    key = ((group * n_shape + solver._vertex_shape + 1) * n_el + cid) * n_sub + sid
    ids, point_part = np.unique(key[points], return_inverse=True)
    vertex_part = np.full(len(group), -1, np.int64)
    vertex_part[points] = point_part
    part_d_hat = np.zeros(len(ids))
    np.maximum.at(part_d_hat, point_part, solver._vertex_d_hat[points])
    return vertex_part, ids // (n_shape * n_el * n_sub), part_d_hat, points, point_part


def _measure_start(solver: SolverUIPC) -> _StartGaps | None:
    """The crossings and the gaps of the model's state, as the engine holds it, measured on the device by
    libuipc-warp's ``StartCheck``; None for an engine without contact points.

    As libuipc's sanity check does at init, it tests the start state without the surfaces that never move (static
    shapes, kinematic particles and bodies), whose contact the solve skips, and without the pairs whose contact elements
    do not collide or whose subscenes do not interact. The gap of a pair is its distance less its contact thickness,
    the sum of its two primitives' thicknesses, each that of its vertices (a free particle's radius, a shape's margin,
    the ``thickness`` of cloth and tetrahedra); a gap within four float32 steps of the pair's largest coordinate counts
    as contact (Newton's positions are float32, and surfaces placed in touching contact come out that far apart). Every
    pair of primitives is tested, with the pairs inside a cloth or a soft body (it collides with itself), but not the
    edges of a body against its own triangles; contact ignores the inside of a rigid body. Not tested: the pairs with a
    body whose start the caller writes into the state (``_Parts.posed_body``: a kinematic body, and a link that the
    model leaves at the identity where forward kinematics puts it elsewhere), which the first step checks on the
    device.
    """
    eng, check = solver._engine, solver._start_check
    if eng is None or check is None or len(eng.contact_points) == 0:
        return None
    vertex_part, part_group, part_d_hat, points, point_part = _parts(solver)
    measured = check.measure(share=_share(solver), groups=vertex_part, include=~_posed_vertices(solver))
    if measured is None:
        return None
    return _StartGaps(measured, vertex_part, part_group, part_d_hat, points, point_part)


def _start_units(solver: SolverUIPC) -> tuple[np.ndarray, np.ndarray, np.ndarray, _Members]:
    """The parts that the separation moves as one rigid translation, so that nothing in them is strained: per engine
    vertex its unit (-1 for a vertex that never moves: a static shape's), per unit its inverse weight and its largest
    move, and per unit the Newton particles and bodies in it.

    A unit is a set of particles and bodies joined by the triangles, tetrahedra, bending edges and springs of the
    particles, the particle-body attachments, and the enabled joints between two bodies that move. Its weight is its
    mass, a million times that where a joint holds it to the world (but a free joint) or to a body that does not move
    (it moves only where nothing free can, and its joint pulls it back); a unit with a fixed particle, a kinematic body
    or a body whose start the caller writes, or a coupled solver's proxy, never moves. Its largest move is half its
    size: the diagonal of the box of its contact vertices and twice their largest thickness; a unit of free particles,
    which nothing can thread, moves any distance."""
    model, layout = solver.model, solver._scene.layout()
    n_p, n_b = model.particle_count, model.body_count
    links = []
    for indices, k in ((model.tri_indices, 3), (model.tet_indices, 4), (model.spring_indices, 2)):
        if indices is not None and len(indices):
            cells = indices.numpy().reshape(-1, k).astype(np.int64)
            links += [cells[:, [0, j]] for j in range(1, k)]
    if model.edge_count:
        edges = model.edge_indices.numpy().reshape(-1, 4).astype(np.int64)
        for j in range(1, 4):
            ok = (edges[:, 0] >= 0) & (edges[:, j] >= 0)
            links.append(edges[ok][:, [0, j]])
    if model.attachment_particle_body_count:
        links.append(
            np.stack(
                [
                    model.attachment_particle_body_particle.numpy().astype(np.int64),
                    n_p + model.attachment_particle_body_body.numpy().astype(np.int64),
                ],
                axis=1,
            )
        )
    # the bodies that do not move: kinematic ones, those whose start the caller writes, and a coupled solver's proxies,
    # whose state the coupler writes
    still_body = solver._parts.kinematic_body | solver._parts.posed_body if n_b else np.zeros(0, bool)
    if n_b and solver._proxy_body is not None and len(solver._proxy_body) == n_b:
        still_body = still_body | solver._proxy_body
    anchored = np.zeros(n_p + n_b, bool)
    if model.joint_count:
        jp = model.joint_parent.numpy().astype(np.int64)
        jc = model.joint_child.numpy().astype(np.int64)
        jt = model.joint_type.numpy()
        on = model.joint_enabled.numpy() != 0
        both = on & (jp >= 0) & (jc >= 0)
        moving = both & ~still_body[np.maximum(jp, 0)] & ~still_body[np.maximum(jc, 0)]
        links.append(np.stack([n_p + jp[moving], n_p + jc[moving]], axis=1))
        # a joint to the world (but a free one) or to a body that does not move holds the other side
        to_world = on & (jp < 0) & (jc >= 0) & (jt != int(JointType.FREE))
        anchored[n_p + jc[to_world]] = True
        held = both & ~moving
        anchored[n_p + jc[held & still_body[np.maximum(jp, 0)]]] = True
        anchored[n_p + jp[held & still_body[np.maximum(jc, 0)]]] = True
    pairs = np.concatenate(links) if links else np.zeros((0, 2), np.int64)
    label = _components(n_p + n_b, pairs)
    _, unit_of = np.unique(label, return_inverse=True)
    nu = int(unit_of.max(initial=-1)) + 1
    mass = np.zeros(nu)
    if n_p:
        np.add.at(mass, unit_of[:n_p], model.particle_mass.numpy().astype(np.float64))
    if n_b:
        np.add.at(mass, unit_of[n_p:], model.body_mass.numpy().astype(np.float64))
    fixed = np.zeros(nu, bool)
    if n_p:
        held_particle = solver._parts.fixed_particle
        if solver._proxy_particle is not None and len(solver._proxy_particle) == n_p:
            held_particle = held_particle | solver._proxy_particle
        np.logical_or.at(fixed, unit_of[:n_p], held_particle)
    if n_b:
        np.logical_or.at(fixed, unit_of[n_p:], still_body)
    held_unit = np.zeros(nu, bool)
    np.logical_or.at(held_unit, unit_of, anchored)
    inverse = np.where(
        fixed | (mass <= 0.0), 0.0, 1.0 / np.maximum(mass * np.where(held_unit, _ANCHORED_WEIGHT, 1.0), 1e-300)
    )
    # the engine's vertices: particles first (engine index = particle index), the bodies' pseudo-vertices and surfaces
    units = np.full(layout.n, -1, np.int64)
    units[:n_p] = unit_of[:n_p]
    if n_b:
        offsets = np.asarray(layout.body_vertex_offsets, np.int64)[: n_b + 1]
        units[offsets[0] : offsets[-1]] = np.repeat(unit_of[n_p:], np.diff(offsets))
        base = np.asarray(layout.body_base, np.int64)[:n_b]
        units[(base[:, None] + np.arange(4)).reshape(-1)] = np.repeat(unit_of[n_p:], 4)
    # the largest move: half the size of the unit's contact vertices
    x = solver._engine.vm.x.numpy()
    points = np.asarray(solver._engine.contact_points, np.int64)
    on = points[units[points] >= 0]
    lo = np.full((nu, 3), np.inf)
    hi = np.full((nu, 3), -np.inf)
    np.minimum.at(lo, units[on], x[on])
    np.maximum.at(hi, units[on], x[on])
    thick = np.zeros(nu)
    np.maximum.at(thick, units[on], solver._vertex_thickness[on])
    size = np.where(np.isfinite(lo[:, 0]), np.linalg.norm(hi - lo, axis=1), 0.0) + 2.0 * thick
    limit = _SEPARATION_LIMIT * size
    # a unit of free particles only, which nothing can thread, moves any distance
    tris = np.asarray(solver._engine.surface["triangles"], np.int64).reshape(-1)
    edges = np.asarray(solver._engine.surface["edges"], np.int64).reshape(-1)
    surface = np.zeros(nu, bool)
    on_surface = np.concatenate([tris, edges])
    on_surface = on_surface[units[on_surface] >= 0]
    surface[units[on_surface]] = True
    limit[~surface] = np.inf
    return units, inverse, limit, _Members(unit_of, n_p)


class _Members:
    """The Newton particles and bodies of every unit, ``members[u] = (particles, bodies)``, from the unit of every
    particle and body (``unit_of``: the particles' then the bodies')."""

    def __init__(self, unit_of: np.ndarray, n_particles: int):
        self.order = np.argsort(unit_of, kind="stable")
        self.bounds = np.searchsorted(unit_of[self.order], np.arange(int(unit_of.max(initial=-1)) + 2))
        self.n_particles = n_particles

    def __getitem__(self, u: int) -> tuple[np.ndarray, np.ndarray]:
        nodes = self.order[self.bounds[u] : self.bounds[u + 1]]
        return nodes[nodes < self.n_particles], nodes[nodes >= self.n_particles] - self.n_particles


def _components(n: int, pairs: np.ndarray) -> np.ndarray:
    """The connected components of ``n`` nodes joined by ``pairs``: the smallest node of each node's component."""
    label = np.arange(n)
    if not len(pairs):
        return label
    while True:
        low = np.minimum(label[pairs[:, 0]], label[pairs[:, 1]])
        if np.array_equal(label[pairs[:, 0]], low) and np.array_equal(label[pairs[:, 1]], low):
            return label
        np.minimum.at(label, pairs[:, 0], low)
        np.minimum.at(label, pairs[:, 1], low)
        while True:  # pointer jumping
            nxt = label[label]
            if np.array_equal(nxt, label):
                break
            label = nxt


def _heightfield_constraints(solver: SolverUIPC, units: np.ndarray, inverse: np.ndarray):
    """The contact points of moving units under a static height field that they collide with, which a height field's
    open surface does not hold (Newton takes the space under it as solid, as its soft contacts do): the conditions
    that lift each such unit clear of the field, along the normal of the field's triangle above the point, by the
    point's depth below that triangle's plane, its thickness and the gap of a separated pair. Returns
    ``((a, b, normal, c), exempt, deepest)`` for ``StartCheck.separate`` (``exempt``: the fields' vertices, whose
    measured pairs with those units point the wrong way; ``deepest``: ``(vertex, shape, depth)``), or None where no
    point is under a field."""
    model = solver.model
    if model.shape_count == 0 or not solver._parts.obstacle_shapes:
        return None
    types = model.shape_type.numpy()
    shape_body = model.shape_body.numpy()
    obstacles = list(solver._parts.obstacle_shapes)
    fields = [s for s in obstacles if types[s] == int(GeoType.HFIELD) and shape_body[s] < 0]
    if not fields:
        return None
    from .scene import _heightfield_mesh  # noqa: PLC0415

    eng, layout = solver._engine, solver._scene.layout()
    x = eng.vm.x.numpy()
    points = np.asarray(eng.contact_points, np.int64)
    points = points[(units[points] >= 0) & (inverse[np.maximum(units[points], 0)] > 0.0)]
    xform = model.shape_transform.numpy().astype(np.float64)
    exempt = np.zeros(layout.n, bool)
    a, normal, c, deepest = [], [], [], None
    for s in fields:
        v, f = _heightfield_mesh(model, s)
        k = obstacles.index(s)
        first = int(layout.obstacle_offsets[k])
        exempt[first : int(layout.obstacle_offsets[k + 1])] = True
        if not len(f) or not len(points):
            continue
        meets = solver._enabled[solver._cids[points], solver._cids[first]]
        meets &= solver._subscene_enabled[solver._scids[points], solver._scids[first]]
        if solver._contact_exclusions is not None:  # the shapes whose pairs with the field do not collide
            meets &= ~solver._contact_exclusions.apart(solver._vertex_shape[points], np.full(len(points), s))
        q = xform[s, 3:7]
        local = _quat_rotate_np(np.array([-q[0], -q[1], -q[2], q[3]]), x[points] - xform[s, :3])
        field = model.shape_source[s]
        tri, height, nrm = _field_under(v, f, int(field.nrow), int(field.ncol), local[:, :2])
        depth = height - local[:, 2]
        under = np.flatnonzero(meets & (tri >= 0) & (depth > 0.0))
        for j in under:
            p = int(points[j])
            gap = _share(solver) * solver._vertex_d_hat[p]
            # below the triangle's plane by (height - z) times the z of its unit normal
            a.append(int(units[p]))
            normal.append(_quat_rotate_np(q, nrm[j]))
            c.append(depth[j] * float(nrm[j][2]) + solver._vertex_thickness[p] + gap)
            if deepest is None or depth[j] > deepest[2]:
                deepest = (p, s, float(depth[j]))
    if not a:
        return None
    a = np.asarray(a, np.int64)
    return (a, np.full(len(a), -1, np.int64), np.asarray(normal), np.asarray(c)), exempt, deepest


def _field_under(v: np.ndarray, f: np.ndarray, nrow: int, ncol: int, xy: np.ndarray):
    """For points ``xy`` in a height field's frame, the triangle of the field's grid (``_heightfield_mesh``: cell
    ``(r, c)`` split into two triangles) over each (-1 outside the field), the field's height there and that triangle's
    unit normal, z up."""
    x0, y0 = v[0, 0], v[0, 1]
    dx = (v[ncol - 1, 0] - x0) / max(ncol - 1, 1)
    dy = (v[(nrow - 1) * ncol, 1] - y0) / max(nrow - 1, 1)
    c = np.floor((xy[:, 0] - x0) / dx).astype(np.int64)
    r = np.floor((xy[:, 1] - y0) / dy).astype(np.int64)
    inside = (c >= 0) & (c <= ncol - 2) & (r >= 0) & (r <= nrow - 2)
    c, r = np.clip(c, 0, ncol - 2), np.clip(r, 0, nrow - 2)
    cell = r * (ncol - 1) + c
    tri = np.full(len(xy), -1, np.int64)
    height = np.full(len(xy), np.nan)
    nrm = np.zeros((len(xy), 3))
    for k in (0, 1):
        t = 2 * cell + k
        a, b, cc = v[f[t, 0]], v[f[t, 1]], v[f[t, 2]]
        e1, e2 = b[:, :2] - a[:, :2], cc[:, :2] - a[:, :2]
        det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        rr = xy - a[:, :2]
        u = (rr[:, 0] * e2[:, 1] - rr[:, 1] * e2[:, 0]) / det
        w = (e1[:, 0] * rr[:, 1] - e1[:, 1] * rr[:, 0]) / det
        hit = inside & (tri < 0) & (u >= -1e-12) & (w >= -1e-12) & (u + w <= 1.0 + 1e-12)
        n = np.cross(b - a, cc - a)
        n /= np.linalg.norm(n, axis=1)[:, None]
        n *= np.where(n[:, 2:3] < 0.0, -1.0, 1.0)
        tri[hit] = t[hit]
        height[hit] = (a[:, 2] + u * (b[:, 2] - a[:, 2]) + w * (cc[:, 2] - a[:, 2]))[hit]
        nrm[hit] = n[hit]
    return tri, height, nrm


def _separate_start(solver: SolverUIPC, gaps: _StartGaps | None) -> tuple[np.ndarray, np.ndarray] | None:
    """Move apart the surfaces of the model's state that cross, start at or inside their contact thickness, start
    inside a solid or under a height field (:ref:`uipc-start`): libuipc-warp's ``StartCheck.separate`` on the units of
    ``_start_units``, which gives every pair in contact a gap of ``_SEPARATION_SHARE`` of its ``d_hat``. The engine's
    positions are moved; returns the move of every body and of every particle (None: nothing moved), and warns, naming
    what moved and by how much. Raises ``ValueError`` where the start cannot be so separated."""
    if gaps is None:
        return None
    measured = gaps.measured
    units, inverse, limit, members = _start_units(solver)
    fields = _heightfield_constraints(solver, units, inverse)
    if measured.valid and fields is None:
        return None
    check = solver._start_check
    include = ~_posed_vertices(solver)
    separation = check.separate(
        units,
        inverse,
        share=_share(solver),
        limit=limit,
        include=include,
        groups=gaps.vertex_part,
        constraints=None if fields is None else fields[0],
        exempt=None if fields is None else fields[1],
    )
    if separation.failure is not None:
        raise ValueError(_separation_failure(solver, separation, members, inverse))
    after = _heightfield_constraints(solver, units, inverse)
    if after is not None:
        p, s, depth = after[2]
        raise ValueError(
            f"SolverUIPC: {_describe_vertex(solver, p)} starts {depth:.6g} m under height field shape {s}, and moving "
            "it out of the field pushes it into other surfaces. Newton takes the space under a height field as "
            "solid: place it above the field."
        )
    gaps.measured = separation.measurement
    model = solver.model
    body_shift = np.zeros((model.body_count, 3))
    particle_shift = np.zeros((model.particle_count, 3))
    for u in separation.moved:
        particles, bodies = members[u]
        particle_shift[particles] = separation.translation[u]
        body_shift[bodies] = separation.translation[u]
    if fields is not None:
        for u in np.unique(fields[0][0]):
            separation.causes.setdefault(int(u), {"kind": "height field", "shape": fields[2][1], "gap": -fields[2][2]})
    # a solve built again at the same start (notify_model_changed) warns once
    seen = (tuple(separation.moved.tolist()), np.round(separation.translation[separation.moved], 12).tobytes())
    if seen != getattr(solver, "_separation_warned", None):
        solver._separation_warned = seen
        _warn_separation(solver, separation, members, inverse)
    return body_shift, particle_shift


def _describe_unit(solver: SolverUIPC, members: tuple) -> str:
    """The Newton particles and bodies of a unit."""
    particles, bodies = members
    names = []
    if len(bodies) == 1:
        names.append(_describe_vertex(solver, int(solver._scene.layout().body_base[bodies[0]]), body=int(bodies[0])))
    elif len(bodies):
        names.append(
            f"bodies {int(bodies[0])} to {int(bodies[-1])}"
            if bodies[-1] - bodies[0] + 1 == len(bodies)
            else f"{len(bodies)} bodies from body {int(bodies[0])}"
        )
    if len(particles) == 1:
        names.append(f"particle {int(particles[0])}")
    elif len(particles):
        names.append(
            f"particles {int(particles[0])} to {int(particles[-1])}"
            if particles[-1] - particles[0] + 1 == len(particles)
            else f"{len(particles)} particles from particle {int(particles[0])}"
        )
    return " with ".join(names) if names else "nothing"


def _describe_side(solver: SolverUIPC, info: dict, members: list) -> str:
    """The other side of what made a unit move: a half plane, a height field, or its unit or vertex."""
    if info.get("kind") == "half plane":
        return f"plane shape {solver._planes[2][info['plane']]}"
    if info.get("kind") == "height field":
        return f"height field shape {info['shape']}"
    other = info.get("other", -1)
    if other is not None and other >= 0:
        return _describe_unit(solver, members[other])
    vertex = info.get("other_vertex", -1)
    return _describe_vertex(solver, int(vertex)) if vertex is not None and vertex >= 0 else "a static surface"


def _warn_separation(solver: SolverUIPC, separation, members: list, inverse: np.ndarray) -> None:
    """Warn of the parts the separation moved: the largest moves first, each with its distance and direction, and why
    the first moved."""
    moved = sorted(separation.moved.tolist(), key=lambda u: -float(np.linalg.norm(separation.translation[u])))
    if not moved:
        return
    shown = []
    for u in moved[:_NAMED]:
        t = separation.translation[u]
        d = float(np.linalg.norm(t))
        held = " (held by a joint, which pulls it back)" if inverse[u] > 0.0 and _held(solver, members[u]) else ""
        along = ", ".join(f"{v + 0.0:.3g}" for v in t / d)  # + 0.0: no "-0"
        shown.append(f"{_describe_unit(solver, members[u])} by {d:.3g} m along ({along}){held}")
    more = len(moved) - _NAMED
    listed = "; ".join(shown) + (f"; and {more} more part{'s' if more > 1 else ''}" if more > 0 else "")
    first = moved[0]
    info = separation.causes.get(first, {})
    why = ""
    if info:
        other = _describe_side(solver, info, members)
        if info["kind"] in ("crossing", "inside", "height field"):
            how = {"crossing": "crossed", "inside": "started inside", "height field": "started under"}[info["kind"]]
            why = f" ({_describe_unit(solver, members[first])} {how} {other})"
        else:
            distance, thickness = info.get("distance", 0.0), info.get("thickness", 0.0)
            if info["kind"] == "half plane":  # measured from the plane's own surface, its margin in the thickness
                margin = float(solver.model.shape_margin.numpy()[solver._planes[2][info["plane"]]])
                distance, thickness = distance + margin, thickness + margin
            why = (
                f" ({_describe_unit(solver, members[first])} started {distance:.6g} m from {other}, at or inside "
                f"their contact thickness of {thickness:.6g} m)"
            )
    warnings.warn(
        f"SolverUIPC moved parts of the model's start apart, whose surfaces crossed or started at or inside their "
        f"contact thickness{why}: {listed}. The barrier needs surfaces that start apart; each pair that was in contact "
        f"now starts {_share(solver):g} of its d_hat apart. Every step that takes the model's start from state_in "
        "takes these moves too. Place the parts apart to keep their placement (see The start in Newton's UIPC solver "
        "guide).",
        NewtonWarning,
        stacklevel=5,
    )


def _held(solver: SolverUIPC, members: tuple) -> bool:
    """Whether a unit's bodies are held by a joint to the world or to a body that does not move."""
    model = solver.model
    bodies = members[1]
    if not len(bodies) or not model.joint_count:
        return False
    jp = model.joint_parent.numpy()
    jc = model.joint_child.numpy()
    jt = model.joint_type.numpy()
    mine = np.isin(jc, bodies) & ~np.isin(jp, bodies)
    return bool(np.any(mine & (jt != int(JointType.FREE))))


def _separation_failure(solver: SolverUIPC, separation, members: list, inverse: np.ndarray) -> str:
    """Why the start cannot be separated, in Newton's names."""
    failed = separation.failed or {}
    kind = failed.get("kind")
    vertices = failed.get("vertices") or ()
    unit, other = failed.get("unit", -1), failed.get("other", -1)

    one_part = "of one unit" in separation.failure

    def name(u, v=None):
        if u is not None and u >= 0 and not (one_part and v is not None):
            return _describe_unit(solver, members[u])
        return _describe_vertex(solver, int(v)) if v is not None else "a static surface"

    if kind == "half plane":
        one, two = name(unit, vertices[0] if vertices else None), f"plane shape {solver._planes[2][failed['plane']]}"
    elif kind == "inside":
        tris = solver._start_check.surface_triangles(int(failed["plane"]))
        one, two = name(unit, vertices[0] if vertices else None), name(other, int(tris[0, 0]))
    elif kind == "crossing":
        one, two = name(unit, vertices[0]), name(other, vertices[2])
    elif vertices:
        one, two = name(unit, vertices[0]), name(other, vertices[-1])
    elif "unit" in failed:
        one, two = name(unit), name(other) if other is not None and other >= 0 else "what it meets"
    else:
        one, two = "parts of the model", "each other"
    what = {
        "crossing": f"the surfaces of {one} and {two} intersect in the model's state",
        "inside": f"{one} starts inside {two}",
    }.get(kind, f"{one} and {two} start at or inside their contact thickness")
    reason = separation.failure
    if "of one unit" in reason:
        why = (
            "they are parts of one assembly that the solver moves only as a whole (bodies joined by joints, particles "
            "joined by triangles, tetrahedra, springs or attachments)"
        )
    elif "never move" in reason:
        why = "neither of them moves: a static shape, a kinematic body or particle, or a part held by one"
    elif "limit" in reason:
        t = failed.get("translation")
        dist = f" by {np.linalg.norm(t):.6g} m" if t is not None else ""
        why = f"moving them apart would move {one}{dist}, more than half its size"
    elif "rounds" in reason:
        why = "moving them apart pushes them into other surfaces"
    else:
        why = reason
    return (
        f"SolverUIPC: {what}, and the solver cannot move them apart: {why}. The barrier needs surfaces that start "
        "apart, by more than their contact thickness: place them apart (see The start in Newton's UIPC solver guide)."
    )


def _check_start(solver: SolverUIPC, gaps: _StartGaps | None) -> None:
    """Raise ``ValueError`` where the start is still not one the barrier takes (``_separate_start`` moved apart what it
    could, and refused the rest); warn when a ``d_hat`` the solver was given starts a pair inside it.

    The engine holds the model's state. The pairs with a body whose start the caller writes into the state are left to
    the first step, which takes every body's pose from its ``state_in`` and checks them on the device, captured or not,
    as it checks every state written between steps (:ref:`uipc-start`).
    """
    if gaps is None:
        return
    measured = gaps.measured
    if not measured.valid:  # not after a separation: kept for a measurement taken without one
        raise ValueError(
            "SolverUIPC: surfaces of the model's state cross or start at or inside their contact thickness, and were not "
            "moved apart (see The start in Newton's UIPC solver guide)."
        )
    if solver._d_hat_given and solver._config.contact_constitution == "ipc":
        _warn_inside_d_hat(solver, gaps)


def _warn_inside_d_hat(solver: SolverUIPC, gaps: _StartGaps) -> None:
    """Warn of the pairs whose start gap is inside the ``d_hat`` the solver was given, naming the closest."""
    closest = gaps.measured.closest
    d_hat = solver._config.d_hat
    if closest is None or closest["gap"] >= d_hat:
        return
    gap = closest["gap"]
    inside = gaps.measured.group_min_gap < d_hat
    n = max(int(inside.sum()) - 2, 0)
    more = f" ({n} more part{'s' if n > 1 else ''} start{'' if n > 1 else 's'} inside it too)" if n else ""
    vertices = closest["vertices"]
    one = _describe_vertex(solver, vertices[0])
    other = (
        f"plane shape {solver._planes[2][closest['plane']]}"
        if closest["kind"] == "half plane"
        else _describe_vertex(solver, vertices[-1])
    )
    warnings.warn(
        f"SolverUIPC: {one} and {other} start {gap:.6g} m apart beyond their contact thickness, inside the d_hat of "
        f"{d_hat:g} m{more}. The barrier starts compressed there and pushes them apart in the first steps, with the "
        f"energy it holds. Pass a contact_d_hat below {gap:.6g} m, or leave it unset: the default stays below the gaps "
        "of the start (see The barrier distance d_hat in Newton's UIPC solver guide).",
        NewtonWarning,
        stacklevel=4,
    )


def _start_d_hat_caps(solver: SolverUIPC, gaps: _StartGaps | None) -> tuple[np.ndarray, np.ndarray] | None:
    """The bounds that the gaps of the start put on the default ``d_hat`` (:ref:`uipc-d-hat`): one per shape and one per
    particle (``inf`` where none applies), or None where no bound is below the values of the solve ``gaps`` measured.

    A pair of parts, or a part and a half plane, that starts with a gap above its float32 slack (a valid start) and
    inside its barrier, its smallest gap below the pair's ``d_hat`` (the smaller of its two primitives' values,
    libuipc-warp's rule for the scenes it builds from arrays; the part's own against a half plane), bounds the ``d_hat``
    of the part whose value the pair takes (the smaller one; both of two equal ones) to ``_D_HAT_GAP_SHARE`` of that
    gap: the measurement gives every part the smallest such gap of its pairs (``StartMeasurement.group_min_gap``,
    which follows the engine's rule). Every pair of primitives of the two parts then starts outside its barrier, and a
    part with the larger value keeps it against everything else. The pairs inside a cloth or a soft body, which
    collides with itself, bound it as the pairs of two parts do.
    """
    if gaps is None:
        return None
    measured = gaps.measured.group_min_gap
    part_cap = np.full(len(gaps.part_group), np.inf)
    n = min(len(measured), len(part_cap))
    part_cap[:n] = _D_HAT_GAP_SHARE * measured[:n]
    if not np.isfinite(part_cap).any():
        return None
    model = solver.model
    vertex_cap = part_cap[gaps.point_part]
    points = gaps.points
    shape_cap = np.full(model.shape_count, np.inf)
    on_shape = solver._vertex_shape[points] >= 0
    np.minimum.at(shape_cap, solver._vertex_shape[points[on_shape]], vertex_cap[on_shape])
    particle_cap = np.full(model.particle_count, np.inf)
    on_particle = points < model.particle_count
    np.minimum.at(particle_cap, points[on_particle], vertex_cap[on_particle])
    return shape_cap, particle_cap


def _describe_vertex(solver: SolverUIPC, v: int, body: int | None = None) -> str:
    """The Newton particle, body or shape that engine vertex ``v`` belongs to."""
    layout = solver._scene.layout()
    if body is None:
        if v < layout.n_fem:
            return f"particle {v}"
        if v < layout.obstacle_offsets[-1]:
            k = int(np.searchsorted(layout.obstacle_offsets, v, side="right")) - 1
            return f"static shape {solver._parts.obstacle_shapes[k]}"
        surface = int(np.searchsorted(layout.body_vertex_offsets, v, side="right")) - 1
        dof = int(np.searchsorted(layout.body_base, v, side="right")) - 1
        b = dof if 0 <= dof < len(layout.body_base) and v < layout.body_base[dof] + 4 else surface
    else:
        b = body
    label = solver.model.body_label[b] if b < len(solver.model.body_label) else ""
    return f"body {b}" + (f" ({label!r})" if label and label != f"body_{b}" else "")


def _written_failure(solver: SolverUIPC, report: dict) -> str:
    """What failed a step whose ``state_in`` put surfaces through each other, a point inside a solid, or surfaces at or
    inside their contact thickness, as a sentence without its subject's capital: the pair of ``report``, the report of
    libuipc-warp's ``StartCheck`` (the first crossing, or else a point inside or a pair of the smallest gap), named as
    Newton's particles, bodies and shapes, with independent worlds in its world."""
    vertices = report["vertices"]
    world = ""
    if "world" in report:
        world = f" in world {int(solver._status_entries[report['world']])}"
    if report["kind"] == "crossing":
        edge, triangle = _describe_vertex(solver, vertices[0]), _describe_vertex(solver, vertices[2])
        n = report["crossings"]
        return (
            f"the state the step took from state_in{world} puts the surfaces of {edge} and {triangle} through each "
            f"other: {n} edge{'s' if n > 1 else ''} of one cross triangles of the other"
        )
    if report["kind"] == "inside":
        tris = solver._start_check.surface_triangles(int(report["surface"]))
        return (
            f"the state the step took from state_in{world} puts {_describe_vertex(solver, vertices[0])} inside "
            f"{_describe_vertex(solver, int(tris[0, 0]))}"
        )
    distance, thickness = report["distance"], report["thickness"]
    one = _describe_vertex(solver, vertices[0])
    if report["kind"] == "half plane":  # measured from the plane's own surface, its margin in the thickness
        shape = int(solver._planes[2][report["plane"]])
        margin = float(solver.model.shape_margin.numpy()[shape])
        distance, thickness = distance + margin, thickness + margin
        other = f"plane shape {shape}"
    else:
        other = _describe_vertex(solver, vertices[-1])
    rounding = ", up to the rounding of float32 positions" if distance > thickness else ""
    return (
        f"the state the step took from state_in{world} puts {one} and {other} {distance:.6g} m apart, at or inside "
        f"their contact thickness ({thickness:.6g} m{rounding})"
    )


def _start_shift_arrays(solver: SolverUIPC) -> None:
    """The moves of the start on the device, which a step takes where ``state_in`` holds the model's start
    (``kernels_state._load_particles``, ``kernels_state._load_bodies``): per body its start pose in float32, as the
    solve was laid out from it (``_Parts.body_start_q``), and its move; per particle its start position and move. Empty
    arrays where nothing of that kind moved."""
    model, device = solver.model, solver.model.device
    shift = solver._start_shift
    body_shift = np.zeros((0, 3)) if shift is None else shift[0]
    particle_shift = np.zeros((0, 3)) if shift is None else shift[1]
    if not np.any(body_shift):
        body_shift = np.zeros((0, 3))
    if not np.any(particle_shift):
        particle_shift = np.zeros((0, 3))
    start_q = solver._parts.body_start_q if len(body_shift) else np.zeros((0, 7))
    solver._body_start = wp.array(np.asarray(start_q, np.float32), dtype=wp.transform, device=device)
    solver._body_shift = wp.array(np.asarray(body_shift, np.float64), dtype=wp.vec3d, device=device)
    start_x = model.particle_q.numpy() if len(particle_shift) else np.zeros((0, 3), np.float32)
    solver._particle_start = wp.array(np.asarray(start_x, np.float32), dtype=wp.vec3, device=device)
    solver._particle_shift = wp.array(np.asarray(particle_shift, np.float64), dtype=wp.vec3d, device=device)


def _solids(solver: SolverUIPC) -> np.ndarray:
    """Per engine vertex whether it is on a solid's surface, whose inside no other body's point may start in: the
    shapes but height fields, finite planes and meshes that are not solid (:attr:`~newton.Mesh.is_solid`), and the
    particles of the tetrahedra the solver simulates. Cloth is a shell: what it encloses is outside it."""
    model, layout = solver.model, solver._scene.layout()
    solid = np.zeros(layout.n, bool)
    shape = solver._vertex_shape
    on = shape >= 0
    if on.any():
        types = model.shape_type.numpy()
        ok = (types != int(GeoType.HFIELD)) & (types != int(GeoType.PLANE))
        for s in np.flatnonzero((types == int(GeoType.MESH)) | (types == int(GeoType.CONVEX_MESH))).tolist():
            source = model.shape_source[s]
            if source is not None and not getattr(source, "is_solid", True):
                ok[s] = False
        solid[on] = ok[shape[on]]
    own_tets = _own_elements(model)[1]
    if own_tets.any():
        solid[np.unique(model.tet_indices.numpy().reshape(-1, 4)[own_tets])] = True
    return solid.astype(np.int32)
