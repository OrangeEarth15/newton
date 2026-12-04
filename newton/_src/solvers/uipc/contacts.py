# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""SolverUIPC's contact: which pairs collide, and the contact rows it writes.

libuipc's contact tabular from Newton's collision groups, worlds, collide flags, filter pairs and friction
coefficients (``_contact_elements``), checked against ``Model.shape_contact_pairs``; what AL-IPC contact refuses; and
the rows of ``CONTACT_F``, one per contact term of a step with a force, from libuipc-warp's contact records
(``_write_contacts``, which ``observables.write`` calls with the step's other observables), records that a coupled
solver's proxy feedback reads too.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import warp as wp

from newton import Model, ModelBuilder, ParticleFlags, ShapeFlags, State
from newton.solvers import SolverBase

from .kernels_contacts import _contact_rows, _records_due, _records_written
from .scene import _colliding_shapes, _kinematic_bodies, _own_elements, _proxy_bodies, _proxy_particles

if TYPE_CHECKING:
    from .scene import _Worlds
    from .solver_uipc import SolverUIPC


# threads per block of the contact rows of CONTACT_F, whose grid strides over the records of the step's contact terms
_CONTACT_ROW_BLOCK = 256


@dataclass
class _Export:
    """libuipc-warp's ``ContactForces`` of the engine and what the contact rows and the proxies' feedback read besides
    it (``SolverUIPC._contact_export``, made by ``_make_contact_export``)."""

    records: object  # libuipc-warp's ContactForces: the records of every slot of the engine's contact lists
    records_of: wp.array  # (1,): the step count when the records were written, -1 for never
    records_stale: wp.array  # (1,): whether the records are not those of the last step
    threads: int  # the threads of the kernels over the records, a grid that strides over them
    records_graph: object = None  # the graph that brings the records up to date outside a capture (_refresh_records)
    # CONTACT_F's rows: the shape of every engine vertex (-1 elsewhere), and the half planes' shapes, points and
    # normals, which only the rows of a vertex / half-plane term read; None for the proxies' feedback alone, the planes'
    # None without a half plane
    vertex_shape: wp.array | None = None
    # the radius of every sphere and capsule laid out as its centre point or segment, 0 for the other shapes
    shape_core: wp.array | None = None
    plane_shape: wp.array | None = None
    plane_P: wp.array | None = None
    plane_N: wp.array | None = None


def _compatible_groups(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Newton's collision-group rule for two shapes that take part in shape contact (``shape_contact_pairs.py``): a
    positive group meets itself and every negative group, a negative group every group but itself. A shape of group 0
    takes part in no shape pair."""
    return np.where(a > 0, (a == b) | (b < 0), a != b) & (a != 0) & (b != 0)


def _compatible_worlds(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """A global entity (world -1) meets every world, a local one its own world only."""
    return (a == b) | (a == -1) | (b == -1)


@dataclass
class _ContactElements:
    """libuipc contact elements for a model and the contact model of every pair of them (:ref:`uipc-contact`). Element 0
    is libuipc's default element; it holds no vertex."""

    shape: np.ndarray  # (shape_count,): the element of every shape the solver lays out, -1 for the others
    particle: np.ndarray  # (particle_count,): the element of every particle
    on_mesh: np.ndarray  # (particle_count,): the particles of cloth and tetrahedra
    enabled: np.ndarray  # (count, count): whether the two elements collide
    mu: np.ndarray  # (count, count): their friction coefficient
    mu_static: np.ndarray  # (count, count): their static friction coefficient, at least mu (shape_material_mu_static)
    # (k, 2): the pairs of shapes, the smaller first, that the elements enable and that do not collide (libuipc-warp's
    # ContactExclusions, the shapes its parts): Newton's filter pairs, or what a pair array assigned to the model leaves
    # out
    excluded: np.ndarray = None

    def __post_init__(self):
        if self.excluded is None:
            self.excluded = np.zeros((0, 2), np.int64)

    @property
    def count(self) -> int:
        return len(self.enabled)


def _attachment_keys(model: Model, by_world: bool) -> tuple[np.ndarray, np.ndarray, dict[int, tuple]]:
    """For the particle-body attachments (:ref:`uipc-attachments`): which bodies particles are attached to, a key for
    every body, and for every attached particle the sorted keys of its bodies. A key is the body's index, or with
    ``by_world`` (several worlds, which subscenes keep apart) its offset in its world (a global body: ``-1 - index``),
    so that the copies of a body in replicated worlds share it, as ``_filter_classes`` keys shapes."""
    attached = np.zeros(model.body_count, bool)
    body_key = np.zeros(model.body_count, np.int64)
    if model.attachment_particle_body_count == 0:
        return attached, body_key, {}
    bodies = model.attachment_particle_body_body.numpy().astype(np.int64)
    particles = model.attachment_particle_body_particle.numpy().astype(np.int64)
    key = np.arange(model.body_count, dtype=np.int64)
    if by_world:
        world = model.body_world.numpy().astype(np.int64)
        local = world >= 0
        start = np.full(max(int(world.max(initial=-1)) + 1, 1), model.body_count, np.int64)
        np.minimum.at(start, world[local], np.flatnonzero(local))
        key = np.where(local, key - start[np.maximum(world, 0)], -1 - key)
    attached[bodies] = True
    body_key[bodies] = key[bodies]
    of_particle: dict[int, set] = {}
    for p, b in zip(particles.tolist(), bodies.tolist(), strict=True):
        of_particle.setdefault(p, set()).add(int(key[b]))
    return attached, body_key, {p: tuple(sorted(k)) for p, k in of_particle.items()}


def _contact_elements(
    model: Model, worlds: _Worlds | None = None, aims: bool = False, aim_particles: np.ndarray | None = None
) -> _ContactElements:
    """The contact elements of a model's shapes and particles and the models of their pairs, checked against
    :attr:`Model.shape_contact_pairs`.

    Shapes that Newton's rules cannot tell apart share an element: their signature is the collision group, the world,
    the two collide flags and the friction coefficient. A shape in a filter pair that would otherwise collide gets an
    element of its own, since the pair excludes two shapes and not two classes of them. The particles take three
    elements: those in no triangle and no tetrahedron, active (``P_free``) or not (``P_off``), and the vertices of cloth
    and tetrahedra (``P_surf``). With ``worlds`` (several worlds) the subscenes keep the worlds apart, so the world
    leaves the signature, and a shape in a filter pair shares its element with its copies in replicated worlds
    (``_filter_classes``). With ``aims`` (``kinematic_motion="aim"``) a shape's motion joins the signature: on a dynamic
    body, on a kinematic body (``_kinematic_bodies``), or static; the pairs of two shapes that are each kinematic or
    static are disabled, and ``Model.shape_contact_pairs`` less those pairs is the set compared. In a coupled solver's
    view with proxies (:ref:`uipc-coupling`) a shape's part joins the signature (``_proxy_roles``): the pairs of a shape
    on a proxy body with another such shape or with a static shape or one on a body of inverse mass 0 are disabled, and
    so are those of proxy particles, which take elements of their own (``Q_free``, ``Q_surf``), with those shapes and
    among themselves; the set compared leaves those shape pairs out too. The kinematic particles that move toward their
    aims (``aim_particles``, a mask, with ``aims``; ``_aiming_particles``) take an element of their own (``K_surf``),
    which meets what a vertex of cloth meets but static shapes, the shapes of kinematic bodies and itself: two parts that
    each move only as the caller prescribes, or not at all, do not collide. A particle attached to a body
    (:ref:`uipc-attachments`) does not collide with that body: the shapes of a body that particles are attached to take
    the body's key in their signature (``_attachment_keys``), and the attached particles take elements of their own, one
    for each element they would have and set of bodies they are attached to, which collide with what that element
    collides with but those bodies' shapes. libuipc lets a primitive collide only where every pair of its vertices'
    elements does, so neither do the edges and triangles that hold such a particle. The shape pairs that the elements
    enable on different bodies, less ``excluded``, are ``Model.shape_contact_pairs`` (less the pairs above), also where
    a pair array is assigned to the model: a listed pair of classes that Newton's rules keep apart is enabled, and the
    other pairs of those classes are excluded. Raises ``NotImplementedError`` for a listed pair of two shapes of one
    body, of a shape the solver does not lay out, or of two worlds that subscenes keep apart. Only the triangles and tetrahedra the solver simulates
    (``_own_elements``) make vertices of cloth and tetrahedra. The engine tests the elements' table and the subscenes'
    table apart, so their sizes are not multiplied; it refuses what it cannot hold itself, naming the sizes.
    """
    ns, n_particles = model.shape_count, model.particle_count
    shape_element = np.full(ns, -1, np.int64)
    classes = 0
    body_attached, body_key, attached_to = _attachment_keys(model, worlds is not None)
    proxy_particle = _proxy_particles(model)
    proxies = bool(proxy_particle.any() or _proxy_bodies(model).any())
    if ns:
        flags = model.shape_flags.numpy()
        group = model.shape_collision_group.numpy().astype(np.int64)
        world = model.shape_world.numpy().astype(np.int64)
        body = model.shape_body.numpy().astype(np.int64)
        shape_mu = model.shape_material_mu.numpy().astype(np.float32)
        shape_mu_static = shape_mu
        if model.shape_material_mu_static is not None:  # at least shape_material_mu (ModelBuilder.finalize)
            given = np.maximum(model.shape_material_mu_static.numpy().astype(np.float32), shape_mu)
            # a static coefficient over a kinetic one of 0 is not read (_unread_materials)
            shape_mu_static = np.where(shape_mu > 0.0, given, shape_mu)
        hits_shapes = (flags & int(ShapeFlags.COLLIDE_SHAPES)) != 0
        hits_particles = (flags & int(ShapeFlags.COLLIDE_PARTICLES)) != 0
        takes_part = hits_shapes & (group != 0)
        # the filter pairs that remove a pair Newton's other rules let collide (_ShapeContactPairs._active_filters)
        filters = np.asarray(model.shape_collision_filter_pairs_array(), np.int64).reshape(-1, 2)
        fa, fb = filters[:, 0], filters[:, 1]
        effective = (
            takes_part[fa]
            & takes_part[fb]
            & (body[fa] != body[fb])
            & _compatible_worlds(world[fa], world[fb])
            & _compatible_groups(group[fa], group[fb])
        )
        filters = filters[effective]
        colliding = np.flatnonzero(_colliding_shapes(model))
        # with subscenes the worlds are kept apart by them: the world does not split the classes
        class_world = world if worlds is None else np.zeros_like(world)
        columns = [
            group,
            class_world,
            hits_shapes,
            hits_particles,
            shape_mu.view(np.int32).astype(np.int64),
            shape_mu_static.view(np.int32).astype(np.int64),
        ]
        if aims:  # the shape's motion: 0 on a dynamic body, 1 on a kinematic one, 2 static
            motion = np.where(body < 0, 2, 0)
            motion[body >= 0] = _kinematic_bodies(model)[body[body >= 0]]
            columns.append(motion)
        if proxies:  # the shape's part in a coupled solver's proxy contact
            role = _proxy_roles(model, body)
            columns.append(role)
        if attached_to:  # whether particles are attached to the shape's body, and the body's key
            shape_attached = np.where(body >= 0, body_attached[np.maximum(body, 0)], False)
            shape_key = np.where(shape_attached, body_key[np.maximum(body, 0)], 0)
            columns += [shape_attached.astype(np.int64), shape_key]
        signature = np.stack(columns, axis=1)[colliding]
        _, first, inverse = np.unique(signature, axis=0, return_index=True, return_inverse=True)
        order = np.argsort(first)  # classes numbered in the order of their first shapes
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        shape_class = rank[inverse.reshape(-1)]
        shape_element[colliding] = 1 + shape_class
        classes = len(first)
        rep = colliding[first[order]]  # one shape of each class
    excluded = np.zeros((0, 2), np.int64)
    count = 1 + classes + (3 if n_particles else 0) + (2 if proxy_particle.any() else 0)
    aiming = bool(aims and n_particles and aim_particles is not None and np.any(aim_particles))
    if aiming:
        k_surf = count
        count += 1
    enabled = np.zeros((count, count), bool)
    mu = np.zeros((count, count))
    mu_s = np.zeros((count, count))
    shapes = slice(1, 1 + classes)
    if classes:
        g, w, m = group[rep], class_world[rep], shape_mu[rep].astype(np.float64)
        ms = shape_mu_static[rep].astype(np.float64)
        part = takes_part[rep]
        pairs = (
            part[:, None]
            & part[None, :]
            & _compatible_groups(g[:, None], g[None, :])
            & _compatible_worlds(w[:, None], w[None, :])
        )
        immovable = None
        if aims:  # two shapes that each move only as the caller prescribes, or not at all, do not collide
            moves = motion[rep] == 0
            pairs &= moves[:, None] | moves[None, :]
            immovable = motion != 0
        if proxies:  # a proxy meets neither another proxy nor what is static or of inverse mass 0
            proxy, still = role[rep] == 1, role[rep] == 2
            pairs &= ~(proxy[:, None] & (proxy | still)[None, :]) & ~(still[:, None] & proxy[None, :])
        excluded, pairs = _shape_exclusions(
            model,
            colliding,
            shape_class,
            body[colliding],
            pairs,
            filters,
            worlds is not None,
            immovable,
            role if proxies else None,
        )
        enabled[shapes, shapes] = pairs
        mu[shapes, shapes] = 0.5 * (m[:, None] + m[None, :])
        mu_s[shapes, shapes] = 0.5 * (ms[:, None] + ms[None, :])
    particle_element = np.zeros(n_particles, np.int64)
    on_mesh = np.zeros(n_particles, bool)
    if n_particles:
        p_free, p_surf, p_off = 1 + classes, 2 + classes, 3 + classes
        own_tris, own_tets, _ = _own_elements(model)
        for cells, own, k in ((model.tri_indices, own_tris, 3), (model.tet_indices, own_tets, 4)):
            if own.any():
                on_mesh[cells.numpy().reshape(-1, k)[own].reshape(-1)] = True
        active = (model.particle_flags.numpy() & int(ParticleFlags.ACTIVE)) != 0
        particle_element = np.where(on_mesh, p_surf, np.where(active, p_free, p_off))
        if proxy_particle.any():  # a coupled solver's proxy particles, by kind
            q_free, q_surf = 4 + classes, 5 + classes
            particle_element = np.where(
                proxy_particle & (particle_element == p_surf),
                q_surf,
                np.where(proxy_particle & (particle_element == p_free), q_free, particle_element),
            )
        # particles meet the shapes that collide with particles, of their own world or global (with subscenes, the
        # subscenes keep the worlds apart)
        for p in (p_free, p_surf):
            if classes:
                enabled[p, shapes] = enabled[shapes, p] = hits_particles[rep]
                mu[p, shapes] = mu[shapes, p] = 0.5 * (model.soft_contact_mu + m)
                mu_s[p, shapes] = mu_s[shapes, p] = 0.5 * (model.soft_contact_mu + ms)
        # particles are spheres to each other where Newton's particle solvers collide them, while the model has a
        # particle grid (finalize makes one for particles of positive radius; None switches particle contact off);
        # finite elements always collide with themselves and with each other. Two free particles take particle_mu, as
        # Newton's particle solvers do; a pair with a vertex of cloth or tetrahedra takes soft_contact_mu, the friction
        # of SolverVBD's and SolverStyle3D's self-contact of meshes
        spheres = n_particles > 1 and model.particle_grid is not None
        enabled[p_free, p_free] = enabled[p_free, p_surf] = enabled[p_surf, p_free] = spheres
        enabled[p_surf, p_surf] = True
        mu[p_free, p_free] = mu_s[p_free, p_free] = model.particle_mu
        mu[p_free, p_surf] = mu[p_surf, p_free] = mu[p_surf, p_surf] = model.soft_contact_mu
        mu_s[p_free, p_surf] = mu_s[p_surf, p_free] = mu_s[p_surf, p_surf] = model.soft_contact_mu
        if proxy_particle.any():
            # a proxy particle meets the shapes a particle of its kind meets but those a proxy does not, and the
            # entry's own particles as a particle of its kind does; no other proxy
            for q, p in ((q_free, p_free), (q_surf, p_surf)):
                if classes:
                    enabled[q, shapes] = enabled[shapes, q] = hits_particles[rep] & (role[rep] == 0)
                    mu[q, shapes] = mu[shapes, q] = 0.5 * (model.soft_contact_mu + m)
                    mu_s[q, shapes] = mu_s[shapes, q] = 0.5 * (model.soft_contact_mu + ms)
                for other in (p_free, p_surf):
                    enabled[q, other] = enabled[other, q] = enabled[p, other]
                    mu[q, other] = mu[other, q] = mu[p, other]
                    mu_s[q, other] = mu_s[other, q] = mu_s[p, other]
        if aiming:
            # the kinematic particles that move toward their aims: what a vertex of cloth meets, but what moves only as
            # the caller prescribes, or not at all
            particle_element = np.where(aim_particles, k_surf, particle_element)
            if classes:
                enabled[k_surf, shapes] = enabled[shapes, k_surf] = hits_particles[rep] & (motion[rep] == 0)
                mu[k_surf, shapes] = mu[shapes, k_surf] = 0.5 * (model.soft_contact_mu + m)
                mu_s[k_surf, shapes] = mu_s[shapes, k_surf] = 0.5 * (model.soft_contact_mu + ms)
            others = [p_free, p_surf] + ([q_free, q_surf] if proxy_particle.any() else [])
            for other in others:
                enabled[k_surf, other] = enabled[other, k_surf] = enabled[p_surf, other]
                mu[k_surf, other] = mu[other, k_surf] = model.soft_contact_mu
                mu_s[k_surf, other] = mu_s[other, k_surf] = model.soft_contact_mu
        if attached_to:
            # an attached particle: an element for each element it would have and set of bodies it is attached to,
            # which collides as that element does but with those bodies' shapes (a particle that collides with nothing
            # keeps its element)
            kinds: dict[tuple, int] = {}
            base_of = []
            for particle, keys in sorted(attached_to.items()):
                base = int(particle_element[particle])
                if not enabled[base].any():
                    continue
                if (base, keys) not in kinds:
                    kinds[(base, keys)] = count + len(base_of)
                    base_of.append(base)
                particle_element[particle] = kinds[(base, keys)]
            if base_of:
                of = np.concatenate([np.arange(count), base_of])
                enabled, mu, mu_s = enabled[np.ix_(of, of)], mu[np.ix_(of, of)], mu_s[np.ix_(of, of)]
                for (_, keys), element in kinds.items():
                    if classes:
                        held = 1 + np.flatnonzero(shape_attached[rep] & np.isin(shape_key[rep], keys))
                        enabled[element, held] = enabled[held, element] = False
    # a static coefficient where the kinetic one is above 0 (libuipc-warp offers no static friction over none)
    mu_static = np.where(mu > 0.0, np.maximum(mu_s, mu), mu)
    return _ContactElements(shape_element, particle_element, on_mesh, enabled, mu, mu_static, excluded)


def _proxy_roles(model: Model, body: np.ndarray) -> np.ndarray:
    """The part of every shape in a coupled solver's proxy contact (:ref:`uipc-coupling`), from its body ``body``: 1 on a
    proxy body, 2 static or on a body of inverse mass 0, 0 otherwise. A proxy meets none of the shapes of parts 1 and 2,
    as the default ``CouplingInterface.coupling_prepare_proxy_contacts`` drops Newton's contacts of a proxy with another
    proxy, a static shape or a body of inverse mass 0."""
    role = np.where(body < 0, 2, 0)
    on_body = body >= 0
    if on_body.any():
        b = body[on_body]
        inverse_mass = model.body_inv_mass.numpy()[b]
        role[on_body] = np.where(_proxy_bodies(model)[b], 1, np.where(inverse_mass <= 0.0, 2, 0))
    return role


def _enabled_pair_count(shape_class: np.ndarray, shape_body: np.ndarray, enabled: np.ndarray) -> int:
    """The pairs of shapes on different bodies (static shapes on body -1) whose classes ``enabled`` pairs, counted
    from the class sizes, less the pairs of shapes on one body."""
    sizes = np.bincount(shape_class, minlength=len(enabled)).astype(np.int64)
    upper = np.triu(enabled, 1)
    count = int((upper * np.outer(sizes, sizes)).sum() + (np.diag(enabled) * sizes * (sizes - 1) // 2).sum())
    entries, n = np.unique(np.stack([shape_body, shape_class], axis=1), axis=0, return_counts=True)
    count -= int((np.diag(enabled)[entries[:, 1]] * n * (n - 1) // 2).sum())
    starts = np.flatnonzero(np.r_[True, entries[1:, 0] != entries[:-1, 0]])
    for s, e in zip(starts, np.r_[starts[1:], len(entries)], strict=True):
        if e - s > 1:
            c, k = entries[s:e, 1], n[s:e]
            count -= int((upper[np.ix_(c, c)] * np.outer(k, k)).sum())
    return count


def _class_pairs(
    n: int,
    shapes: np.ndarray,
    shape_class: np.ndarray,
    shape_body: np.ndarray,
    enabled: np.ndarray,
    world: np.ndarray | None,
) -> np.ndarray:
    """The keys ``a * n + b`` (``a < b``, sorted; ``n`` the shape count) of the pairs of shapes ``shapes`` on different
    bodies (static shapes on body -1) whose classes ``shape_class`` the class table ``enabled`` pairs; with ``world``
    (per shape of ``shapes``), of one world or with a global shape. Every such pair is listed, so their number is that
    of the pairs: the general path of ``_shape_exclusions``."""
    members = [np.flatnonzero(shape_class == c) for c in range(len(enabled))]
    keys = [np.zeros(0, np.int64)]
    for ca in range(len(enabled)):
        for cb in range(ca, len(enabled)):
            if not enabled[ca, cb] or not len(members[ca]) or not len(members[cb]):
                continue
            if ca == cb:
                i, j = np.triu_indices(len(members[ca]), 1)
                p, q = members[ca][i], members[ca][j]
            else:
                p = np.repeat(members[ca], len(members[cb]))
                q = np.tile(members[cb], len(members[ca]))
            keep = shape_body[p] != shape_body[q]
            if world is not None:
                keep &= _compatible_worlds(world[p], world[q])
            a, b = shapes[p[keep]], shapes[q[keep]]
            keys.append(np.minimum(a, b) * n + np.maximum(a, b))
    return np.unique(np.concatenate(keys))


def _shape_exclusions(
    model: Model,
    shapes: np.ndarray,
    shape_class: np.ndarray,
    shape_body: np.ndarray,
    enabled: np.ndarray,
    filters: np.ndarray,
    by_world: bool = False,
    immovable: np.ndarray | None = None,
    proxy_role: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The pairs of shapes that do not collide, ``(k, 2)`` with the smaller first, and the class table, so that the
    classes' ``enabled`` pairs of shapes on different bodies (static shapes on body -1) less those pairs are exactly
    ``Model.shape_contact_pairs``. ``shapes`` are the shapes the solver lays out, ``shape_class`` and ``shape_body``
    theirs; ``filters`` Newton's filter pairs that its other rules would let collide. ``by_world``: the worlds are
    subscenes, and only shapes of one world or a global one pair; the count is taken per world, the global shapes
    among themselves and every world's shapes among themselves and with the global ones. ``immovable``: per shape,
    whether it is kinematic or static; the listed pairs of two such shapes are left out of the comparison.
    ``proxy_role``: per shape, its part in a coupled solver's proxy contact (``_proxy_roles``); the listed pairs of a
    proxy shape with another or with a shape of part 2 are left out too.

    Newton's set (its pair array, or one a coupled solver's view assigns from the same rules) is the classes' pairs
    less the filter pairs they enable: counted from the class sizes, without listing the pairs. Another array assigned
    to the model is compared pair by pair: the classes of a listed pair that the table keeps apart are paired, and
    every pair of the classes' that is not listed is excluded. ``NotImplementedError`` for a listed pair of two shapes
    of one body, of a shape that the solver does not lay out, or with ``by_world`` of two worlds."""
    ns = model.shape_count
    cls = np.full(ns, -1, np.int64)
    cls[shapes] = shape_class
    body = np.full(ns, -2, np.int64)
    body[shapes] = shape_body
    listed = model.shape_contact_pairs
    listed = np.zeros((0, 2), np.int64) if listed is None else listed.numpy().reshape(-1, 2).astype(np.int64)
    expected = model.shape_contact_pair_count
    dropped = np.zeros(len(listed), bool)
    if immovable is not None:
        dropped |= immovable[listed[:, 0]] & immovable[listed[:, 1]]
    if proxy_role is not None:
        r0, r1 = proxy_role[listed[:, 0]], proxy_role[listed[:, 1]]
        dropped |= ((r0 == 1) & (r1 > 0)) | ((r1 == 1) & (r0 > 0))
    if immovable is not None or proxy_role is not None:
        listed = listed[~dropped]
        expected = len(listed)
    all_worlds = model.shape_world.numpy().astype(np.int64)
    a, b = cls[listed[:, 0]], cls[listed[:, 1]]
    outside = (a < 0) | (b < 0)
    one_body = ~outside & (body[listed[:, 0]] == body[listed[:, 1]])
    apart = np.zeros(len(listed), bool)
    if by_world:
        apart = ~_compatible_worlds(all_worlds[listed[:, 0]], all_worlds[listed[:, 1]])
    for bad, why in (
        (outside, "a shape that SolverUIPC does not lay out"),
        (one_body, "two shapes of one body"),
        (apart, "two shapes of different worlds"),
    ):
        if bad.any():
            k = int(np.flatnonzero(bad)[0])
            raise NotImplementedError(
                f"Model.shape_contact_pairs lists shapes {int(listed[k, 0])} and {int(listed[k, 1])}, {why}: "
                "SolverUIPC collides the shapes it lays out as contact surfaces, never two shapes of one body, and "
                "with several worlds a shape of one world with its world's shapes and the global ones only"
            )
    # Newton's set: every listed pair enabled and no listed pair filtered, and as many pairs
    f = np.sort(filters.reshape(-1, 2), axis=1)
    fe = (cls[f[:, 0]] >= 0) & (cls[f[:, 1]] >= 0)
    f = f[fe]
    f = f[enabled[cls[f[:, 0]], cls[f[:, 1]]] & (body[f[:, 0]] != body[f[:, 1]])]
    if by_world:
        f = f[_compatible_worlds(all_worlds[f[:, 0]], all_worlds[f[:, 1]])]
    f = np.unique(f, axis=0)
    missing = ~enabled[a, b]
    lk = np.minimum(listed[:, 0], listed[:, 1]) * ns + np.maximum(listed[:, 0], listed[:, 1])
    fk = f[:, 0] * ns + f[:, 1]
    if not by_world:
        count = _enabled_pair_count(shape_class, shape_body, enabled)
    else:
        world = all_worlds[shapes]
        glob = world == -1
        count = global_count = _enabled_pair_count(shape_class[glob], shape_body[glob], enabled)
        for w in np.unique(world[~glob]):
            mine = glob | (world == w)
            count += _enabled_pair_count(shape_class[mine], shape_body[mine], enabled) - global_count
    if not missing.any() and not np.isin(lk, fk).any() and count - len(f) == expected:
        return f, enabled
    # another set: the classes of the listed pairs paired, and what they pair beyond the list excluded
    enabled = enabled.copy()
    enabled[a[missing], b[missing]] = True
    enabled[b[missing], a[missing]] = True
    every = _class_pairs(ns, shapes, shape_class, shape_body, enabled, all_worlds[shapes] if by_world else None)
    out = np.setdiff1d(every, np.unique(lk), assume_unique=True)
    return np.stack([out // ns, out % ns], axis=1), enabled


def _unread_materials(model: Model) -> list[str]:
    """The contact coefficients SolverUIPC does not read, where the model sets them to non-zero values other than
    Newton's defaults (``ModelBuilder.ShapeConfig``'s): a colliding shape's restitution, a static friction coefficient
    above a ``shape_material_mu`` of 0 (libuipc-warp's static friction needs a kinetic one), and torsional and rolling
    friction, and the particles' ``soft_contact_restitution``. Explicit zeros already match SolverUIPC's physics (no
    restitution, torsional, or rolling friction) and are not reported. Each is named with the first shape that sets
    it."""
    out = []
    if model.shape_count:
        colliding = np.flatnonzero(_colliding_shapes(model))
        default = ModelBuilder.ShapeConfig()
        mu = model.shape_material_mu.numpy()
        for name, default_value in (
            ("shape_material_restitution", default.restitution),
            ("shape_material_mu_static", None),  # read where shape_material_mu is above 0
            ("shape_material_mu_torsional", default.mu_torsional),
            ("shape_material_mu_rolling", default.mu_rolling),
        ):
            array = getattr(model, name)
            if array is None:
                continue
            values = array.numpy()
            expected = mu if default_value is None else np.full(len(values), default_value, np.float32)
            differs = values[colliding] != expected[colliding]
            if default_value is None:
                differs &= mu[colliding] == 0.0
            else:
                differs &= values[colliding] != 0.0
            other = colliding[differs]
            if len(other):
                s = int(other[0])
                out.append(f"{name} {float(values[s]):g} of shape {s}")
    if model.particle_count and model.soft_contact_restitution != 0.0:
        out.append(f"soft_contact_restitution {float(model.soft_contact_restitution):g}")
    return out


def _check_al_ipc(solver: SolverUIPC) -> None:
    """``NotImplementedError`` for a kinematic body that ``kinematic_motion="aim"`` moves toward its aims, which AL-IPC
    does not offer: its frame tests animated aims with a check of its own, libuipc's ``animation_reach_target``, which
    this path does not run. Contact with vertices without mass is taken: those of a static mesh shape, a cloth or
    tetrahedron particle of no mass and a body of no mass never move, and libuipc-warp's AL-IPC gives such a vertex no
    penalty of its own, so that a pair takes the penalty of its side that moves."""
    if len(solver._parts.aim_bodies):
        raise NotImplementedError(
            "SolverUIPC: kinematic_motion='aim' would move the kinematic body "
            f"{int(solver._parts.aim_bodies[0])} toward its aims; leave kinematic_motion at its default (None) or pass "
            "'jump', under which contact_constitution='al-ipc' sweeps the moves of kinematic bodies. AL-IPC tests "
            "animated aims with a check of its own, which SolverUIPC does not run."
        )


def _refuse_contact_rows(solver: SolverUIPC, method: str) -> None:
    """``ValueError`` for ``method``, a query of the rows ``CONTACT_F`` writes, under AL-IPC, which does not write
    them (``observables.supported``): its contact is an active set with multipliers, which libuipc-warp's contact
    records do not hold."""
    if solver._config.contact_constitution == "al-ipc":
        raise ValueError(
            f"SolverUIPC.{method}() gives the capacity of the CONTACT_F observable's contact rows, which "
            "contact_constitution='al-ipc' does not write: AL-IPC's contact is an active set with multipliers, not the "
            "barrier and friction terms the rows export. Use the default contact constitution for contact forces."
        )


def _make_contact_export(solver: SolverUIPC) -> None:
    """libuipc-warp's ``ContactForces`` of the engine, at the request and whenever the engine is built again, outside
    any capture: once a container requested ``CONTACT_F`` (:ref:`uipc-contact-output`), with what the contact rows read
    besides it, for a model whose contact holds a shape (one without has no rows); and for a coupled solver's proxies,
    whose feedback is the force of the contact terms on them (:ref:`uipc-coupling`). None otherwise."""
    solver._contact_export = None
    if solver._engine is None:
        return
    rows = solver._contact_output and len(solver._contact_shapes) > 0
    if not (rows or solver._proxies):
        return
    device = solver.model.device
    records = solver._uipc_warp.arrays.ContactForces(solver._engine)
    blocks = max(1, min(-(-records.capacity // _CONTACT_ROW_BLOCK), 4 * device.sm_count))
    export = _Export(
        records,
        records_of=wp.full(1, -1, dtype=wp.int64, device=device),
        records_stale=wp.zeros(1, dtype=wp.int32, device=device),
        threads=blocks * _CONTACT_ROW_BLOCK,
    )
    solver._contact_export = export
    # outside a graph capture the records are brought up to date by a graph of their own, which decides on the device
    gc_enabled = gc.isenabled()
    gc.disable()  # a collection inside the capture would record the release of other arrays
    try:
        with wp.ScopedCapture(device=device) as capture:
            _refresh_records(solver)
    finally:
        if gc_enabled:
            gc.enable()
    export.records_graph = capture.graph
    if not rows:
        return
    export.vertex_shape = wp.array(solver._vertex_shape, dtype=wp.int32, device=device)
    export.shape_core = wp.array(solver._parts.shape_core_radius, dtype=wp.float32, device=device)
    P, N, shapes = solver._planes
    if len(shapes):
        export.plane_shape = wp.array(np.asarray(shapes, np.int32), dtype=wp.int32, device=device)
        export.plane_P = wp.array(np.asarray(P, np.float64).reshape(-1, 3), dtype=wp.vec3d, device=device)
        export.plane_N = wp.array(np.asarray(N, np.float64).reshape(-1, 3), dtype=wp.vec3d, device=device)


def _write_contacts(solver: SolverUIPC, observables: SolverBase.Observables | None, state_out: State | None) -> None:
    """With ``CONTACT_F`` requested: the solver's contact terms of the step into the step's ``Contacts``, one row per
    term with a force, and their forces into ``contact_f`` (:ref:`uipc-contact-output`), on the device. The counts and
    the forces are zeroed first; a step that failed has no rows."""
    if observables is None or not observables.is_requested(SolverBase.ObservableKind.CONTACT_F):
        return
    contacts, contact_f = observables.contacts, observables.contact_f
    contacts.rigid_contact_count.zero_()
    contacts.soft_contact_count.zero_()
    contact_f.zero_()
    if solver._contact_export is None or state_out is None or len(solver._contact_shapes) == 0:
        return
    export, records = solver._contact_export, _contact_records(solver)
    model = solver.model
    # only the rows of a shape on a body read the bodies' poses and centres of mass
    body_q = state_out.body_q if model.body_count and state_out.body_q is not None else None
    body_com = model.body_com if model.body_count else None
    wp.launch(
        _contact_rows,
        export.threads,
        inputs=[
            records.vertices,
            records.forces,
            records.levers,
            records.counts,
            records.segment_offsets,
            export.threads,
            solver._engine.vm.x,
            model.particle_count,
            export.vertex_shape,
            export.plane_shape,
            export.plane_P,
            export.plane_N,
            model.shape_body,
            model.shape_margin,
            export.shape_core,
            body_q,
            body_com,
            contacts.rigid_contact_max,
            contacts.soft_contact_max,
        ],
        outputs=[
            contacts.rigid_contact_count,
            contacts.rigid_contact_shape0,
            contacts.rigid_contact_shape1,
            contacts.rigid_contact_point0,
            contacts.rigid_contact_point1,
            contacts.rigid_contact_normal,
            contacts.rigid_contact_margin0,
            contacts.rigid_contact_margin1,
            contacts.rigid_contact_offset0,
            contacts.rigid_contact_offset1,
            contacts.rigid_contact_surface_velocity,
            contacts.soft_contact_count,
            contacts.soft_contact_shape,
            contacts.soft_contact_indices,
            contacts.soft_contact_barycentric,
            contacts.soft_contact_particle,
            contacts.soft_contact_body_pos,
            contacts.soft_contact_body_vel,
            contacts.soft_contact_normal,
            contacts.soft_contact_rigid_indices,
            contact_f,
        ],
        block_dim=_CONTACT_ROW_BLOCK,
        device=model.device,
    )


def _refresh_records(solver: SolverUIPC) -> None:
    """Enqueue the update of the contact records where they are not those of the last step: the step count and the
    count when the records were written are compared on the device, and a conditional node runs ``update()``."""
    device, export = solver.model.device, solver._contact_export
    wp.launch(_records_due, 1, inputs=[solver._step_count, export.records_of], outputs=[export.records_stale],
              device=device)  # fmt: skip

    def update():
        export.records.update()
        wp.launch(_records_written, 1, inputs=[solver._step_count], outputs=[export.records_of], device=device)

    wp.capture_if(export.records_stale, on_true=update)


def _contact_records(solver: SolverUIPC):
    """libuipc-warp's ``ContactForces`` with the records of the last step, for the contact rows and the proxies' feedback
    alike: ``update()`` runs once per step, decided on the device (``_refresh_records``), so that records read outside
    a graph that holds the step are those of its last replay. Inside a capture the decision joins the caller's graph;
    outside, the records' own graph is launched (no synchronization)."""
    if solver.model.device.is_capturing:
        _refresh_records(solver)
    else:
        wp.capture_launch(solver._contact_export.records_graph)
    return solver._contact_export.records
