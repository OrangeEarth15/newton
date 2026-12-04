# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A Newton model laid out as libuipc-warp's ``ArrayScene``.

What the solver simulates (its particles, elements, kinematic bodies and a coupled solver's proxies) and the worlds
as libuipc subscenes; particles and tetrahedra, cloth with Newton's rest shapes, springs, and the stitches of
particle-body attachments and springs of rest length 0; spheres and capsules as their centre point or segment with
their radius as contact thickness, the other shapes triangulated into meshes, rigid bodies as affine bodies with their
dyadic masses and orthogonality stiffness, static infinite planes as half planes and finite ones as a quad of their
extent; and the default ``d_hat`` of every shape and particle.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import warp as wp

from newton import Axis, BodyFlags, GeoType, Mesh, Model, NewtonWarning, ParticleFlags, ShapeFlags, eval_fk

from ...geometry.rest_shape import _triangle_rest_geometry
from .kernels_forces import _distance_stiffness, _stitch_stiffness
from .rotations import _quat_rotate_np, _quat_to_matrix_np

if TYPE_CHECKING:
    from .contacts import _ContactElements
    from .solver_uipc import SolverUIPC


# libuipc's barrier activation distance (contact/d_hat) [m]. The default d_hat of a feature stays below the shares of
# its own size and of the size of every feature it can touch at which the barrier spans the feature (a colliding
# shape's half-size, a free particle's radius, the median edge of the cloth and tetrahedral meshes): a contact list
# overflows from about half the radius of a small triangulated sphere, a mesh stretches from one edge length, and a
# free particle or a shape, a sphere or capsule laid out as its centre among them, rests up to d_hat above what it
# rests on
_D_HAT = 0.01
_D_HAT_SHAPE_SHARE = 0.25
_D_HAT_MESH_SHARE = 0.5
# with contact_mesh_thickness="radius", cap each connected cloth or tetrahedral mesh's thickness at a quarter of its
# shortest rest edge so non-adjacent faces (separated by at least one edge on a grid) keep at least half an edge clear
_MESH_THICKNESS_EDGE_SHARE = 0.25
# the share of the gap at the start to which the default d_hat of two parts that start inside their barrier is lowered:
# the barrier then holds no energy at the start. Not much less: the barrier's force at a given share of d_hat scales
# with d_hat^3, so a box of 8 kg placed 0.5 mm above the ground with half its gap as d_hat rested 6 micrometres above
# it, about as close as its weight compresses it, and a state written back from its rigid pose crossed the ground
_D_HAT_GAP_SHARE = 0.9
# libuipc's orthogonality stiffness of an affine body (AffineBodyConstitution's kappa, 100 MPa) [Pa]
_BODY_KAPPA = 1.0e8
# Newton's builder raises every principal moment of an inertia that violates the triangle inequality by the deficit and
# this shift (ModelBuilder.inertia_correction's default) [kg m^2]
_INERTIA_CORRECTION = 1.0e-6
# under the default body_stiffness, the turn [rad] in one step that the first Newton iteration takes in full is
# _BODY_TURN_MARGIN times the body's expected turn in the step, at most _BODY_TURN: libuipc's stiffness is lowered where
# the orthogonality term of the step's incremental potential would exceed 1 / (4 turn^2) times the body's moment of
# inertia about the axis of the turn (docs/solvers/uipc.rst > "Rigid bodies")
_BODY_TURN = 0.1
_BODY_TURN_MARGIN = 4.0
# a segment of a rod is lowered no further than kappa >= _ROD_STIFFNESS_RATIO sum_j k_j l_j^2 / V, k_j the stretch and
# shear springs of its rod joints and l_j their anchors' distances from its centre of mass: a shear eps of the segment
# moves an anchor by eps l_j at the cost of 2 kappa V eps^2, so the segment is then 4 _ROD_STIFFNESS_RATIO times as
# stiff at its anchors as the springs (docs/solvers/uipc.rst > "Rods and cables")
_ROD_STIFFNESS_RATIO = 10.0


@dataclass
class _Shapes:
    """The host copies of a model's shape arrays that laying out a solve reads shape by shape, and the triangle meshes
    made so far (``_shape_mesh``), one per type, scale, segment count and source: the copies of a shape in replicated
    worlds share one. Made for every solve laid out (``SolverUIPC._lay_out``), so that nothing of an earlier model state
    is taken."""

    types: np.ndarray
    scales: np.ndarray
    worlds: np.ndarray
    body_worlds: np.ndarray
    meshes: dict

    @classmethod
    def of(cls, model: Model) -> _Shapes:
        def host(array, dtype):
            return np.zeros(0, dtype) if array is None or array.shape[0] == 0 else array.numpy()

        return cls(
            host(model.shape_type, np.int32),
            host(model.shape_scale, np.float32).reshape(-1, 3),
            host(model.shape_world, np.int32),
            host(model.body_world, np.int32),
            {},
        )


@dataclass
class _Parts:
    """What this module's functions lay out of a model and keep for the steps, the notifications and the other modules
    (``SolverUIPC._parts``): a new record for every solve that ``SolverUIPC._build_engine`` builds, every field set by the
    function named in its comment (None before)."""

    # (particle_count,): the particles forces do not move, of mass 0 or not ACTIVE (_add_particles_and_tets)
    fixed_particle: np.ndarray | None = None
    # (particle_count,): those of them that move toward their aims under kinematic_motion="aim" (_aiming_particles),
    # and the masses of their aims (_add_particles_and_tets)
    aim_particle: np.ndarray | None = None
    aim_particle_mass: np.ndarray | None = None
    # (body_count,): the bodies forces do not move (_body_mass_moments, also when a notification reads the masses)
    kinematic_body: np.ndarray | None = None
    # the kinematic bodies that move toward their aims under kinematic_motion="aim" (_add_shapes_and_bodies)
    aim_bodies: np.ndarray | None = None
    # the dyadic mass of every kinematic body's colliding shapes at 1 kg/m^3 (_shape_dyadics), which spreads the mass
    # of the aim of a body of mass 0 (_add_shapes_and_bodies)
    body_shape_dyadic: tuple | None = None
    # (body_count,): the bodies whose start the caller writes, which the start's measurement leaves to the first step
    # (_add_shapes_and_bodies)
    posed_body: np.ndarray | None = None
    # (body_count, 7): every body's start pose, before the moves that part the surfaces of the start
    # (_add_shapes_and_bodies)
    body_start_q: np.ndarray | None = None
    # (body_count,): every body's volume, that of its closed colliding shapes or of water of its mass
    # (_add_shapes_and_bodies)
    body_volume: np.ndarray | None = None
    # (body_count,): the bodies with colliding shapes (_add_shapes_and_bodies)
    body_meshed: np.ndarray | None = None
    # (body_count,): the subscene of every body's rows, that of its surface vertices (_add_shapes_and_bodies)
    body_row_subscene: np.ndarray | None = None
    # per body, the shape of every surface vertex, in the order of its parts: CONTACT_F's rows (_add_shapes_and_bodies)
    body_vertex_shape: list | None = None
    # (shape_count,): the radius of every sphere and capsule laid out as its centre point or segment, the thickness its
    # vertices carry besides the shape's margin; 0 for the other shapes (_add_shapes_and_bodies)
    shape_core_radius: np.ndarray | None = None
    # per body, its anchors: the attachments' (_plan_attachments), then the distance joints' (joints)
    body_anchors: dict | None = None
    # the shape of every obstacle, in the order they are added (_add_shapes_and_bodies)
    obstacle_shapes: list | None = None
    # the default d_hat of every shape and of every particle, None with a given d_hat (_set_d_hats)
    shape_d_hat: np.ndarray | None = None
    particle_d_hat: np.ndarray | None = None
    # the attachment of every stitch, or -1 less its spring (_add_stitches)
    stitch_source: np.ndarray | None = None
    # the springs of rest length 0, which are stitches (_add_springs)
    zero_springs: np.ndarray | None = None
    # per attachment, its anchor among its body's; and the attachments' bodies, particles and points the stitches were
    # laid out from (_plan_attachments)
    attachment_anchor: np.ndarray | None = None
    attachment_inputs: tuple | None = None
    # the first stitch row of the distance joints (_add_stitches)
    distance_first: int | None = None
    # the model rows of the elastic tetrahedra and cloth triangles in the engine's order (features.activations)
    elastic_tet_rows: np.ndarray | None = None
    cloth_tri_rows: np.ndarray | None = None
    # the shapes' host arrays and meshes (_Shapes), made when the solve is laid out
    shapes: _Shapes | None = None


def _colliding_shapes(model: Model) -> np.ndarray:
    """Which shapes the solver collides, and so lays out as contact surfaces: a shape that collides with shapes and is
    in a collision group (a shape of group 0 takes part in no shape pair, ``contacts._compatible_groups``, as MJCF's
    geoms of ``contype`` and ``conaffinity`` 0), and, in a model with particles, a shape that collides with particles.
    In a model without particles a shape that collides with particles only collides with nothing."""
    if not model.shape_count:
        return np.zeros(0, bool)
    flags = model.shape_flags.numpy()
    shapes = ((flags & int(ShapeFlags.COLLIDE_SHAPES)) != 0) & (model.shape_collision_group.numpy() != 0)
    particles = (flags & int(ShapeFlags.COLLIDE_PARTICLES)) != 0 if model.particle_count else False
    return shapes | particles


def _volume_shapes(model: Model) -> np.ndarray:
    """The shapes whose volume makes a body's volume, which the body stiffness scales with: every shape with a collide
    flag, also one that collides with nothing (``_colliding_shapes``), so that a body's stiffness does not follow
    whether its shapes find a partner."""
    if not model.shape_count:
        return np.zeros(0, bool)
    flags = model.shape_flags.numpy()
    return (flags & int(ShapeFlags.COLLIDE_SHAPES | ShapeFlags.COLLIDE_PARTICLES)) != 0


def _infinite_planes(model: Model) -> np.ndarray:
    """Which shapes are infinite planes, of width and length 0, which the solver adds as libuipc's half planes
    (``_collect_planes``); it triangulates a finite plane as a quad of its extent (``_shape_mesh``)."""
    if not model.shape_count:
        return np.zeros(0, bool)
    scale = model.shape_scale.numpy()
    return (model.shape_type.numpy() == int(GeoType.PLANE)) & (scale[:, 0] <= 0.0) & (scale[:, 1] <= 0.0)


def _shape_half_sizes(model: Model) -> np.ndarray:
    """The half-size [m] of every shape by which its default d_hat is lowered: a sphere's or capsule's radius, the
    smaller of a cylinder's or cone's radius and half height, a box's or ellipsoid's smallest half extent, half of a
    mesh's thinnest extent that is not zero, half of a finite plane's shorter side; ``inf`` for an infinite plane, a
    height field and a shape that does not collide."""
    half = np.full(model.shape_count, np.inf)
    if not model.shape_count:
        return half
    types, scale = model.shape_type.numpy(), model.shape_scale.numpy().astype(np.float64)
    for s in np.flatnonzero(_colliding_shapes(model)):
        t, sc = int(types[s]), scale[s]
        if t in (GeoType.BOX, GeoType.ELLIPSOID):
            h = sc.min()
        elif t in (GeoType.SPHERE, GeoType.CAPSULE):
            h = sc[0]
        elif t in (GeoType.CYLINDER, GeoType.CONE):
            h = min(sc[0], sc[1])
        elif t in (GeoType.MESH, GeoType.CONVEX_MESH) and model.shape_source[s] is not None:
            extent = np.ptp(np.asarray(model.shape_source[s].vertices, np.float64).reshape(-1, 3) * sc, axis=0)
            extent = extent[extent > 0.0]
            h = 0.5 * extent.min() if len(extent) else np.inf
        elif t == GeoType.PLANE and sc[0] > 0.0 and sc[1] > 0.0:
            h = 0.5 * min(sc[0], sc[1])
        else:
            continue
        if h > 0.0:
            half[s] = float(h)
    return half


def _median_edges(model: Model, own_tris: np.ndarray, own_tets: np.ndarray, subscene: np.ndarray, count: int):
    """The median rest length [m] of the edges of the cloth triangles and tetrahedra the solver simulates in each of
    ``count`` subscenes, an edge in the subscene of its lower particle (``subscene``: that of every particle); ``inf``
    where a subscene has none of positive length."""
    median = np.full(count, np.inf)
    edges = []
    if own_tris.any():
        t = model.tri_indices.numpy().reshape(-1, 3)[own_tris]
        edges.append(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]))
    if own_tets.any():
        t = model.tet_indices.numpy().reshape(-1, 4)[own_tets]
        edges.append(np.concatenate([t[:, [a, b]] for a in range(3) for b in range(a + 1, 4)]))
    if not edges:
        return median
    e = np.unique(np.sort(np.concatenate(edges), axis=1), axis=0)
    x = model.particle_q.numpy().astype(np.float64)
    length = np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1)
    where = subscene[e[:, 0]]
    where, length = where[length > 0.0], length[length > 0.0]
    order = np.argsort(where, kind="stable")
    keys, starts = np.unique(where[order], return_index=True)
    for k, part in zip(keys, np.split(length[order], starts[1:]), strict=True):
        median[k] = float(np.median(part))
    return median


def _mesh_components(n: int, cells: list[np.ndarray]) -> np.ndarray:
    """Connected component root of each of ``n`` particles across ``cells`` (arrays of rows of particle indices), by
    union-find hooking each larger root to the smaller one."""
    root = np.arange(n, dtype=np.int64)
    links = [np.stack([np.repeat(c[:, 0], c.shape[1] - 1), c[:, 1:].reshape(-1)]) for c in cells if len(c)]
    if not links:
        return root
    a, b = np.concatenate(links, axis=1)
    while not np.array_equal(root[a], root[b]):
        ra, rb = root[a], root[b]
        np.minimum.at(root, np.maximum(ra, rb), np.minimum(ra, rb))
        while not np.array_equal(root[root], root):
            root = root[root]
    return root


def _mesh_minimum(n: int, cells: list[np.ndarray], values: np.ndarray) -> np.ndarray:
    """``values``, one per particle, with every particle of a connected mesh of ``cells`` (arrays of rows of particle
    indices) at the smallest value of that mesh."""
    if not any(len(c) for c in cells):
        return values
    root = _mesh_components(n, cells)
    low = np.full(n, np.inf)
    np.minimum.at(low, root, values)
    return low[root]


def _mesh_thickness(
    solver: SolverUIPC,
    elements: _ContactElements,
    cells: list[np.ndarray],
    x: np.ndarray,
    radius: np.ndarray,
) -> np.ndarray:
    """Per-particle contact thickness [m]: free particles take ``particle_radius``; cloth and tetrahedral meshes take
    ``Config.contact_mesh_thickness`` (a number, or ``"radius"`` taking each connected mesh's minimum
    ``particle_radius`` capped at a quarter of its shortest rest edge), overridden per part by
    ``uipc:contact_mesh_thickness`` where authored (>= 0)."""
    model = solver.model
    n = len(radius)
    on_mesh = elements.on_mesh
    if not on_mesh.any():
        return radius
    root = _mesh_components(n, cells)
    if isinstance(solver._thickness, str):  # "radius"
        edges = []
        for c in cells:
            k = c.shape[1]
            edges.append(np.concatenate([c[:, [a, b]] for a in range(k - 1) for b in range(a + 1, k)]))
        min_edge = np.full(n, np.inf)
        if edges:
            e = np.concatenate(edges)
            length = np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1)
            np.minimum.at(min_edge, root[e[:, 0]], length)
        edge_cap = np.where(np.isfinite(min_edge), _MESH_THICKNESS_EDGE_SHARE * min_edge, 0.0)
        low_r = np.full(n, np.inf)
        np.minimum.at(low_r, root, np.maximum(radius, 0.0))
        base = np.minimum(low_r[root], edge_cap[root])
    else:
        base = np.full(n, float(solver._thickness))
    attr = getattr(getattr(model, "uipc", None), "contact_mesh_thickness", None)
    if attr is not None:
        custom = attr.numpy().astype(np.float64).reshape(-1)
        bad = np.flatnonzero(on_mesh & (~np.isfinite(custom) | ((custom < 0.0) & (custom != -1.0))))
        if len(bad):
            k = int(bad[0])
            raise ValueError(
                f"SolverUIPC: particle {k} has uipc:contact_mesh_thickness={custom[k]!r}; give a finite non-negative "
                "thickness, or -1 to inherit contact_mesh_thickness."
            )
        mesh_thick = np.where(custom >= 0.0, custom, base)
        lo = np.full(n, np.inf)
        hi = np.full(n, -np.inf)
        np.minimum.at(lo, root[on_mesh], mesh_thick[on_mesh])
        np.maximum.at(hi, root[on_mesh], mesh_thick[on_mesh])
        diff = np.flatnonzero(on_mesh & (lo[root] != hi[root]))
        if len(diff):
            k = int(diff[0])
            raise ValueError(
                f"SolverUIPC: uipc:contact_mesh_thickness differs across the connected mesh of particle {k} "
                f"({lo[root[k]]:g} vs {hi[root[k]]:g}): give one thickness per cloth or soft body."
            )
    else:
        mesh_thick = base
    return np.where(on_mesh, mesh_thick, radius)


def _mesh_self_collision(
    solver: SolverUIPC,
    elements: _ContactElements,
    cells: list[np.ndarray],
) -> np.ndarray:
    """Per-particle self-collision flag (0 or 1): inherits ``Config.contact_mesh_self_collision``, overridden per part
    by ``uipc:contact_mesh_self_collision`` (0 disables, 1 enables, -1 inherits)."""
    model = solver.model
    n = model.particle_count
    on_mesh = elements.on_mesh
    self_coll = np.full(n, int(solver._mesh_self_collision), np.int32)
    attr = getattr(getattr(model, "uipc", None), "contact_mesh_self_collision", None)
    if attr is None or not on_mesh.any():
        return self_coll
    custom = attr.numpy().astype(np.int64).reshape(-1)
    bad = np.flatnonzero(on_mesh & (custom != -1) & (custom != 0) & (custom != 1))
    if len(bad):
        k = int(bad[0])
        raise ValueError(
            f"SolverUIPC: particle {k} has uipc:contact_mesh_self_collision={int(custom[k])!r}; give 0, 1, or -1 to "
            "inherit contact_mesh_self_collision."
        )
    self_coll = np.where(custom >= 0, custom, self_coll).astype(np.int32)
    root = _mesh_components(n, cells)
    lo = np.full(n, 2, np.int32)
    hi = np.full(n, -1, np.int32)
    np.minimum.at(lo, root[on_mesh], self_coll[on_mesh])
    np.maximum.at(hi, root[on_mesh], self_coll[on_mesh])
    diff = np.flatnonzero(on_mesh & (lo[root] != hi[root]))
    if len(diff):
        k = int(diff[0])
        raise ValueError(
            f"SolverUIPC: uipc:contact_mesh_self_collision differs across the connected mesh of particle {k}: "
            "give one flag per cloth or soft body."
        )
    return self_coll


def _set_d_hats(solver: SolverUIPC, elements: _ContactElements) -> None:
    """The default ``d_hat`` of every shape and particle, and of the solve (:ref:`uipc-d-hat`), unless the solver was
    given one: ``_Parts.shape_d_hat`` (one per shape) and ``_Parts.particle_d_hat`` (one per particle), None with a
    given ``d_hat``, and ``_config.d_hat``, the smallest of them.

    A feature's cap is a quarter of the half-size of a colliding shape (``_shape_half_sizes``), a quarter of the radius
    of a free particle that collides (ACTIVE, on no cloth triangle or tetrahedron the solver simulates, its contact
    element colliding with something), and half the median rest edge of the cloth and tetrahedra of a world for their
    particles (``_median_edges``). A feature takes libuipc's 0.01 m, lowered to its own cap: a pair of features takes
    the smaller of their two values (libuipc-warp's rule for the scenes it builds from arrays), which then stays below
    the caps of both, so that a small feature leaves the value of what it can touch as it is. Then a feature takes the
    bound that the gaps of the start put on it (``solver._d_hat_caps``, from ``start_check._start_d_hat_caps``; None
    before the solve's start was measured). The particles of a connected cloth or soft body take the smallest value of
    its particles, since libuipc-warp needs one value on the particles of a contact triangle."""
    model = solver.model
    solver._parts.shape_d_hat = solver._parts.particle_d_hat = None
    if solver._d_hat_given:
        return
    worlds, n = solver._worlds, model.particle_count
    count = 1 if worlds is None else worlds.count
    shapes = np.flatnonzero(elements.shape >= 0)
    particle_sub = np.zeros(n, np.int64)
    if worlds is not None and n:
        particle_sub = worlds.subscene(model.particle_world.numpy())
    # the caps
    shape_cap = _D_HAT_SHAPE_SHARE * _shape_half_sizes(model)
    particle_cap = np.full(n, np.inf)
    own_tris, own_tets, _ = _own_elements(model)
    if n:
        active = (model.particle_flags.numpy() & int(ParticleFlags.ACTIVE)) != 0
        radius = model.particle_radius.numpy().astype(np.float64)
        collides = elements.enabled[elements.particle].any(axis=1)
        free = ~elements.on_mesh & active & collides & (radius > 0.0)
        particle_cap[free] = _D_HAT_SHAPE_SHARE * radius[free]
        mesh_cap = _D_HAT_MESH_SHARE * _median_edges(model, own_tris, own_tets, particle_sub, count)
        particle_cap[elements.on_mesh] = mesh_cap[particle_sub[elements.on_mesh]]
    shape_d_hat = np.full(model.shape_count, _D_HAT)
    shape_d_hat[shapes] = np.minimum(_D_HAT, shape_cap[shapes])
    particle_d_hat = np.minimum(_D_HAT, particle_cap)
    if solver._d_hat_caps is not None:  # the bounds of the gaps of the start
        shape_d_hat = np.minimum(shape_d_hat, solver._d_hat_caps[0])
        particle_d_hat = np.minimum(particle_d_hat, solver._d_hat_caps[1])
    cells = [
        indices.numpy().reshape(-1, k)[own]
        for indices, own, k in ((model.tri_indices, own_tris, 3), (model.tet_indices, own_tets, 4))
        if own.any()
    ]
    particle_d_hat = _mesh_minimum(n, cells, particle_d_hat)
    solver._parts.shape_d_hat, solver._parts.particle_d_hat = shape_d_hat, particle_d_hat
    # the solve's: the smallest of the shapes it lays out (all but infinite planes) and of the particles (libuipc's
    # contact/d_hat)
    meshed = shapes[~_infinite_planes(model)[shapes]] if len(shapes) else shapes
    solver._config.d_hat = float(np.concatenate([[_D_HAT], shape_d_hat[meshed], particle_d_hat]).min())


def _check_springs(model: Model) -> None:
    """Springs that libuipc represents: a rest length that is not negative (above 0 libuipc's Hookean spring, 0 its
    soft vertex stitch) and a stiffness that is not negative. The springs of a coupled solver's other entries are
    theirs (``_own_elements``). Their damping is the damping module's (``features.damping``), checked before."""
    if model.spring_count == 0:
        return
    own = _own_elements(model)[2]
    for name, array, bad, remedy in (
        ("spring_rest_length", model.spring_rest_length, lambda v: ~(v >= 0.0), "make it 0 or positive"),
        ("spring_stiffness", model.spring_stiffness, lambda v: ~(v >= 0.0), "make it 0 or positive"),
    ):
        values = array.numpy()
        found = np.flatnonzero(bad(values) & own)
        if len(found):
            k = int(found[0])
            raise NotImplementedError(f"SolverUIPC: spring {k} has {name} {float(values[k])!r}; {remedy}.")
    ends = model.spring_indices.numpy().reshape(-1, 2)
    same = np.flatnonzero((ends[:, 0] == ends[:, 1]) & own)
    if len(same):
        k = int(same[0])
        raise NotImplementedError(
            f"SolverUIPC: spring {k} joins particle {int(ends[k, 0])} to itself; remove it, or join two particles."
        )


def _check_attachments(model: Model) -> None:
    """Particle-body attachments that libuipc's soft vertex stitch represents: a stiffness that is not negative, finite
    or infinite (hard). Their damping is the damping module's (``features.damping``), checked before."""
    if model.attachment_particle_body_count == 0:
        return
    values = model.attachment_particle_body_stiffness.numpy()
    found = np.flatnonzero(~(values >= 0.0))
    if len(found):
        k = int(found[0])
        raise NotImplementedError(
            f"SolverUIPC: particle-body attachment {k} has stiffness {float(values[k])!r}; make it 0 or positive, or "
            "infinite for a hard attachment."
        )


def _kinematic_bodies(model: Model) -> np.ndarray:
    """The bodies the solver does not let forces move: :attr:`~newton.BodyFlags.KINEMATIC` ones, those of mass 0, and
    those of inverse mass 0. A body of positive mass has an inverse mass of 0 only in a coupled solver's view, which
    zeroes the inverse mass of the bodies another entry owns and keeps their mass (:ref:`uipc-coupling`)."""
    if model.body_count == 0:
        return np.zeros(0, bool)
    kinematic = ((model.body_flags.numpy() & int(BodyFlags.KINEMATIC)) != 0) | (model.body_mass.numpy() <= 0.0)
    return kinematic | (model.body_inv_mass.numpy() <= 0.0)


def _own_elements(model: Model) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Which triangles, tetrahedra and springs the solver simulates, as masks over ``tri_indices``, ``tet_indices`` and
    ``spring_indices``: every one but those whose particles are all disabled, of mass 0 and not
    :attr:`~newton.ParticleFlags.ACTIVE`. A coupled solver's view disables the particles another entry owns, which
    simulates their cloth, soft bodies and springs (:ref:`uipc-coupling`); in a model of one solver such a triangle or
    tetrahedron holds nothing that moves, and Newton's own contacts skip its faces."""
    own = tuple(np.ones(n, bool) for n in (model.tri_count, model.tet_count, model.spring_count))
    if model.particle_count == 0 or not (model.tri_count or model.tet_count or model.spring_count):
        return own
    flags = model.particle_flags.numpy()
    disabled = (model.particle_mass.numpy() <= 0.0) & ((flags & int(ParticleFlags.ACTIVE)) == 0)
    if not disabled.any():
        return own
    indices = ((model.tri_indices, 3), (model.tet_indices, 4), (model.spring_indices, 2))
    return tuple(
        ~disabled[rows.numpy().reshape(-1, k)].all(axis=1) if len(mask) else mask
        for mask, (rows, k) in zip(own, indices, strict=True)
    )


def _proxy_bodies(model: Model) -> np.ndarray:
    """The bodies a coupled solver's view marks as proxies (:attr:`~newton.BodyFlags.PROXY`): another entry's bodies
    that this entry moves as its own, with the view's masses (:ref:`uipc-coupling`)."""
    if model.body_count == 0:
        return np.zeros(0, bool)
    return (model.body_flags.numpy() & int(BodyFlags.PROXY)) != 0


def _proxy_particles(model: Model) -> np.ndarray:
    """The particles a coupled solver's view marks as proxies (:attr:`~newton.ParticleFlags.PROXY`)."""
    if model.particle_count == 0:
        return np.zeros(0, bool)
    return (model.particle_flags.numpy() & int(ParticleFlags.PROXY)) != 0


def _local_worlds(model: Model) -> np.ndarray:
    """The local worlds (index >= 0) that hold particles, bodies or colliding shapes, in increasing order."""
    worlds = []
    if model.particle_count:
        worlds.append(model.particle_world.numpy())
    if model.body_count:
        worlds.append(model.body_world.numpy())
    if model.shape_count:
        worlds.append(model.shape_world.numpy()[_colliding_shapes(model)])
    local = np.unique(np.concatenate(worlds)) if worlds else np.zeros(0, np.int32)
    return local[local >= 0].astype(np.int64)


def _element_across_worlds(model: Model, free: np.ndarray) -> str | None:
    """The first triangle, tetrahedron or spring the solver simulates whose free particles (``free``) lie in two local
    worlds, named with the two worlds, or None. With independent worlds no element joins two worlds, which
    libuipc-warp refuses in its own terms; Newton's builder lets a spring, a triangle or a tetrahedron join any
    particles. A bending edge joins two worlds only where one of its triangles does. A global particle is in no world
    (a free global particle is refused before)."""
    if model.particle_count == 0:
        return None
    world = model.particle_world.numpy().astype(np.int64)
    own_tris, own_tets, own_springs = _own_elements(model)
    for name, indices, k, own in (
        ("triangle", model.tri_indices, 3, own_tris),
        ("tetrahedron", model.tet_indices, 4, own_tets),
        ("spring", model.spring_indices, 2, own_springs),
    ):
        if indices is None or len(indices) == 0:
            continue
        ids = np.flatnonzero(own)
        rows = indices.numpy().reshape(-1, k).astype(np.int64)[ids]
        index = np.maximum(rows, 0)
        mine = (rows >= 0) & free[index] & (world[index] >= 0)
        lo = np.where(mine, world[index], np.iinfo(np.int64).max).min(axis=1)
        hi = np.where(mine, world[index], -1).max(axis=1)
        joined = np.flatnonzero(mine.any(axis=1) & (lo != hi))
        if len(joined):
            i = int(joined[0])
            more = f" ({len(joined) - 1} more {name}s do too)" if len(joined) > 1 else ""
            return f"{name} {int(ids[i])} joins free particles of the worlds {int(lo[i])} and {int(hi[i])}{more}"
    return None


@dataclass
class _Worlds:
    """The subscenes of a model with content in more than one local world (several worlds): subscene 0 holds the
    global entities (world -1), subscene k + 1 the k-th local world that holds content."""

    worlds: np.ndarray  # (L,): the world of subscene k + 1
    lookup: np.ndarray  # (world_count + 1,): the subscene of world w at index w, of the global world -1 at the last

    @classmethod
    def of(cls, model: Model) -> _Worlds | None:
        """The subscenes of ``model``, or None when it has content in at most one local world."""
        local = _local_worlds(model)
        if len(local) < 2:
            return None
        lookup = np.zeros(model.world_count + 1, np.int64)
        lookup[local] = 1 + np.arange(len(local))
        return cls(local, lookup)

    @property
    def count(self) -> int:
        """The subscenes, the global one included."""
        return len(self.worlds) + 1

    def subscene(self, world: np.ndarray) -> np.ndarray:
        """The subscene of every entity of ``world`` (-1 for a global one)."""
        return self.lookup[np.asarray(world, np.int64)]


def _weld(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge coincident vertices (the seams and poles of generated meshes) and drop degenerate triangles, via
    ``uipc_warp.geometry.tet_mesh.weld`` (27-neighbour transitive welding across grid cells)."""
    from uipc_warp.geometry.tet_mesh import weld  # noqa: PLC0415 (libuipc-warp is imported lazily)

    vertices, triangles, _ = weld(v, f)
    return vertices, triangles.astype(np.int64)


def _shape_mesh(model: Model, s: int, segments: int, shapes: _Shapes | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Triangle mesh of shape ``s`` in its local frame, scaled: closed, but for the open surfaces of a height field and
    of a finite plane, a quad of its width and length on its local z = 0, as ImplicitMPM meshes it. With ``shapes``
    (``_Shapes``) the shape's arrays are read from it, and a mesh of the same type, scale, segments and source made
    before is taken again; the arrays returned are then shared, and not to be written."""
    types, scales = (model.shape_type.numpy(), model.shape_scale.numpy()) if shapes is None else (shapes.types,
                                                                                                    shapes.scales)  # fmt: skip
    t = int(types[s])
    sc = scales[s].astype(np.float64)
    key = None
    if shapes is not None:
        source = model.shape_source[s] if t in (GeoType.MESH, GeoType.CONVEX_MESH, GeoType.HFIELD) else None
        key = (t, sc.tobytes(), segments, None if source is None else id(source))
        if key in shapes.meshes:
            return shapes.meshes[key]
    out = _new_shape_mesh(model, s, t, sc, segments)
    if key is not None:
        shapes.meshes[key] = out
    return out


def _new_shape_mesh(model: Model, s: int, t: int, sc: np.ndarray, segments: int) -> tuple[np.ndarray, np.ndarray]:
    """``_shape_mesh`` of shape ``s`` of type ``t`` and scale ``sc``, made anew."""
    opts = {"compute_normals": False, "compute_uvs": False, "compute_inertia": False}
    if t == GeoType.BOX:
        mesh = Mesh.create_box(sc[0], sc[1], sc[2], duplicate_vertices=False, **opts)
    elif t == GeoType.SPHERE:
        mesh = Mesh.create_sphere(sc[0], num_latitudes=max(segments // 2, 2), num_longitudes=segments, **opts)
    elif t == GeoType.ELLIPSOID:
        mesh = Mesh.create_ellipsoid(
            sc[0], sc[1], sc[2], num_latitudes=max(segments // 2, 2), num_longitudes=segments, **opts
        )
    elif t == GeoType.CAPSULE:
        mesh = Mesh.create_capsule(sc[0], sc[1], up_axis=Axis.Z, segments=segments, **opts)
    elif t == GeoType.CYLINDER:
        mesh = Mesh.create_cylinder(sc[0], sc[1], up_axis=Axis.Z, segments=segments, **opts)
    elif t == GeoType.CONE:
        mesh = Mesh.create_cone(sc[0], sc[1], up_axis=Axis.Z, segments=segments, **opts)
    elif t in (GeoType.MESH, GeoType.CONVEX_MESH):
        src = model.shape_source[s]
        vertices = np.asarray(src.vertices, np.float64) * sc
        if t == GeoType.CONVEX_MESH:
            # Newton's collision takes a convex mesh as the convex hull of its vertices (its support function), whatever
            # triangles the source holds: so does the solver (scaling keeps the hull a hull)
            hull = Mesh(vertices, np.asarray(src.indices), compute_inertia=False, maxhullvert=0).compute_convex_hull()
            return _weld(hull.vertices, hull.indices)
        return _weld(vertices, np.asarray(src.indices))
    elif t == GeoType.HFIELD:
        return _heightfield_mesh(model, s)
    elif t == GeoType.PLANE:
        mesh = Mesh.create_plane(sc[0], sc[1], **opts)
    else:
        raise NotImplementedError(
            f"SolverUIPC: shape {s} is a {GeoType(t).name} shape; give it another type, or clear its collide flags. "
            "SolverUIPC lays out every colliding shape as a contact surface of its own and has none of this type."
        )
    return _weld(mesh.vertices, mesh.indices)


def _shape_surface(model: Model, s: int, segments: int, rounded: str, shapes: _Shapes | None = None) -> tuple:
    """The contact surface of shape ``s`` in its local frame, scaled: ``(vertices, triangles, edges, radius)``. With
    ``rounded="exact"`` a sphere is its centre point and a capsule its centre segment, from ``(0, 0, -half_height)``
    to ``(0, 0, half_height)`` along its local z (a point where the half height is 0), each with its ``radius``,
    which its vertices carry as contact thickness: a capsule is the set of points within its radius of its segment,
    so the barrier of a thick point or edge acts at the shape's exact surface. Every other shape, and every shape with
    ``rounded="mesh"``, is its triangle mesh (``_shape_mesh``), without edges besides those of its triangles and
    with radius 0. ``shapes``: as for ``_shape_mesh``."""
    types, scales = (model.shape_type.numpy(), model.shape_scale.numpy()) if shapes is None else (shapes.types,
                                                                                                    shapes.scales)  # fmt: skip
    t = int(types[s])
    no_triangles = np.zeros((0, 3), np.int64)
    if rounded == "exact" and t in (GeoType.SPHERE, GeoType.CAPSULE):
        radius, half = (float(k) for k in scales[s][:2].astype(np.float64))
        if t == GeoType.CAPSULE and half > 0.0:
            return np.array([[0.0, 0.0, -half], [0.0, 0.0, half]]), no_triangles, np.array([[0, 1]], np.int64), radius
        return np.zeros((1, 3)), no_triangles, np.zeros((0, 2), np.int64), radius
    v, f = _shape_mesh(model, s, segments, shapes)
    return v, f, np.zeros((0, 2), np.int64), 0.0


def _core_extent(model: Model, s: int, shapes: _Shapes | None = None) -> np.ndarray:
    """The points of sphere or capsule shape ``s``'s surface at the ends of its axes, in its local frame: a sphere's six,
    a radius from its centre along its local axes; a capsule's two tips on its axis, and the four points a radius out
    along local x and y from each end of its segment. They span the shape as the vertices of its triangulation do."""
    types, scales = (model.shape_type.numpy(), model.shape_scale.numpy()) if shapes is None else (shapes.types,
                                                                                                    shapes.scales)  # fmt: skip
    radius, half = (float(k) for k in scales[s][:2].astype(np.float64))
    if int(types[s]) != GeoType.CAPSULE:
        half = 0.0
    out = [(0.0, 0.0, -half - radius), (0.0, 0.0, half + radius)]
    for z in (-half, half) if half > 0.0 else (0.0,):
        out += [(radius, 0.0, z), (-radius, 0.0, z), (0.0, radius, z), (0.0, -radius, z)]
    return np.array(out, np.float64)


def _core_volume(model: Model, s: int, shapes: _Shapes | None = None) -> float:
    """The volume [m^3] of sphere or capsule shape ``s``: a ball of its radius, and a cylinder of its radius and
    length twice its half height."""
    types, scales = (model.shape_type.numpy(), model.shape_scale.numpy()) if shapes is None else (shapes.types,
                                                                                                    shapes.scales)  # fmt: skip
    radius, half = (float(k) for k in scales[s][:2].astype(np.float64))
    cylinder = 2.0 * half * np.pi * radius**2 if int(types[s]) == GeoType.CAPSULE else 0.0
    return 4.0 / 3.0 * np.pi * radius**3 + cylinder


def _heightfield_mesh(model: Model, s: int) -> tuple[np.ndarray, np.ndarray]:
    """The collision triangles of height field shape ``s`` in its frame, as Newton's narrow phase makes them
    (``get_triangle_shape_from_heightfield``): sample ``(r, c)`` at ``x = -hx + c dx``, ``y = -hy + r dy``,
    ``z = min_z + h (max_z - min_z)``, every cell ``(r, c)`` split into ``(p00, p10, p11)`` and ``(p00, p11, p01)``.
    The field is the shape's :class:`~newton.Heightfield` (:attr:`~newton.Model.shape_source`), its extents scaled by
    :attr:`~newton.Model.shape_scale` and rounded to float32 with its heights, as ``ModelBuilder.finalize`` stores them
    for Newton's collision. An open surface; none for a field of fewer than two rows or columns or without a source,
    which Newton's collision ignores too."""
    field = model.shape_source[s]
    if field is None or field.nrow < 2 or field.ncol < 2:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    nrow, ncol = int(field.nrow), int(field.ncol)
    sx, sy, sz = (float(k) for k in model.shape_scale.numpy()[s])
    hx, hy, min_z, max_z = (
        float(np.float32(k)) for k in (abs(field.hx * sx), abs(field.hy * sy), field.min_z * sz, field.max_z * sz)
    )
    h = np.asarray(field.data, np.float32).astype(np.float64).reshape(nrow, ncol)
    y, x = np.meshgrid(np.linspace(-hy, hy, nrow), np.linspace(-hx, hx, ncol), indexing="ij")
    v = np.stack([x, y, min_z + h * (max_z - min_z)], axis=-1).reshape(-1, 3)
    r, c = np.meshgrid(np.arange(nrow - 1), np.arange(ncol - 1), indexing="ij")
    p00, p10 = r * ncol + c, r * ncol + c + 1
    p01, p11 = p00 + ncol, p10 + ncol
    f = np.stack([np.stack([p00, p10, p11], -1), np.stack([p00, p11, p01], -1)], axis=2).reshape(-1, 3)
    return v, f.astype(np.int64)


def _rest_edges(x: np.ndarray, tris: np.ndarray, poses: np.ndarray) -> np.ndarray | None:
    """``ArrayScene.add_shell``'s ``rest_edges`` of the cloth triangles ``tris`` from Newton's ``tri_poses`` ``poses``.

    Newton's builders compute a triangle's rest edges in float64 from ``particle_q`` (``_triangle_rest_geometry``, in
    the edge frame ``add_shell`` takes) and store their inverse in float32. A triangle whose ``poses`` are the float32
    rounding of the inverse of its rest edges at ``x`` (``particle_q`` in float64) takes those rest edges, any other
    the inverse of its ``poses``. None when every triangle has the rest shape of ``x``: the engine then takes the rest
    shapes from the rest positions, as libuipc takes them from its rest geometry.
    """
    p = x[tris[:, 0]]
    edges, area = _triangle_rest_geometry(x[tris[:, 1]] - p, x[tris[:, 2]] - p)
    start = area > 0.0
    inverse = np.zeros_like(edges)
    inverse[start] = np.linalg.inv(edges[start])
    start &= np.all(inverse.astype(np.float32) == poses, axis=(1, 2))
    if start.all():
        return None
    rest = np.linalg.inv(poses.astype(np.float64))
    rest[start] = edges[start]
    return rest


def _closed_volume(v: np.ndarray, f: np.ndarray) -> float:
    """Enclosed volume of a closed triangle mesh (divergence theorem), either orientation."""
    if len(f) == 0:
        return 0.0
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0)


def _check_independent_content(solver: SolverUIPC) -> None:
    """With independent worlds: ``NotImplementedError`` for an unknown of the global world -1, which every world
    would push and so join (a particle with mass that is ACTIVE, a dynamic body, a coupled solver's proxy, or with
    ``kinematic_motion="aim"`` given, a kinematic body with mass and colliding shapes), as Newton's implicit MPM
    refuses global colliders backed by dynamic bodies with ``separate_worlds``, and for a triangle, tetrahedron or
    spring that joins two worlds. Then ``_status_entries``: the worlds that hold unknowns, in increasing order,
    which are libuipc-warp's independent worlds in their order (its worlds are the subscenes from 1 on that hold
    unknowns, in subscene order, and subscene k + 1 is the k-th local world with content, ``_Worlds``)."""
    model = solver.model
    world = model.particle_world.numpy() if model.particle_count else np.zeros(0, np.int64)
    free = ~solver._parts.fixed_particle
    particle_sub = solver._worlds.subscene(world)
    moving = ~solver._parts.kinematic_body
    moving[solver._parts.aim_bodies] = True
    body_sub = solver._parts.body_row_subscene
    instead = "or pass separate_worlds=False to solve the worlds as one, in which global entities may move"
    lost = np.flatnonzero(free & (particle_sub == 0))
    if len(lost):
        more = f" ({len(lost) - 1} more global particles are too)" if len(lost) > 1 else ""
        raise NotImplementedError(
            f"SolverUIPC: particle {int(lost[0])} of the global world -1 is free (it has mass and is ACTIVE){more}: "
            "with independent worlds it would be an unknown that every world pushes, which would join the worlds. "
            f"Give it a world or make it kinematic (mass 0), {instead}."
        )
    lost = np.flatnonzero(moving & (body_sub == 0))
    if len(lost):
        b = int(lost[0])
        label = model.body_label[b] if b < len(model.body_label) else ""
        name = f"body {b}" + (f" ({label!r})" if label and label != f"body_{b}" else "")
        more = f" ({len(lost) - 1} more global bodies are too)" if len(lost) > 1 else ""
        if solver._parts.kinematic_body[b]:
            what, fix = (
                "a kinematic body with colliding shapes, which kinematic_motion='aim' moves toward its aim as an "
                "unknown of the step",
                "Leave kinematic_motion at its default (None) or pass 'jump', under which it is a fixed body that acts "
                "in every world, give it a world",
            )
        else:
            what, fix = "a dynamic body", "Give it a world or make it kinematic"
        raise NotImplementedError(
            f"SolverUIPC: {name} of the global world -1 is {what}{more}: with independent worlds it would be an "
            f"unknown that every world pushes, which would join the worlds. {fix}, {instead}."
        )
    across = _element_across_worlds(model, free)
    if across is not None:
        raise NotImplementedError(
            f"SolverUIPC: {across}: with independent worlds no element joins two worlds. Keep it inside one world, "
            f"{instead}."
        )
    subscenes = np.unique(np.concatenate([particle_sub[free], body_sub[moving]]).astype(np.int64))
    solver._status_entries = solver._worlds.worlds[subscenes - 1].astype(np.int32)


def _subscene_of_shape(solver: SolverUIPC, s: int) -> int:
    """The subscene of shape ``s``'s vertices: its world's (several worlds), else the one subscene, 0."""
    if solver._worlds is None:
        return 0
    shapes = solver._parts.shapes
    world = shapes.worlds if shapes is not None else solver.model.shape_world.numpy()
    return int(solver._worlds.subscene(world[s]))


def _subscene_of_body(solver: SolverUIPC, b: int) -> int:
    """The subscene of body ``b``, for the anchors of a body without shapes: its world's (several worlds),
    else the one subscene, 0."""
    if solver._worlds is None:
        return 0
    shapes = solver._parts.shapes
    world = shapes.body_worlds if shapes is not None else solver.model.body_world.numpy()
    return int(solver._worlds.subscene(world[b]))


def _world_gravity(solver: SolverUIPC) -> np.ndarray:
    """``Model.gravity`` in float64: one row per world, the global world's last, so that the world of an entity
    (-1 for a global one) indexes its row."""
    return solver.model.gravity.numpy().reshape(-1, 3).astype(np.float64)


def _vertex_gravity(solver: SolverUIPC) -> np.ndarray:
    """The gravity of every engine vertex, as the scene lays it out, from the gravity the solver took last
    (``_gravity``): a particle's world's on the particle, a body's world's on its translation, none elsewhere
    (``SimEngine.set_gravity``)."""
    layout = solver._scene.layout()
    g = solver._gravity
    out = np.zeros((layout.n, 3))
    if solver.model.particle_count:
        out[: layout.n_fem] = g[solver.model.particle_world.numpy()]
    if solver.model.body_count:
        out[layout.body_base[: solver.model.body_count]] = g[solver.model.body_world.numpy()]
        out[layout.body_base[solver._parts.aim_bodies]] = 0.0  # gravity does not move a kinematic body toward its aim
    return out


def _add_particles_and_tets(solver: SolverUIPC, scene, elements: _ContactElements) -> np.ndarray:
    """Every particle as a finite-element vertex (engine index = particle index), and the tetrahedra.

    Tetrahedra with ``k_mu = k_lambda = 0`` are kept as geometry only (matching SolverVBD); other invalid material
    values raise ``ValueError`` naming Newton's ``tet_materials`` parameters.
    """
    model = solver.model
    n = model.particle_count
    solver._parts.fixed_particle = np.zeros(n, bool)
    solver._parts.elastic_tet_rows = np.zeros(0, np.int64)
    if n == 0:
        return np.zeros((0, 4), np.int64)
    mass = model.particle_mass.numpy().astype(np.float64)
    flags = model.particle_flags.numpy()
    solver._parts.fixed_particle = (mass <= 0.0) | ((flags & int(ParticleFlags.ACTIVE)) == 0)
    # the kinematic particles that move toward their aims are unknowns of the step, of their aims' mass, which gravity
    # does not move (_aiming_particles)
    aim = solver._parts.aim_particle
    gravity = solver._gravity[model.particle_world.numpy()].copy()
    if aim is not None and aim.any():
        mass = mass.copy()
        mass[aim] = _aim_reference_masses(solver)[1][aim]
        gravity[aim] = 0.0
    solver._parts.aim_particle_mass = mass[aim] if aim is not None else np.zeros(0)
    own_tris, own_tets, _ = _own_elements(model)
    cells = [
        indices.numpy().reshape(-1, k).astype(np.int64)[own]
        for indices, own, k in ((model.tri_indices, own_tris, 3), (model.tet_indices, own_tets, 4))
        if own.any()
    ]
    # a free particle is a sphere of its radius; the vertices of cloth and tetrahedra take the mesh thickness
    radius = model.particle_radius.numpy().astype(np.float64)
    x_rest = model.particle_q.numpy().astype(np.float64)
    thickness = _mesh_thickness(solver, elements, cells, x_rest, radius)
    self_collision = _mesh_self_collision(solver, elements, cells)
    # the solve is laid out at the start moved apart where its surfaces were in contact (start_check._separate_start)
    x = x_rest if solver._start_shift is None else x_rest + solver._start_shift[1]
    scene.add_vertices(
        x,
        model.particle_qd.numpy().astype(np.float64),
        mass=mass,
        fixed=solver._parts.fixed_particle if aim is None else solver._parts.fixed_particle & ~aim,
        thickness=thickness,
        d_hat=solver._parts.particle_d_hat,
        self_collision=self_collision,
        contact_element=elements.particle,
        subscene_element=0 if solver._worlds is None else solver._worlds.subscene(model.particle_world.numpy()),
        gravity=gravity,
    )
    if not own_tets.any():
        return np.zeros((0, 4), np.int64)
    tet_rows = np.flatnonzero(own_tets)
    tets = model.tet_indices.numpy().reshape(-1, 4).astype(np.int64)[own_tets]
    materials = model.tet_materials.numpy().astype(np.float64).reshape(-1, 3)[own_tets]
    k_mu, k_lambda = materials[:, 0], materials[:, 1]
    bad = np.flatnonzero(~(np.isfinite(k_mu) & (k_mu >= 0.0)))
    if len(bad):
        k = int(bad[0])
        raise ValueError(
            f"SolverUIPC: tetrahedron {int(tet_rows[k])} has tet_materials k_mu={k_mu[k]!r}; "
            "k_mu must be finite and not negative."
        )
    bad = np.flatnonzero(~np.isfinite(k_lambda))
    if len(bad):
        k = int(bad[0])
        raise ValueError(
            f"SolverUIPC: tetrahedron {int(tet_rows[k])} has tet_materials k_lambda={k_lambda[k]!r}; "
            "k_lambda must be finite."
        )
    zero = (k_mu == 0.0) & (k_lambda == 0.0)
    elastic = ~zero
    bad = np.flatnonzero(elastic & ~(k_lambda + k_mu > 0.0))
    if len(bad):
        k = int(bad[0])
        raise ValueError(
            f"SolverUIPC: tetrahedron {int(tet_rows[k])} has tet_materials k_mu={k_mu[k]!r}, "
            f"k_lambda={k_lambda[k]!r}; k_lambda + k_mu must be positive (or both 0 for geometry only)."
        )
    solver._parts.elastic_tet_rows = tet_rows[elastic]
    if elastic.any():
        Dm_inv = model.tet_poses.numpy().astype(np.float64).reshape(-1, 3, 3)[tet_rows[elastic]]
        det = np.linalg.det(Dm_inv)
        bad_pose = np.flatnonzero(~(np.isfinite(det) & (det > 0.0)))
        if len(bad_pose):
            k = int(bad_pose[0])
            raise ValueError(
                f"SolverUIPC: tetrahedron {int(tet_rows[elastic][k])} has tet_poses determinant {det[k]!r}; "
                "tet_poses must be finite with positive determinant."
            )
        volume = 1.0 / (6.0 * det)
        # k_mu and k_lambda are Lame parameters, which add_tetrahedra takes (it hands libuipc's stable Neo-Hookean
        # element mu and lambda + mu, whose linearization is Hooke's law with them)
        scene.add_tetrahedra(tets[elastic], Dm_inv, volume, k_mu[elastic], k_lambda[elastic], rest_scale=1.0)
    if zero.any():
        # geometry-only tetrahedra: keep their contact boundary and body connectivity without elasticity (matching VBD)
        scene.add_tetrahedra(tets[zero])
    return tets


def _add_cloth(solver: SolverUIPC, scene, tets: np.ndarray) -> None:
    """Triangles not on a tetrahedral body: isotropic stable Neo-Hookean membrane by default (matching SolverVBD), or
    strain-limiting Baraff-Witkin where requested via ``Config.cloth_strain_rate`` or ``uipc:cloth_strain_rate``, plus
    explicit discrete-shell hinges with Newton's ``edge_rest_angle`` directly; in a coupled solver's view, not another
    entry's (``_own_elements``)."""
    model = solver.model
    solver._parts.cloth_tri_rows = np.zeros(0, np.int64)
    if model.tri_count == 0:
        return
    all_tris = model.tri_indices.numpy().reshape(-1, 3).astype(np.int64)
    on_tet = np.zeros(model.particle_count, bool)
    on_tet[tets.ravel()] = True
    cloth = ~on_tet[all_tris].all(axis=1) & _own_elements(model)[0]
    if not cloth.any():
        return
    cloth_rows = np.flatnonzero(cloth)
    tris = all_tris[cloth]
    mat = model.tri_materials.numpy().astype(np.float64).reshape(-1, 5)[cloth]
    k_mu, k_lambda = mat[:, 0], mat[:, 1]
    bad = np.flatnonzero(~(np.isfinite(k_mu) & (k_mu >= 0.0)))
    if len(bad):
        k = int(bad[0])
        raise ValueError(
            f"SolverUIPC: triangle {int(cloth_rows[k])} has tri_materials tri_ke={k_mu[k]!r}; "
            "tri_ke must be finite and not negative."
        )
    bad = np.flatnonzero(~np.isfinite(k_lambda))
    if len(bad):
        k = int(bad[0])
        raise ValueError(
            f"SolverUIPC: triangle {int(cloth_rows[k])} has tri_materials tri_ka={k_lambda[k]!r}; tri_ka must be finite."
        )
    nonzero = (k_mu != 0.0) | (k_lambda != 0.0)
    bad = np.flatnonzero(nonzero & ~(k_lambda + k_mu > 0.0))
    if len(bad):
        k = int(bad[0])
        raise ValueError(
            f"SolverUIPC: triangle {int(cloth_rows[k])} has tri_materials tri_ke={k_mu[k]!r}, "
            f"tri_ka={k_lambda[k]!r}; tri_ka + tri_ke must be positive (or both 0)."
        )

    # per-triangle strain rate custom attribute (uipc:cloth_strain_rate)
    rate_attr = getattr(getattr(model, "uipc", None), "cloth_strain_rate", None)
    per_tri_rate = None
    if rate_attr is not None:
        per_tri_rate = rate_attr.numpy().astype(np.float64).reshape(-1)[cloth]
        bad_r = np.flatnonzero(~(np.isfinite(per_tri_rate) & (per_tri_rate >= 0.0)))
        if len(bad_r):
            k = int(bad_r[0])
            raise ValueError(
                f"SolverUIPC: triangle {int(cloth_rows[k])} has uipc:cloth_strain_rate={per_tri_rate[k]!r}; "
                "uipc:cloth_strain_rate must be finite and not negative."
            )
    if solver._cloth_strain_rate is not None:
        bw_mask = np.ones(len(tris), bool)
        eta = np.full(len(tris), solver._cloth_strain_rate)
        if per_tri_rate is not None:
            eta = np.where(per_tri_rate > 0.0, per_tri_rate, eta)
    elif per_tri_rate is not None and (per_tri_rate > 0.0).any():
        bw_mask = per_tri_rate > 0.0
        eta = per_tri_rate
    else:
        bw_mask = np.zeros(len(tris), bool)
        eta = None
    nh_mask = ~bw_mask
    # ArrayScene orders Baraff-Witkin triangles before stable Neo-Hookean ones in rest_scales().triangles
    solver._parts.cloth_tri_rows = np.concatenate([cloth_rows[bw_mask], cloth_rows[nh_mask]])

    # Newton's tri_poses are the inverses of the rest edges in each triangle's edge frame, the frame add_shell
    # takes them in, computed by Newton's builders in float64 from particle_q and stored in float32: a triangle
    # whose tri_poses are the rounding of the rest edges of particle_q takes those in float64 (_rest_edges)
    x = model.particle_q.numpy().astype(np.float64)
    rest_edges = _rest_edges(x, tris, model.tri_poses.numpy().reshape(-1, 2, 2)[cloth])

    # Explicit hinges: Newton (o0, o1, v1, v2) -> libuipc (o0, v1, v2, o1); atan2 dihedral angle matches edge_rest_angle
    # directly (0 on a flat hinge to rounding) and preserves hinges on non-manifold edges and non-orientable cloths
    hinges, ke, angles = None, None, None
    if model.edge_count:
        e = model.edge_indices.numpy().reshape(-1, 4).astype(np.int64)
        edge_ke = model.edge_bending_properties.numpy().astype(np.float64).reshape(-1, 2)[:, 0]
        n = model.particle_count
        cloth_keys = np.unique(
            np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1) @ [n, 1]
        )
        keys = np.sort(e[:, 2:4], axis=1) @ [n, 1]
        sel = (e[:, 0] >= 0) & (e[:, 1] >= 0) & np.isin(keys, cloth_keys)
        if sel.any():
            sel_rows = np.flatnonzero(sel)
            ke_sel = edge_ke[sel]
            bad_e = np.flatnonzero(~(np.isfinite(ke_sel) & (ke_sel >= 0.0)))
            if len(bad_e):
                k = int(bad_e[0])
                raise ValueError(
                    f"SolverUIPC: bending edge {int(sel_rows[k])} has edge_bending_properties edge_ke={ke_sel[k]!r}; "
                    "edge_ke must be finite and not negative."
                )
            active = ke_sel > 0.0
            if active.any():
                active_rows = sel_rows[active]
                e_act = e[active_rows]
                angles_act = model.edge_rest_angle.numpy()[active_rows].astype(np.float64)
                bad_a = np.flatnonzero(~np.isfinite(angles_act))
                if len(bad_a):
                    k = int(bad_a[0])
                    raise ValueError(
                        f"SolverUIPC: bending edge {int(active_rows[k])} has edge_rest_angle={angles_act[k]!r}; "
                        "edge_rest_angle must be finite."
                    )
                hinges = e_act[:, [0, 2, 3, 1]]
                ke = ke_sel[active]
                angles = angles_act

    if bw_mask.any():
        stretch = k_mu[bw_mask] + 0.5 * k_lambda[bw_mask]
        shear = 0.5 * k_mu[bw_mask]
        scene.add_shell(
            tris[bw_mask],
            stretch,
            stretch,
            shear,
            eta[bw_mask],
            hinges=hinges,
            bending_stiffness=ke,
            rest_edges=None if rest_edges is None else rest_edges[bw_mask],
            rest_angles=angles,
            rest_scale=1.0,  # written from the activations at every step (features.activations)
        )
        hinges = ke = angles = None
    if nh_mask.any():
        scene.add_shell(
            tris[nh_mask],
            mu=k_mu[nh_mask],
            lam=k_lambda[nh_mask],
            hinges=hinges,
            bending_stiffness=ke,
            rest_edges=None if rest_edges is None else rest_edges[nh_mask],
            rest_angles=angles,
            rest_scale=1.0,  # written from the activations at every step (features.activations)
        )


def _add_springs(solver: SolverUIPC, scene) -> None:
    """Newton's springs of positive rest length as libuipc's Hookean springs: ``0.5 ke (l - L0)^2`` each
    (``spring_kappa`` with a radius of 1 m, which only scales the energy, since a spring is no contact
    primitive). Those of rest length 0 become stitches (``_add_stitches``)."""
    model = solver.model
    solver._parts.zero_springs = np.zeros(0, np.int64)
    if model.spring_count == 0:
        return
    edges = model.spring_indices.numpy().reshape(-1, 2).astype(np.int64)
    rest = model.spring_rest_length.numpy().astype(np.float64)
    ke = model.spring_stiffness.numpy().astype(np.float64)
    own = _own_elements(model)[2]  # in a coupled solver's view, not another entry's
    solver._parts.zero_springs = np.flatnonzero((rest == 0.0) & own)
    hookean = (rest > 0.0) & own
    if not hookean.any():
        return
    kappa = solver._uipc_warp.arrays.spring_kappa(ke[hookean], rest[hookean], 1.0)
    scene.add_springs(edges[hookean], kappa, rest_lengths=rest[hookean], radius=1.0)


def _plan_attachments(solver: SolverUIPC) -> None:
    """The anchors of every body that attachments hold (:ref:`uipc-attachments`): the distinct
    ``attachment_particle_body_body_point`` of its attachments in the order they first appear, and for every attachment
    its anchor among its body's."""
    model = solver.model
    count = model.attachment_particle_body_count
    solver._parts.body_anchors = {}
    solver._parts.attachment_anchor = np.zeros(count, np.int64)
    solver._parts.attachment_inputs = ()
    if count == 0:
        return
    body = model.attachment_particle_body_body.numpy().astype(np.int64)
    particle = model.attachment_particle_body_particle.numpy().astype(np.int64)
    point = model.attachment_particle_body_body_point.numpy()
    solver._parts.attachment_inputs = (body, particle, point.copy())
    for b in np.unique(body):
        rows = np.flatnonzero(body == b)
        points, first, inverse = np.unique(point[rows], axis=0, return_index=True, return_inverse=True)
        order = np.argsort(first)
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        solver._parts.body_anchors[int(b)] = points[order].astype(np.float64)
        solver._parts.attachment_anchor[rows] = rank[inverse.reshape(-1)]


def _attachment_penalties(solver: SolverUIPC, mass: np.ndarray) -> np.ndarray:
    """The penalty of every attachment if it is hard (infinite stiffness): a ball joint's, ``joint_strength_ratio``
    times the dynamic masses it joins (a particle that is not fixed, a dynamic body), in the units of the
    incremental potential, so that its stiffness is that over ``dt^2``."""
    model = solver.model
    count = model.attachment_particle_body_count
    if count == 0:
        return np.zeros(1)
    body = model.attachment_particle_body_body.numpy().astype(np.int64)
    particle = model.attachment_particle_body_particle.numpy().astype(np.int64)
    particle_mass = np.where(solver._parts.fixed_particle, 0.0, model.particle_mass.numpy().astype(np.float64))
    body_mass = np.where(solver._parts.kinematic_body, 0.0, mass)
    return solver._joint_strength_ratio * (particle_mass[particle] + body_mass[body])


def _add_stitches(solver: SolverUIPC, scene) -> None:
    """Newton's particle-body attachments and springs of rest length 0 as libuipc's soft vertex stitches of rest length
    0 (:ref:`uipc-attachments`): an attachment between its particle and its body's anchor, a spring between its two
    particles. Keeps the attachment of every stitch, or -1 less its spring, for the stiffness written at every step."""
    model = solver.model
    pairs, source = [], []
    if model.attachment_particle_body_count:
        body, particle, _ = solver._parts.attachment_inputs
        anchor = scene.layout().body_anchor_offsets[body] + solver._parts.attachment_anchor
        pairs.append(np.stack([particle, anchor], axis=1))
        source.append(np.arange(len(body)))
    if len(solver._parts.zero_springs):
        pairs.append(model.spring_indices.numpy().reshape(-1, 2).astype(np.int64)[solver._parts.zero_springs])
        source.append(-1 - solver._parts.zero_springs)
    solver._parts.stitch_source = np.concatenate(source).astype(np.int32) if source else np.zeros(0, np.int32)
    if pairs:
        scene.add_stitches(np.concatenate(pairs), _stitch_kappa(solver, solver._config.dt), 0.0)
    # the distance joints of one length: a stitch of that rest length between the anchors of their two sides,
    # after the other stitches (docs/solvers/uipc.rst > "Distance joints")
    solver._parts.distance_first = len(solver._parts.stitch_source)
    if len(solver._joints.distance):
        offsets = scene.layout().body_anchor_offsets
        a = solver._joints.distance_anchor
        ends = np.stack([offsets[a[:, 0, 0]] + a[:, 0, 1], offsets[a[:, 1, 0]] + a[:, 1, 1]], axis=1)
        dt = solver._config.dt
        model = solver.model
        first = model.joint_qd_start.numpy()[solver._joints.distance]
        length = model.joint_limit_lower.numpy()[first].astype(np.float64)
        kappa = solver._distance_hard.numpy() / (dt * dt)
        kappa[~model.joint_enabled.numpy()[solver._joints.distance]] = 0.0
        solver._parts.distance_first = scene.add_stitches(ends, kappa, length)


def _stitch_kappa(solver: SolverUIPC, dt: float) -> np.ndarray:
    """The stiffness of every stitch for a step of ``dt``, as ``_stitch_stiffness`` writes it, on the host."""
    model, source = solver.model, solver._parts.stitch_source
    kappa = np.zeros(len(source))
    attached = source >= 0
    if attached.any():
        k = model.attachment_particle_body_stiffness.numpy().astype(np.float64)
        hard = np.isinf(k)
        k[hard] = solver._attachment_hard.numpy()[hard] / (dt * dt)
        k[~model.attachment_particle_body_enabled.numpy()] = 0.0
        kappa[attached] = k[source[attached]]
    if (~attached).any():
        kappa[~attached] = model.spring_stiffness.numpy().astype(np.float64)[-1 - source[~attached]]
    return kappa


def _write_stitch_stiffness(solver: SolverUIPC, dt: float) -> None:
    """The stiffness of every stitch for a step of ``dt`` (``_stitch_stiffness``), on the device, so that a
    captured step takes the attachments' stiffness and enabled flags of its replay, and the hard ones' penalty
    for its own ``dt``; and of the distance joints' stitches (``_distance_stiffness``)."""
    model = solver.model
    for kappa, rest_length, source in solver._distance_rows:
        wp.launch(
            _distance_stiffness,
            source.shape[0],
            inputs=[
                source,
                solver._distance_joints_device,
                model.joint_qd_start,
                model.joint_enabled,
                model.joint_limit_lower,
                solver._distance_hard,
                wp.float64(1.0 / (dt * dt)),
            ],
            outputs=[kappa, rest_length],
            device=model.device,
        )
    if not solver._stitch_rows:
        return
    model = solver.model
    attached = model.attachment_particle_body_count > 0
    springs = model.spring_count > 0
    for kappa, source in solver._stitch_rows:
        wp.launch(
            _stitch_stiffness,
            source.shape[0],
            inputs=[
                source,
                model.attachment_particle_body_stiffness if attached else None,
                model.attachment_particle_body_enabled if attached else None,
                solver._attachment_hard,
                model.spring_stiffness if springs else None,
                wp.float64(1.0 / (dt * dt)),
            ],
            outputs=[kappa],
            device=model.device,
        )


def _body_mass_moments(solver: SolverUIPC, stacklevel: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The dyadic mass ``(m, sum m x_bar, sum m x_bar x_bar^T)`` of every body from Newton's mass properties,
    and which bodies are kinematic (``solver._parts.kinematic_body``)."""
    model = solver.model
    nb = model.body_count
    solver._parts.kinematic_body = np.zeros(nb, bool)
    if nb == 0:
        return np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3, 3))
    body_mass = model.body_mass.numpy().astype(np.float64)
    body_com = model.body_com.numpy().astype(np.float64)
    body_inertia = model.body_inertia.numpy().astype(np.float64)
    kinematic = solver._parts.kinematic_body = _kinematic_bodies(model)
    # every body at once: the principal moments of its symmetrized inertia, ascending
    inertia = 0.5 * (body_inertia + np.swapaxes(body_inertia, 1, 2))
    moments = np.linalg.eigvalsh(inertia)
    singular = np.flatnonzero(~kinematic & (moments[:, 0] <= 0.0))
    if len(singular):
        raise ValueError(f"SolverUIPC needs a positive-definite inertia for the dynamic body {int(singular[0])}.")
    deficit = moments[:, 2] - moments[:, 0] - moments[:, 1]
    for b in np.flatnonzero((moments[:, 0] > 0.0) & (deficit >= 0.0)):
        # the second moment about the centre of mass, tr(I)/2 - I, whose smallest eigenvalue is -deficit/2, would not be
        # positive definite: the correction Newton's builder makes past the triangle inequality
        # (ModelBuilder.balance_inertia), every moment raised by the deficit and ModelBuilder.inertia_correction
        shift = deficit[b] + _INERTIA_CORRECTION
        warnings.warn(
            f"SolverUIPC: the inertia of body {b} has the principal moments {moments[b, 0]:.6g}, {moments[b, 1]:.6g} and "
            f"{moments[b, 2]:.6g}, the largest not below the sum of the others, so that its mass would have no extent "
            f"across a plane; it takes Newton's correction of the triangle inequality, every moment raised by "
            f"{shift:.6g} kg m^2 (ModelBuilder.balance_inertia).",
            NewtonWarning,
            stacklevel=stacklevel,
        )
        inertia[b] = inertia[b] + shift * np.eye(3)
    # libuipc-warp's dyadic_mass of every body: m, m c and tr(I)/2 1 - I + m c c^T, for all bodies at once
    trace = np.trace(inertia, axis1=1, axis2=2)
    second = (
        0.5 * trace[:, None, None] * np.eye(3)
        - inertia
        + body_mass[:, None, None] * np.einsum("bi,bj->bij", body_com, body_com)
    )
    return body_mass.copy(), body_mass[:, None] * body_com, second


def _scene_inputs_now(solver: SolverUIPC) -> tuple:
    """What the scene was laid out from besides gravity and the bodies' mass properties, which change in place:
    the shapes, the friction coefficients of the contact models, whether particles collide with each
    other (``Model.particle_grid``), the contact thicknesses, the particles' masses and the springs."""
    model = solver.model
    materials = (float(model.soft_contact_mu), float(model.particle_mu), model.particle_grid is not None)
    arrays = [model.particle_radius, model.particle_mass] if model.particle_count else []
    if model.spring_count:
        arrays += [model.spring_rest_length, model.spring_stiffness, model.spring_damping]
    if model.shape_count:
        arrays += [
            model.shape_transform,
            model.shape_scale,
            model.shape_material_mu,
            model.shape_material_mu_static,
            model.shape_margin,
        ]
    return (*materials, *(None if a is None else a.numpy().copy() for a in arrays))


def _element_inputs_now(solver: SolverUIPC) -> tuple:
    """What the solve was built from that Newton has no flag of its own for: the materials, rest shapes and rest
    measures of the tetrahedra, triangles and bending edges, the particles' flags (which particles are fixed and which
    elements the solver simulates), and which shapes collide with what: the shapes' collide flags, collision groups,
    collision filter pairs and ``Model.shape_contact_pairs``. ``notify_model_changed`` compares them at every
    notification."""
    model = solver.model
    uipc_ns = getattr(model, "uipc", None)
    arrays = (
        model.tet_materials,
        model.tet_poses,
        model.tri_materials,
        model.tri_poses,
        model.tri_areas,
        model.edge_bending_properties,
        model.edge_rest_angle,
        model.edge_rest_length,
        model.particle_flags,
        model.shape_flags,
        model.shape_collision_group,
        getattr(uipc_ns, "cloth_strain_rate", None),
        getattr(uipc_ns, "contact_mesh_thickness", None),
        getattr(uipc_ns, "contact_mesh_self_collision", None),
    )
    filters = np.asarray(model.shape_collision_filter_pairs_array()).copy() if model.shape_count else None
    pairs = model.shape_contact_pairs if model.shape_count else None
    if pairs is not None:
        pairs = pairs.numpy()[: model.shape_contact_pair_count].copy()
    return (*(None if a is None else a.numpy().copy() for a in arrays), filters, pairs)


def _add_shapes_and_bodies(
    solver: SolverUIPC, scene, elements: _ContactElements, *, stacklevel: int = 6
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Static shapes other than infinite planes as obstacles; every body as an affine body. A shape's surface is its
    triangle mesh, or with ``body_rounded_shapes="exact"`` a sphere's centre point and a capsule's centre segment, whose
    vertices carry the radius besides the margin as contact thickness (``_shape_surface``). Returns the bodies'
    dyadic masses."""
    model = solver.model
    meshes: dict[int, list] = {b: [] for b in range(model.body_count)}
    solver._parts.obstacle_shapes = []  # the shape of every obstacle, in the order they are added
    solver._parts.shape_core_radius = np.zeros(model.shape_count)
    # per body, the extents of its spheres and capsules laid out as their centres (_core_extent)
    extents: dict[int, list] = {}
    # per body, its shapes with a collide flag that collide with nothing, which are not laid out but give their volume
    unlaid: dict[int, list] = {}
    # the subscene of every body's rows: that of its surface vertices, as the engine takes it (one subscene)
    solver._parts.body_row_subscene = np.zeros(model.body_count, np.int64)
    if model.shape_count:
        shape_type = model.shape_type.numpy()
        shape_body = model.shape_body.numpy()
        colliding = _colliding_shapes(model)
        volume_shape = _volume_shapes(model)
        shape_xform = model.shape_transform.numpy().astype(np.float64)
        margin = model.shape_margin.numpy().astype(np.float64)
        scale = model.shape_scale.numpy()
        for s in range(model.shape_count):
            b = int(shape_body[s])
            if not colliding[s]:
                if volume_shape[s] and b >= 0 and shape_type[s] != GeoType.PLANE:
                    unlaid.setdefault(b, []).append(s)  # its volume only (_add_shapes_and_bodies)
                continue
            if shape_type[s] == GeoType.PLANE:
                if b != -1:
                    raise NotImplementedError(
                        f"SolverUIPC: the plane shape {s} is on body {b}; put planes on the world (body -1). libuipc's "
                        "half planes do not move."
                    )
                width, length = float(scale[s, 0]), float(scale[s, 1])
                if (width > 0.0) != (length > 0.0):
                    raise NotImplementedError(
                        f"SolverUIPC: the plane shape {s} has width {width:g} and length {length:g}; give it both, for "
                        "a finite plane, or neither, for an infinite one. Newton's shape contacts take such a plane as "
                        "finite and its particle contacts as infinite."
                    )
                if width <= 0.0:
                    continue  # an infinite plane: a half plane (_collect_planes)
            v, f, e, core = _shape_surface(
                model, s, solver._shape_segments, solver._rounded_shapes, solver._parts.shapes
            )
            if len(v) == 0:
                continue  # a height field without a cell, a mesh without a triangle
            solver._parts.shape_core_radius[s] = core
            v = _quat_rotate_np(shape_xform[s, 3:7], v) + shape_xform[s, :3]
            if b == -1:
                scene.add_obstacle(
                    v,
                    f,
                    edges=e,
                    thickness=margin[s] + core,
                    d_hat=None if solver._parts.shape_d_hat is None else solver._parts.shape_d_hat[s],
                    contact_element=elements.shape[s],
                    subscene_element=_subscene_of_shape(solver, s),
                )
                solver._parts.obstacle_shapes.append(s)
            else:
                meshes[b].append((v, f, e, s))
                if core > 0.0:  # the shape's extent, as anchors of its body (_add_shapes_and_bodies)
                    extent = (
                        _quat_rotate_np(shape_xform[s, 3:7], _core_extent(model, s, solver._parts.shapes))
                        + shape_xform[s, :3]
                    )
                    extents.setdefault(b, []).append(extent)
    # the shape of every surface vertex of a body, in the order of its parts (the contact rows of CONTACT_F)
    solver._parts.body_vertex_shape = [
        np.concatenate([np.full(len(v), s, np.int32) for v, *_, s in meshes[b]]) if meshes[b] else np.zeros(0, np.int32)
        for b in range(model.body_count)
    ]

    mass, first, second = _body_mass_moments(solver, stacklevel=stacklevel + 1)
    # the bodies with colliding shapes, and with kinematic_motion="aim" those of them that are kinematic, which move
    # toward their aims with the masses of their aims
    solver._parts.body_meshed = np.array([bool(meshes[b]) for b in range(model.body_count)], bool)
    solver._parts.body_shape_dyadic = _shape_dyadics(solver, meshes)
    solver._parts.aim_bodies = _aiming_bodies(solver, mass)
    # the bodies whose start the caller writes into the state, which the construction's check leaves to the first
    # step's device check (_check_start)
    solver._parts.posed_body = np.zeros(model.body_count, bool)
    solver._parts.body_start_q = np.zeros((model.body_count, 7))
    if model.body_count == 0:
        return mass, first, second
    _check_aim_inertias(solver, mass, solver._parts.aim_bodies)
    mass, first, second = _with_aim_masses(solver, (mass, first, second))
    body_q, body_qd, placed = _start_bodies(solver)
    # a kinematic body, whose pose the caller writes at every step, and a link the model leaves at the identity,
    # which the caller places by writing forward kinematics into the state (docs/solvers/uipc.rst > "State")
    solver._parts.posed_body = solver._parts.kinematic_body | placed
    # the solve is laid out at the start moved apart where its surfaces were in contact (start_check._separate_start)
    solver._parts.body_start_q = body_q.copy()
    if solver._start_shift is not None:
        body_q[:, :3] += solver._start_shift[0]
    body_com = model.body_com.numpy().astype(np.float64)
    body_mass = model.body_mass.numpy().astype(np.float64)
    body_gravity = solver._gravity[model.body_world.numpy()]
    solver._parts.body_volume = np.zeros(model.body_count)
    core_radius = solver._parts.shape_core_radius
    for b in range(model.body_count):
        parts = meshes[b]
        offsets = np.cumsum([0] + [len(v) for v, *_ in parts])
        xbar = np.concatenate([v for v, *_ in parts]) if parts else np.zeros((0, 3))
        placed = list(zip(parts, offsets[:-1], strict=True))
        tris = np.concatenate([np.zeros((0, 3), np.int64)] + [f + o for (_, f, _, _), o in placed])
        edges = np.concatenate([np.zeros((0, 2), np.int64)] + [e + o for (_, _, e, _), o in placed])
        # every vertex in the element and the subscene of its shape, with the shape's margin, and a sphere's or a
        # capsule's radius when it is its centre point or segment, as its thickness
        element = np.concatenate([np.full(len(v), elements.shape[s]) for v, *_, s in parts]) if parts else 0
        subscene = (
            np.concatenate([np.full(len(v), _subscene_of_shape(solver, s)) for v, *_, s in parts])
            if parts
            else _subscene_of_body(solver, b)
        )
        solver._parts.body_row_subscene[b] = np.atleast_1d(subscene)[0]
        thickness = (
            np.concatenate([np.full(len(v), margin[s] + core_radius[s]) for v, *_, s in parts]) if parts else 0.0
        )
        d_hat = None  # every vertex at the d_hat of its shape
        if solver._parts.shape_d_hat is not None and parts:
            d_hat = np.concatenate([np.full(len(v), solver._parts.shape_d_hat[s]) for v, *_, s in parts])
        # the volume of the closed meshes and of the spheres and capsules laid out as their centres, and of the shapes
        # with a collide flag that collide with nothing, as if they were laid out
        volume = sum(
            _core_volume(model, s, solver._parts.shapes) if core_radius[s] > 0.0 else _closed_volume(v, f)
            for v, f, _, s in parts
        )
        for s in unlaid.get(b, ()):
            v, f, _, core = _shape_surface(
                model, s, solver._shape_segments, solver._rounded_shapes, solver._parts.shapes
            )
            volume += _core_volume(model, s, solver._parts.shapes) if core > 0.0 else _closed_volume(v, f)
        if volume <= 0.0:
            # no closed collision mesh: the volume of water of that mass
            volume = max(body_mass[b], 1.0e-12) / 1000.0
        solver._parts.body_volume[b] = volume
        R = _quat_to_matrix_np(body_q[b, 3:7])
        w = body_qd[b, 3:6]
        W = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
        scene.add_affine_body(
            xbar,
            tris,
            edges=edges,
            mass=mass[b],
            first_moment=first[b],
            second_moment=second[b],
            volume=volume,
            kappa=_BODY_KAPPA if solver._body_kappa is None else solver._body_kappa,
            p=body_q[b, :3],
            A=R,
            p_dot=body_qd[b, :3] - np.cross(w, R @ body_com[b]),
            A_dot=W @ R,
            fixed=bool(solver._parts.kinematic_body[b]) and b not in solver._parts.aim_bodies,
            thickness=thickness,
            d_hat=d_hat,
            contact_element=element,
            subscene_element=subscene,
            # a kinematic body moving toward its aim falls with nothing: gravity does not move it
            gravity=np.zeros(3) if b in solver._parts.aim_bodies else body_gravity[b],
            # the anchors of the attachments and distance joints, then the extents of the spheres and capsules, which
            # the Newton loop's displacement test takes as it takes a triangulation's vertices
            anchors=np.concatenate([solver._parts.body_anchors.get(b, np.zeros((0, 3))), *extents.get(b, [])]),
        )
    return mass, first, second


def _default_kinematic_motion(solver: SolverUIPC) -> tuple[str, str | None]:
    """Return the ``kinematic_motion`` that ``None`` picks for the solve being built, and why it picks the jump.

    It picks ``"aim"`` on the barrier pipeline when every kinematic body that would aim can, and ``"jump"`` otherwise
    (:ref:`uipc-kinematic-bodies`). A body would aim when it is kinematic, has mass and has a colliding shape other than
    a plane. It cannot aim under ``contact_constitution="al-ipc"``, with independent worlds when it belongs to the
    global world, and when its inertia is not positive definite: there an explicit ``"aim"`` is refused."""
    if solver._config.contact_constitution == "al-ipc":
        return "jump", "contact_constitution='al-ipc' takes no aims"
    model = solver.model
    if model.body_count == 0:
        return "aim", None
    would = _kinematic_bodies(model) & (model.body_mass.numpy() > 0.0)
    if model.shape_count:
        shape_body = model.shape_body.numpy()
        on_body = _colliding_shapes(model) & (shape_body >= 0) & (model.shape_type.numpy() != GeoType.PLANE)
        meshed = np.zeros(model.body_count, bool)
        meshed[shape_body[on_body]] = True
        would &= meshed
    else:
        would[:] = False
    if solver._independent:
        lost = np.flatnonzero(would & (model.body_world.numpy() < 0))
        if len(lost):
            return "jump", f"the kinematic body {int(lost[0])} belongs to the global world, with independent worlds"
    inertia = model.body_inertia.numpy().astype(np.float64)
    for b in np.flatnonzero(would):
        if np.linalg.eigvalsh(0.5 * (inertia[b] + inertia[b].T)).min() <= 0.0:
            return "jump", f"the kinematic body {int(b)} has mass but a singular inertia"
    return "aim", None


def _check_aim_inertias(solver: SolverUIPC, mass: np.ndarray, aims: np.ndarray) -> None:
    """Refuse an aiming body ``aims`` of mass ``mass`` above 0 without a positive-definite inertia: its aim moves with
    its own mass and second moment (``_with_aim_masses``), which would hold none of its turn. When the solve is built,
    and when a notification takes new masses of the aims in place."""
    inertia = solver.model.body_inertia.numpy().astype(np.float64)
    for b in aims:
        if mass[b] > 0.0 and np.linalg.eigvalsh(0.5 * (inertia[b] + inertia[b].T)).min() <= 0.0:
            raise ValueError(
                f"SolverUIPC needs a positive-definite inertia for the kinematic body {b}, which "
                "kinematic_motion='aim' moves with its mass; give it one, or leave kinematic_motion at its default "
                "(None), which takes 'jump' for such a model."
            )


def _aiming_bodies(solver: SolverUIPC, mass: np.ndarray) -> np.ndarray:
    """With ``kinematic_motion="aim"``, the bodies that move toward their aims (:ref:`uipc-kinematic-bodies`): the
    kinematic bodies with colliding shapes (``solver._parts.body_meshed``) that have a mass ``mass`` above 0, and those
    of mass 0 whose shapes enclose a volume (``solver._parts.body_shape_dyadic``), the aim's mass then spread over that
    volume (``_with_aim_masses``), that no joint joins to another body. A kinematic body of mass 0 that a joint joins to
    another body (an anchor, a cable's end) keeps the jump, which holds the joint where the caller puts the body, where
    an aim would let the joint's load move and turn it by its lag; so does one whose shapes enclose no volume, such as a
    single triangle, and, with independent worlds, one of the global world, which every world would push. No body with
    ``"jump"``."""
    model = solver.model
    if not solver._aims or model.body_count == 0:
        return np.zeros(0, np.int64)
    massless = mass <= 0.0
    able = ~massless | ((solver._parts.body_shape_dyadic[0] > 0.0) & ~_joined_bodies(model))
    if solver._independent:
        able &= ~(massless & (model.body_world.numpy() < 0))
    return np.flatnonzero(solver._parts.kinematic_body & solver._parts.body_meshed & able)


def _joined_bodies(model: Model) -> np.ndarray:
    """Which bodies a joint joins to another body (as parent or child of a joint whose other end is a body, not the
    world), enabled or not."""
    joined = np.zeros(model.body_count, bool)
    if model.joint_count:
        parent, child = model.joint_parent.numpy(), model.joint_child.numpy()
        both = (parent >= 0) & (child >= 0)
        joined[parent[both]] = True
        joined[child[both]] = True
    return joined


def _shape_dyadics(solver: SolverUIPC, meshes: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The dyadic mass ``(m, sum m x_bar, sum m x_bar x_bar^T)`` at a density of 1 kg/m^3 of the colliding shapes of
    every kinematic body, ``meshes`` holding each body's parts in its frame: a closed triangle mesh as libuipc's affine
    body takes it, and a sphere's centre point or a capsule's two ends each as a ball of the shape's radius. A mesh that
    encloses no volume (open or flat) adds nothing; zero for the other bodies."""
    model = solver.model
    nb = model.body_count
    m, first, second = np.zeros(nb), np.zeros((nb, 3)), np.zeros((nb, 3, 3))
    core_radius = solver._parts.shape_core_radius
    for b in np.flatnonzero(solver._parts.kinematic_body):
        for v, tris, _, s in meshes[b]:
            r = float(core_radius[s])
            if r > 0.0:
                ball = 4.0 / 3.0 * np.pi * r**3
                for c in np.asarray(v, np.float64).reshape(-1, 3):
                    m[b] += ball
                    first[b] += ball * c
                    second[b] += ball * (np.outer(c, c) + 0.2 * r * r * np.eye(3))
            elif len(tris):
                try:
                    mk, fk, sk, _ = solver._uipc_warp.arrays.mesh_dyadic_mass(v, tris, 1.0)
                except ValueError:  # an open or flat mesh encloses no volume
                    continue
                m[b] += mk
                first[b] += fk
                second[b] += sk
    return m, first, second


def _aim_reference_masses(solver: SolverUIPC) -> tuple[np.ndarray, np.ndarray]:
    """Per body and per particle, the mass of the unknowns of the step that can load it: the dynamic bodies and the
    particles that are not fixed of its world and of the global world, every world's for one of the global world; for a
    particle at least its own mass, and 1 kg where nothing can load it."""
    model = solver.model
    nb, n = model.body_count, model.particle_count
    worlds = max(int(model.world_count), 1)
    totals = np.zeros(worlds + 1)  # every local world's, then the global world's
    body_world = model.body_world.numpy().astype(np.int64) if nb else np.zeros(0, np.int64)
    particle_world = model.particle_world.numpy().astype(np.int64) if n else np.zeros(0, np.int64)
    particle_mass = model.particle_mass.numpy().astype(np.float64) if n else np.zeros(0)
    if nb:
        mass = np.where(_kinematic_bodies(model), 0.0, model.body_mass.numpy().astype(np.float64))
        np.add.at(totals, np.where(body_world < 0, worlds, body_world), mass)
    if n:
        flags = model.particle_flags.numpy()
        fixed = (particle_mass <= 0.0) | ((flags & int(ParticleFlags.ACTIVE)) == 0)
        np.add.at(totals, np.where(particle_world < 0, worlds, particle_world), np.where(fixed, 0.0, particle_mass))

    def of(world):
        return np.where(world < 0, totals.sum(), totals[np.clip(world, 0, worlds - 1)] + totals[worlds])

    particle = np.maximum(of(particle_world), particle_mass)
    return of(body_world), np.where(particle > 0.0, particle, 1.0)


def _aiming_particles(solver: SolverUIPC) -> np.ndarray:
    """With ``kinematic_motion="aim"``, the kinematic particles that move toward their aims (:ref:`uipc-kinematic-bodies`),
    as a mask: those of a mesh that the caller moves as a whole, vertices of cloth or tetrahedra whose every triangle,
    tetrahedron, spring and hinge holds kinematic particles only (a roller, a moving obstacle). A kinematic particle with
    a free particle in one of its elements pins a mesh, and keeps the jump, which holds it exactly; so do a coupled
    solver's proxy particles, attached particles, particles in no element, which collide with no shape, and with
    independent worlds those of the global world."""
    model = solver.model
    n = model.particle_count
    out = np.zeros(n, bool)
    if not solver._aims or n == 0:
        return out
    mass = model.particle_mass.numpy()
    fixed = (mass <= 0.0) | ((model.particle_flags.numpy() & int(ParticleFlags.ACTIVE)) == 0)
    if not fixed.any():
        return out
    on_mesh, mixed = np.zeros(n, bool), np.zeros(n, bool)
    own = _own_elements(model)
    for rows, mask, k in zip((model.tri_indices, model.tet_indices, model.spring_indices), own, (3, 4, 2), strict=True):
        if rows is None or not len(mask):
            continue
        cells = rows.numpy().reshape(-1, k).astype(np.int64)[mask]
        if k > 2:
            on_mesh[cells.reshape(-1)] = True
        mixed[cells[~fixed[cells].all(axis=1)].reshape(-1)] = True
    if model.edge_count:
        hinges = model.edge_indices.numpy().reshape(-1, 4).astype(np.int64)
        valid = hinges >= 0
        free = np.where(valid, ~fixed[np.maximum(hinges, 0)], False).any(axis=1)
        mixed[hinges[free][valid[free]]] = True
    out = fixed & on_mesh & ~mixed & ~_proxy_particles(model)
    if model.attachment_particle_body_count:
        out[model.attachment_particle_body_particle.numpy().astype(np.int64)] = False
    if solver._independent:
        out &= model.particle_world.numpy() >= 0
    return out


def _with_aim_masses(solver: SolverUIPC, dyadic: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``dyadic`` with the mass of every aim (``solver._parts.aim_bodies``) in place of its body's: the larger of the
    body's mass and the mass of the unknowns that can load it (``_aim_reference_masses``), spread as the body's mass
    is, or for a body of mass 0 over the volume of its shapes (``_shape_dyadics``). The soft transform constraint pulls
    a body toward its aim with ``kinematic_strength_ratio`` times that mass, so that a load lags the aim by about
    ``F dt^2 / ((1 + ratio) m)`` whatever the mass the model gives the body; a body of the model's mass 0 with nothing
    to load it takes the mass of its volume at 1000 kg/m^3, Newton's default density."""
    aims = solver._parts.aim_bodies
    if aims is None or not len(aims):
        return dyadic
    mass, first, second = (np.array(a, np.float64, copy=True) for a in dyadic)
    reference = _aim_reference_masses(solver)[0]
    shape_m, shape_first, shape_second = solver._parts.body_shape_dyadic
    for b in aims:
        if mass[b] > 0.0:
            m0, f0, s0 = mass[b], first[b].copy(), second[b].copy()
        else:
            m0, f0, s0 = shape_m[b], shape_first[b], shape_second[b]
        target = max(mass[b], reference[b])
        if target <= 0.0:
            target = 1000.0 * shape_m[b]
        k = target / m0
        mass[b], first[b], second[b] = target, k * f0, k * s0
    return mass, first, second


# a link of an articulation whose pose in the model differs from forward kinematics by more than this, in metres and in
# radians of a turn, is a link whose start the caller places; below it, the rounding of poses computed in float32 or
# imported through another path: forward kinematics down a cable of 32 segments lands 2.5e-5 m from the poses the
# builder gave them
_POSE_TOLERANCE = 1.0e-4


def _start_bodies(solver: SolverUIPC) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The poses and twists the bodies are built at and the start check tests (:ref:`uipc-state`): ``model.body_q`` and
    ``model.body_qd``, but for a body whose pose there is the identity, where ``ModelBuilder.add_link`` and ``add_body``
    put a body given no transform: it starts where ``newton.eval_fk`` puts it from ``model.joint_q`` and
    ``model.joint_qd``, the pose with which a maximal-coordinate solver starts once the caller has written forward
    kinematics into the state. Also the links whose start the caller places, which the first step checks: those that
    forward kinematics puts elsewhere than the identity, and the links of an articulation whose pose in the model is not
    where forward kinematics puts it, as when an importer places a robot and the caller then sets its ``joint_q``; these
    keep the model's pose here."""
    model = solver.model
    body_q = model.body_q.numpy().astype(np.float64)
    body_qd = model.body_qd.numpy().astype(np.float64)
    if model.articulation_count == 0 or model.body_count == 0:
        return body_q, body_qd, np.zeros(model.body_count, bool)
    identity = np.array([0, 0, 0, 0, 0, 0, 1], np.float32)
    fk = SimpleNamespace(body_q=wp.clone(model.body_q), body_qd=wp.clone(model.body_qd))
    eval_fk(model, model.joint_q, model.joint_qd, fk)
    fk_q = fk.body_q.numpy()
    held = model.body_q.numpy()
    unplaced = np.all(held == identity, axis=1)
    body_q[unplaced] = fk_q.astype(np.float64)[unplaced]
    body_qd[unplaced] = fk.body_qd.numpy().astype(np.float64)[unplaced]
    # forward kinematics leaves a body in no articulation where the model holds it: no difference
    apart = np.linalg.norm(held[:, :3].astype(np.float64) - fk_q[:, :3], axis=1) > _POSE_TOLERANCE
    # the turn between the two rotations, of their quaternions made unit (a float32 quaternion is off unit length by
    # its rounding, which the arccos of their dot product reads as a turn of a milliradian): 4 asin(|qa -+ qb| / 2)
    qa = held[:, 3:].astype(np.float64)
    qb = fk_q[:, 3:].astype(np.float64)
    qa /= np.maximum(np.linalg.norm(qa, axis=1), 1e-300)[:, None]
    qb /= np.maximum(np.linalg.norm(qb, axis=1), 1e-300)[:, None]
    chord = np.minimum(np.linalg.norm(qa - qb, axis=1), np.linalg.norm(qa + qb, axis=1))
    apart |= 4.0 * np.arcsin(np.clip(0.5 * chord, 0.0, 1.0)) > _POSE_TOLERANCE
    return body_q, body_qd, (unplaced & ~np.all(fk_q == identity, axis=1)) | (apart & ~unplaced)


def _engine_dyadic(solver: SolverUIPC, dyadic: tuple) -> tuple:
    """The bodies' dyadic masses as the engine holds them: the world's (zero) after Newton's bodies."""
    if solver._joints.world_body < 0:
        return dyadic
    mass, first, second = dyadic
    return np.append(mass, 0.0), np.vstack([first, np.zeros((1, 3))]), np.concatenate([second, np.zeros((1, 3, 3))])


def _update_turn_stiffness_masses(solver: SolverUIPC, dyadic: tuple) -> None:
    """Update ``TurnStiffness`` in place for new body mass moments (``BODY_INERTIAL_PROPERTIES``): its bodies' second
    moments about their centres of mass, its rod anchors' lever arms, and its affine-body list (so ``engine.grow()``
    re-attaches with the new moments)."""
    turn = solver._turn_stiffness
    if turn is None:
        return
    mass, first, second = _engine_dyadic(solver, dyadic)
    turn.affine_bodies = [
        replace(b, mass=float(mass[k]), first_moment=first[k], second_moment=second[k])
        for k, b in enumerate(turn.affine_bodies)
    ]
    bodies = turn.bodies
    if not len(bodies):
        return
    m = mass[bodies]
    c = np.divide(first[bodies], m[:, None], out=np.zeros((len(bodies), 3)), where=m[:, None] > 0.0)
    spread = second[bodies] - m[:, None, None] * np.einsum("bi,bj->bij", c, c)
    turn.data.spread.assign(spread)
    slot_of = {int(k): i for i, k in enumerate(bodies)}
    for rod, _slot, lever2 in turn.data.rods:
        if not rod.n:
            continue
        arms = np.zeros((rod.n, 2))
        for j in range(rod.n):
            for side in range(2):
                i = slot_of.get(int(rod.pairs[j, side]), -1)
                if i >= 0:
                    arms[j, side] = float(np.sum((rod.anchors[j, side] - c[i]) ** 2))
        lever2.assign(arms)


def _collect_planes(solver: SolverUIPC) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """The points, normals and shapes of the static infinite planes that collide, each point moved out by the shape's
    margin."""
    model = solver.model
    if model.shape_count == 0:
        return np.zeros((0, 3)), np.zeros((0, 3)), []
    shape_body = model.shape_body.numpy()
    infinite = _infinite_planes(model) & _colliding_shapes(model) & (shape_body == -1)
    shape_xform = model.shape_transform.numpy()
    margin = model.shape_margin.numpy().astype(np.float64)
    P, N, shapes = [], [], []
    for s in np.flatnonzero(infinite).tolist():
        xf = shape_xform[s].astype(np.float64)
        n = _quat_rotate_np(xf[3:7], np.array([0.0, 0.0, 1.0]))
        # a half plane has no thickness: its margin moves its surface out along the normal
        P.append(xf[:3] + margin[s] * n)
        N.append(n)
        shapes.append(s)
    return np.asarray(P).reshape(-1, 3), np.asarray(N).reshape(-1, 3), shapes
