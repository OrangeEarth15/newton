# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""SolverUIPC's triangulation of Newton's collision shapes: capsules (with ``body_rounded_shapes="mesh"``; by default a capsule
is its centre segment, test_uipc_rounded_shapes.py), cylinders, cones, ellipsoids, convex hulls and scaled meshes rest on
the ground at their triangulated extents, along local Z, with ``body_shape_segments`` segments around; a finite plane ends at
its edges; a plane on a body is refused."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.tests.uipc._fixtures import _TIGHT, D_HAT, _assert_refused, _box_body, _run
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, requires

_D_HAT = 1.0e-3
# _TIGHT with ten times its velocity tolerance (1e-5 m/s: an update of at most 1e-7 m at the steps of 0.01 s), far below
# the band of d_hat (1 mm) in which the shapes come to rest
_SETTLED = {**_TIGHT, "newton_velocity_tolerance": 1.0e-5}


def _rotation(axis, angle):
    """The rotation matrix of ``angle`` about ``axis``."""
    axis = np.asarray(axis, np.float64) / np.linalg.norm(axis)
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * K @ K


def _quat(R):
    """The quaternion (x, y, z, w) of the rotation matrix ``R``."""
    w = 0.5 * np.sqrt(max(1.0 + R[0, 0] + R[1, 1] + R[2, 2], 0.0))
    return np.array(
        [(R[2, 1] - R[1, 2]) / (4.0 * w), (R[0, 2] - R[2, 0]) / (4.0 * w), (R[1, 0] - R[0, 1]) / (4.0 * w), w]
    )


def _pyramid():
    """A square pyramid, base 0.1 m wide on z = 0 and apex 0.08 m up, as a closed triangle mesh."""
    v = np.array([[-0.05, -0.05, 0.0], [0.05, -0.05, 0.0], [0.05, 0.05, 0.0], [-0.05, 0.05, 0.0], [0.0, 0.0, 0.08]])
    f = np.array([[0, 2, 1], [0, 3, 2], [0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    return newton.Mesh(v, f.reshape(-1))


def _mesh(kind, segments):
    """The triangle mesh of a shape as the documentation says SolverUIPC makes it: Newton's mesh of the type along
    local Z with ``segments`` segments around, at the shape's size."""
    opts = {"compute_normals": False, "compute_uvs": False, "compute_inertia": False}
    name, size = kind
    if name == "capsule":
        return newton.Mesh.create_capsule(*size, up_axis=newton.Axis.Z, segments=segments, **opts).vertices
    if name == "cylinder":
        return newton.Mesh.create_cylinder(*size, up_axis=newton.Axis.Z, segments=segments, **opts).vertices
    if name == "cone":
        return newton.Mesh.create_cone(*size, up_axis=newton.Axis.Z, segments=segments, **opts).vertices
    if name == "ellipsoid":
        return newton.Mesh.create_ellipsoid(
            *size, num_latitudes=segments // 2, num_longitudes=segments, **opts
        ).vertices
    if name == "convex hull":
        return _pyramid().vertices * np.array(size)
    return newton.Mesh.create_box(0.1, 0.1, 0.1, duplicate_vertices=False, **opts).vertices * np.array(size)


# shape, size, pose of the body (axis, angle): lying shapes are turned about their own axis so that a face of the
# triangulation is down, for 8 segments as for the default 24 where that is checked
_SHAPES = (
    (("capsule", (0.05, 0.08)), ((1.0, 0.0, 0.0), 0.0)),
    (("capsule", (0.05, 0.08)), "lying"),
    (("cylinder", (0.1, 0.15)), ((1.0, 0.0, 0.0), 0.0)),
    (("cylinder", (0.1, 0.15)), "lying"),
    (("cone", (0.08, 0.1)), ((1.0, 0.0, 0.0), 0.0)),
    (("ellipsoid", (0.1, 0.08, 0.05)), ((1.0, 0.0, 0.0), 0.0)),
    (("ellipsoid", (0.05, 0.1, 0.08)), ((0.0, 1.0, 0.0), 0.5 * np.pi)),  # local x vertical, its shortest axis
    (("convex hull", (1.0, 1.5, 0.75)), ((1.0, 0.0, 0.0), 0.0)),
    (("mesh", (1.5, 1.0, 0.5)), ((0.0, 0.0, 1.0), 0.3)),
)


def _pose(kind, pose):
    """The rotation of a body: about an axis, or for a lying capsule or cylinder along x, turned about its axis so
    that a face of the triangulation is down: a capsule by pi / 24 (24 segments), a cylinder by pi / 8, where 8 and
    24 segments both have a face down."""
    if pose != "lying":
        return _rotation(*pose)
    turn = np.pi / 24.0 if kind[0] == "capsule" else np.pi / 8.0
    return _rotation((1.0, 0.0, 0.0), turn) @ _rotation((0.0, 1.0, 0.0), 0.5 * np.pi)


def _scene(device, gap):
    """Every shape of ``_SHAPES`` on a body of its own, ``gap`` above the ground plane with its default triangulation,
    a metre apart."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    rotations = []
    for k, (kind, pose) in enumerate(_SHAPES):
        R = _pose(kind, pose)
        rotations.append(R)
        z = gap - (_mesh(kind, 24) @ R.T)[:, 2].min()
        body = builder.add_body(xform=wp.transform(wp.vec3(float(k), 0.0, float(z)), wp.quat(*_quat(R))))
        name, size = kind
        add = {
            "capsule": lambda b, s: builder.add_shape_capsule(b, radius=s[0], half_height=s[1]),
            "cylinder": lambda b, s: builder.add_shape_cylinder(b, radius=s[0], half_height=s[1]),
            "cone": lambda b, s: builder.add_shape_cone(b, radius=s[0], half_height=s[1]),
            "ellipsoid": lambda b, s: builder.add_shape_ellipsoid(b, rx=s[0], ry=s[1], rz=s[2]),
            "convex hull": lambda b, s: builder.add_shape_convex_hull(b, mesh=_pyramid(), scale=s),
            "mesh": lambda b, s: builder.add_shape_mesh(
                b, mesh=newton.Mesh.create_box(0.1, 0.1, 0.1, duplicate_vertices=False), scale=s
            ),
        }[name]
        add(body, size)
    return builder.finalize(device=device), rotations


def _rest_gaps(model, solver, segments, steps=25):
    """How far above the ground each body's triangulated shape (``_mesh`` with ``segments``) rests after ``steps``
    steps of 0.01 s, at the body's pose then."""
    s0, s1 = model.state(), model.state()
    for _ in range(steps):
        solver.step(s0, s1, None, None, 0.01)
        s0, s1 = s1, s0
    body_q = s0.body_q.numpy().astype(np.float64)
    gaps = []
    for k, (kind, _) in enumerate(_SHAPES):
        q = body_q[k]
        x, w = q[3:6], q[6]
        v = _mesh(kind, segments)
        t = 2.0 * np.cross(x, v)
        gaps.append(float((v + w * t + np.cross(x, t))[:, 2].min() + q[2]))
    return np.array(gaps), body_q


def test_primitives_rest_at_their_triangulated_extents(test, device):
    """Rest each primitive shape on the ground at the extent of its triangulation.

    Capsules upright and lying, cylinders upright and lying, an upright cone (base at -half_height), ellipsoids with
    local z and local x vertical, a convex hull scaled (1, 1.5, 0.75) and a box mesh scaled (1.5, 1, 0.5) each start 1.5
    mm above the ground, outside d_hat, with its triangulation along local Z of 24 segments around
    (``body_rounded_shapes="mesh"`` for the capsules). Each falls onto the ground and comes to rest with the lowest point of
    that triangulation, at the body's pose, inside the barrier's reach of the ground (between 0 and d_hat), its pose
    unturned. A shape triangulated along another axis, unscaled or with other segments would rest millimetres off. With
    body_shape_segments=8 the lying cylinder rests on a face of 8 segments, r cos(pi/8) under its axis instead of r
    cos(pi/24).
    """
    model, rotations = _scene(device, 1.5 * _D_HAT)
    test.assertTrue(np.all(model.body_mass.numpy() > 0.0))  # every body falls onto the ground
    solver = newton.solvers.SolverUIPC(
        model, newton.solvers.SolverUIPC.Config(contact_d_hat=_D_HAT, body_rounded_shapes="mesh", **_SETTLED)
    )
    gaps, body_q = _rest_gaps(model, solver, 24)
    for k, ((name, _), _) in enumerate(_SHAPES):
        with test.subTest(shape=name, body=k):
            test.assertGreater(gaps[k], 0.0)
            test.assertLess(gaps[k], _D_HAT)
            np.testing.assert_allclose(np.abs(body_q[k, 3:] @ _quat(rotations[k])), 1.0, rtol=0.0, atol=1.0e-5)
    cylinder = 3
    radius = _SHAPES[cylinder][0][1][0]
    test.assertAlmostEqual(body_q[cylinder, 2] - gaps[cylinder], radius * np.cos(np.pi / 24.0), delta=1.0e-5)
    model, _ = _scene(device, 1.5 * _D_HAT)
    coarse = newton.solvers.SolverUIPC(
        model,
        newton.solvers.SolverUIPC.Config(
            contact_d_hat=_D_HAT, body_shape_segments=8, body_rounded_shapes="mesh", **_SETTLED
        ),
    )
    gaps8, body_q8 = _rest_gaps(model, coarse, 8)
    test.assertGreater(gaps8[cylinder], 0.0)
    test.assertLess(gaps8[cylinder], _D_HAT)
    test.assertAlmostEqual(body_q8[cylinder, 2] - gaps8[cylinder], radius * np.cos(np.pi / 8.0), delta=1.0e-5)
    test.assertGreater(
        body_q[cylinder, 2] - body_q8[cylinder, 2], 0.9 * radius * (np.cos(np.pi / 24) - np.cos(np.pi / 8))
    )


def _dented_box():
    """A 0.1 m box on z = 0 whose top is a pyramid sunk 0.04 m into it, its centre at z = 0.06: not convex."""
    v = [[x, y, z] for z in (0.0, 0.1) for y in (-0.05, 0.05) for x in (-0.05, 0.05)] + [[0.0, 0.0, 0.06]]
    f = [[0, 2, 1], [1, 2, 3], [0, 1, 5], [0, 5, 4], [1, 3, 7], [1, 7, 5], [3, 2, 6], [3, 6, 7], [2, 0, 4], [2, 4, 6],
         [4, 5, 8], [5, 7, 8], [7, 6, 8], [6, 4, 8]]  # fmt: skip
    return newton.Mesh(np.array(v), np.array(f).reshape(-1))


def test_convex_mesh_is_the_hull_of_its_vertices(test, device):
    """Lay a CONVEX_MESH shape out as the convex hull of its vertices, as Newton's collision takes it.

    A convex mesh whose source is a box with its top sunk into a pyramid (not convex) is laid out as the box, its hull:
    its 8 corners and 12 triangles, without the sunken vertex, scaled with the shape. A 2 cm cube dropped onto its middle
    rests on the hull's top, within d_hat of z = 0.1, not in the dent. A source that is already convex (a pyramid) keeps
    its vertices and its 6 triangles.
    """
    from newton._src.solvers.uipc.scene import _shape_mesh  # noqa: PLC0415

    builder = newton.ModelBuilder()
    dented = builder.add_shape_convex_hull(-1, mesh=_dented_box())
    pyramid = builder.add_shape_convex_hull(-1, xform=wp.transform(wp.vec3(1.0, 0.0, 0.0), wp.quat_identity()),
                                            mesh=_pyramid(), scale=(1.0, 1.5, 0.75))  # fmt: skip
    cube = _box_body(builder, (0.0, 0.0, 0.1 + 0.01 + D_HAT + 0.001), (0.01, 0.01, 0.01))
    model = builder.finalize(device=device)
    v, f = _shape_mesh(model, dented, 24)
    test.assertEqual((len(v), len(f)), (8, 12))
    np.testing.assert_allclose(float(v[:, 2].max()), 0.1, rtol=1e-6)  # the mesh's float32 vertices
    v, f = _shape_mesh(model, pyramid, 24)
    np.testing.assert_allclose(np.sort(v, axis=0), np.sort(_pyramid().vertices * [1.0, 1.5, 0.75], axis=0), atol=1e-6)
    test.assertEqual(len(f), 6)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(contact_d_hat=D_HAT, **_TIGHT))
    s0, s1 = model.state(), model.state()
    for _ in range(60):
        solver.step(s0, s1, None, None, 0.01)
        s0, s1 = s1, s0
    bottom = float(s0.body_q.numpy()[cube, 2]) - 0.01
    test.assertGreater(bottom, 0.1)
    test.assertLess(bottom, 0.1 + D_HAT)


def test_shapes_that_collide_with_nothing_are_not_laid_out(test, device):
    """Leave shapes of collision group 0 out of the contact surfaces, keeping their volume in their body's.

    A box of collision group 0 that collides with shapes (an MJCF geom of contype and conaffinity 0) takes part in no
    shape pair: without particles in the model it is not laid out (no vertex of its body's surface, and its body falls
    through the ground plane, as in Newton's other solvers), and its body's volume, which the body stiffness scales
    with, is still the box's 8e-3 m^3. With a particle in the model the box, which also collides with particles, is laid
    out.
    """
    for particles in (False, True):
        with test.subTest(particles=particles):
            builder = newton.ModelBuilder()
            builder.add_ground_plane()
            body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.2), wp.quat_identity()))
            builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=newton.ModelBuilder.ShapeConfig(collision_group=0))
            if particles:
                builder.add_particle(wp.vec3(1.0, 0.0, 0.2), wp.vec3(0.0, 0.0, 0.0), 0.01, radius=0.01)
            model = builder.finalize(device=device)
            solver = newton.solvers.SolverUIPC(model)
            offsets = solver._scene.layout().body_vertex_offsets
            test.assertEqual(int(offsets[body + 1] - offsets[body]), 8 if particles else 0)
            np.testing.assert_allclose(float(solver._parts.body_volume[body]), 8.0e-3, rtol=1e-6)  # float32 extents
            if not particles:
                s0, s1 = model.state(), model.state()
                for _ in range(40):
                    solver.step(s0, s1, None, None, 0.01)
                    s0, s1 = s1, s0
                test.assertLess(float(s0.body_q.numpy()[body, 2]), 0.0)  # through the ground


def test_finite_plane_ends_at_its_edges(test, device):
    """Let a box that slides past the edge of a finite plane fall, and hold one on an infinite plane.

    A frictionless box 0.1 m wide starts 2 mm above a plane, moving at 1 m/s along x. A plane 0.4 m wide and long still
    holds it at 0.15 s, with its centre 0.15 m out, and by 0.5 s has let it fall until its centre is below the plane (to
    -0.096 m); a quad of twice that size, as a width read as a half extent would give, would only have begun to tip it
    then. A plane of width and length 0 holds the box throughout. A plane with a width but no length is refused.
    """
    final = {}
    for width in (0.4, 0.0):
        builder = newton.ModelBuilder()
        builder.default_shape_cfg.mu = 0.0
        builder.add_shape_plane(width=width, length=width)
        box = _box_body(builder, (0.0, 0.0, 0.052), (0.05, 0.05, 0.05))
        builder.body_qd[box] = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        model = builder.finalize(device=device)
        body_q = _run(model, newton.solvers.SolverUIPC(model), 50, field="body_q")
        with test.subTest(width=width):
            test.assertGreater(body_q[14, box, 2], 0.05)  # at 0.15 s, the centre 0.15 m out, on the plane
            final[width] = body_q[-1, box]
    test.assertLess(final[0.4][2], 0.0)
    test.assertAlmostEqual(final[0.0][0], 0.5, delta=0.01)
    test.assertGreater(final[0.0][2], 0.05)
    test.assertLess(final[0.0][2], 0.05 + D_HAT)
    builder = newton.ModelBuilder()
    builder.add_shape_plane(width=0.4, length=0.0)
    _box_body(builder, (0.0, 0.0, 0.052), (0.05, 0.05, 0.05))
    _assert_refused(
        test,
        builder.finalize(device=device),
        "SolverUIPC: the plane shape 0 has width 0.4 and length 0; give it both, for a finite plane, or neither, for an "
        "infinite one. Newton's shape contacts take such a plane as finite and its particle contacts as infinite.",
    )


def test_rejects_a_plane_on_a_body(test, device):
    """Refuse a plane shape attached to a body by name when the solver is built.

    libuipc's half planes do not move. A plane on the world is taken.
    """
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    model = builder.finalize(device=device)
    newton.solvers.SolverUIPC(model)
    builder.add_shape_plane(body=body, xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()))
    model = builder.finalize(device=device)
    with test.assertRaisesRegex(NotImplementedError, "the plane shape 2 is on body 0; put planes on the world"):
        newton.solvers.SolverUIPC(model)


def test_weld_across_grid_cell_boundary(test, device):
    """Merge coincident mesh vertices that straddle a grid-cell boundary of the weld tolerance.

    A unit quad split along a seam has two vertices at x = 0.4e-6 and x = 0.6e-6 (distance 0.2 * tol < tol = 1e-6),
    straddling the half-cell boundary at 0.5e-6 where plain grid rounding assigns different cells. ``scene._weld``
    (backed by ``uipc_warp.geometry.tet_mesh.weld``) searches all 27 neighbouring cells transitively and merges them
    into a 4-vertex watertight quad; ``SolverUIPC`` lays out the 4 vertices.
    """
    from newton._src.solvers.uipc.scene import _shape_mesh, _weld  # noqa: PLC0415

    v = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.4e-6, 1.0, 0.0], [0.6e-6, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float32
    )
    f = np.array([[0, 1, 2], [1, 4, 3]], dtype=np.int32)
    vw, fw = _weld(v, f)
    test.assertEqual((len(vw), len(fw)), (4, 2))
    # transitive chain across the boundary: 0.4e-6 -> 1.1e-6 -> 1.8e-6 (steps of 0.7 * tol)
    vt = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.4e-6, 1.0, 0.0], [1.1e-6, 1.0, 0.0], [1.8e-6, 1.0, 0.0], [1.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    ft = np.array([[0, 1, 2], [1, 5, 3], [0, 5, 4]], dtype=np.int32)
    vtw, ftw = _weld(vt, ft)
    test.assertEqual((len(vtw), len(ftw)), (4, 3))
    builder = newton.ModelBuilder()
    shape = builder.add_shape_mesh(-1, mesh=newton.Mesh(v, f.reshape(-1), compute_inertia=False))
    _box_body(builder, (0.5, 0.5, 0.5), (0.05, 0.05, 0.05))
    model = builder.finalize(device=device)
    vm, fm = _shape_mesh(model, shape, 24)
    test.assertEqual((len(vm), len(fm)), (4, 2))
    solver = newton.solvers.SolverUIPC(model)
    test.assertEqual(int((solver._vertex_shape == shape).sum()), 4)


devices = get_cuda_test_devices()


@requires("uipc_warp")
class TestSolverUIPCShapes(unittest.TestCase):
    pass


for name, func in (
    ("test_primitives_rest_at_their_triangulated_extents", test_primitives_rest_at_their_triangulated_extents),
    ("test_convex_mesh_is_the_hull_of_its_vertices", test_convex_mesh_is_the_hull_of_its_vertices),
    ("test_shapes_that_collide_with_nothing_are_not_laid_out", test_shapes_that_collide_with_nothing_are_not_laid_out),
    ("test_finite_plane_ends_at_its_edges", test_finite_plane_ends_at_its_edges),
    ("test_rejects_a_plane_on_a_body", test_rejects_a_plane_on_a_body),
    ("test_weld_across_grid_cell_boundary", test_weld_across_grid_cell_boundary),
):
    add_function_test(TestSolverUIPCShapes, name, func, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
