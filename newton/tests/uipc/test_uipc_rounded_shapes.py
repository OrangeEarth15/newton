# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""SolverUIPC's spheres and capsules (``rounded_shapes``): by default a sphere is its centre point and a capsule its
centre segment, each with its radius as contact thickness, so that contact acts at the exact surface.

* Spheres and capsules (upright, lying turned about their axis, with a local transform on their body, with a margin)
  rest on the ground between their exact lowest point and ``d_hat`` above it; a capsule is two vertices and an edge, a
  sphere one vertex, and the body takes their exact volume; ``body_rounded_shapes="mesh"`` triangulates them.
* Capsules and spheres in contact keep the sum of their radii apart: crossed and parallel capsules, a sphere on a
  static capsule, two rods of ``add_rod`` dropped across each other.
* The contact rows: a sphere's rigid row has its point at the centre and the radius in its margin, as Newton's narrow
  phase writes it; a particle on a capsule has its soft row's body point on the capsule's surface.
* Friction acts at the surface point that touches: a ball rolls down a slope as its triangulation and a ball rolling
  without slipping do, a sphere wheel on a driven revolute joint drives its body, and a cable twisted on the ground
  rolls off sideways as its triangulation does.
* Under BDF2 a ball dropped onto a vertex of a triangle mesh, where 13 pairs meet it at one distance, bounces no higher
  than it started.
* The start check names the bodies of a sphere that starts inside a capsule; the argument is checked; a contact list
  past libuipc-warp's limit is named in SolverUIPC's terms.
"""

import unittest
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton.tests.uipc._fixtures import _TIGHT, _native_contacts, _rigid_rows
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, requires

_D_HAT = 1.0e-3
# how far above what it rests on a shape starts: outside d_hat, so that its barrier starts at rest, and close enough
# that it enters the barrier in its first step of 0.01 s (a fall of 1 mm)
_START = _D_HAT + 0.5e-3
_SETTLED = {**_TIGHT, "newton_velocity_tolerance": 1.0e-5}
_CONTACT_F = newton.solvers.SolverBase.ObservableKind.CONTACT_F


def _quat(axis, angle) -> wp.quat:
    return wp.quat_from_axis_angle(wp.vec3(*axis), float(angle))


def _segment(body_q, xform, half) -> np.ndarray:
    """The ends (2, 3) of the centre segment of a capsule of half height ``half`` with the local transform ``xform``,
    on a body at ``body_q`` (p, quaternion xyzw); a sphere's centre twice for ``half`` 0."""
    X = wp.transform_multiply(wp.transform(wp.vec3(*body_q[:3]), wp.quat(*body_q[3:])), xform)
    return np.array([wp.transform_point(X, wp.vec3(0.0, 0.0, z)) for z in (-half, half)], np.float64)


def _segment_distance(p, q) -> float:
    """The distance of the segments ``p`` and ``q`` (2, 3 each, either may be a point), by sampling one segment finely
    and projecting onto the other: exact to well below the tolerances used here."""
    d = q[1] - q[0]
    e = float(d @ d)
    s = np.linspace(0.0, 1.0, 4001)[:, None]
    points = p[0] + s * (p[1] - p[0])
    t = np.clip(((points - q[0]) @ d) / e, 0.0, 1.0)[:, None] if e > 0.0 else np.zeros((len(points), 1))
    return float(np.linalg.norm(points - (q[0] + t * d), axis=1).min())


def _steps(model, solver, steps, dt=0.01, each=None):
    s0, s1 = model.state(), model.state()
    for _ in range(steps):
        solver.step(s0, s1, None, None, dt)
        s0, s1 = s1, s0
        if each is not None:
            each(s0.body_q.numpy().astype(np.float64))
    return s0


# the shapes of the resting test: (name, local transform, radius, half height, margin, body rotation)
_RESTING = (
    ("sphere", wp.transform_identity(), 0.05, 0.0, 0.0, wp.quat_identity()),
    ("upright capsule", wp.transform_identity(), 0.05, 0.08, 0.0, wp.quat_identity()),
    (
        "lying capsule",
        wp.transform_identity(),
        0.05,
        0.08,
        0.0,
        wp.mul(_quat((0, 1, 0), 0.5 * np.pi), _quat((0, 0, 1), 0.45)),
    ),
    (
        "capsule on a turned, offset shape frame",
        wp.transform(wp.vec3(0.0, 0.1, 0.02), _quat((0, 1, 0), 0.5 * np.pi)),
        0.03,
        0.1,
        0.0,
        wp.quat_identity(),
    ),
    ("capsule with a margin", wp.transform_identity(), 0.04, 0.06, 0.002, _quat((1, 0, 0), 0.5 * np.pi)),
)


def _resting(device):
    """Every shape of ``_RESTING`` on a body of its own, a metre apart, its exact lowest point ``_START`` above its
    margin over the ground."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    for k, (_, xform, radius, half, margin, rotation) in enumerate(_RESTING):
        q = [0.0, 0.0, 0.0, *rotation]
        lowest = _segment(q, xform, half)[:, 2].min() - radius
        body = builder.add_body(xform=wp.transform(wp.vec3(float(k), 0.0, margin + _START - lowest), rotation))
        cfg = newton.ModelBuilder.ShapeConfig(margin=margin)
        if half > 0.0:
            builder.add_shape_capsule(body, xform=xform, radius=radius, half_height=half, cfg=cfg)
        else:
            builder.add_shape_sphere(body, xform=xform, radius=radius, cfg=cfg)
    return builder.finalize(device=device)


def test_spheres_and_capsules_rest_at_their_radius(test, device):
    """Rest each sphere and capsule on the ground between its exact lowest point and ``d_hat`` above it.

    A sphere, an upright capsule, a lying capsule turned about its own axis by 0.45 rad, a capsule whose shape frame is
    turned and offset on its body, and a capsule with a margin of 2 mm start 1.5 mm above the ground beyond their
    margin, outside d_hat, and fall onto it. After 0.4 s the lowest point of each exact shape, at the body's pose, is
    above the ground (by its margin) and less than ``d_hat`` above that, its pose unturned. The solve holds a capsule as
    two vertices and an edge and a sphere as one vertex, and a body's volume is that of its shape. With
    ``body_rounded_shapes="mesh"`` the solve holds their triangulations.
    """
    model = _resting(device)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(contact_d_hat=_D_HAT, **_SETTLED))
    body_q = _steps(model, solver, 40).body_q.numpy().astype(np.float64)
    for k, (name, xform, radius, half, margin, rotation) in enumerate(_RESTING):
        with test.subTest(shape=name):
            lowest = _segment(body_q[k], xform, half)[:, 2].min() - radius - margin
            test.assertGreater(lowest, 0.0)
            test.assertLess(lowest, _D_HAT)
            test.assertAlmostEqual(abs(float(np.dot(body_q[k, 3:], np.array(rotation)))), 1.0, delta=1.0e-5)
            volume = 4.0 / 3.0 * np.pi * radius**3 + 2.0 * half * np.pi * radius**2
            test.assertAlmostEqual(solver._parts.body_volume[k] / volume, 1.0, delta=1.0e-6)
    layout = solver._scene.layout()
    np.testing.assert_array_equal(np.diff(layout.body_vertex_offsets), [1, 2, 2, 2, 2])
    test.assertEqual(len(solver._engine.surface["edges"]), 4)
    test.assertEqual(len(solver._engine.surface["triangles"]), 0)
    meshed = newton.solvers.SolverUIPC(
        model, newton.solvers.SolverUIPC.Config(contact_d_hat=_D_HAT, body_rounded_shapes="mesh")
    )
    test.assertGreater(int(np.diff(meshed._scene.layout().body_vertex_offsets).min()), 100)
    with test.assertRaisesRegex(ValueError, "body_rounded_shapes must be one of 'exact', 'mesh', got 'core'"):
        newton.solvers.SolverUIPC.Config(body_rounded_shapes="core")


def _pair_distances(device, case):
    """A scene of two rounded shapes, the lower held, the upper dropped onto it from 2 mm above the sum of their radii,
    and the distances of their centres (segment to segment) after every step of 0.5 s. ``case``: "crossed" (a
    capsule across a static capsule), "parallel" (a capsule along a static parallel one: the edge-edge barrier of two
    parallel edges is mollified to 0, the point-edge pairs of the ends hold it), "sphere" (a sphere on a static capsule)
    or "bodies" (a capsule across a kinematic capsule body)."""
    radius, half = 0.03, 0.15
    builder = newton.ModelBuilder()
    lower = wp.transform(wp.vec3(0.0, 0.0, 0.2), _quat((0, 1, 0), 0.5 * np.pi))  # along x
    if case == "bodies":
        held = builder.add_body(xform=lower)
        builder.add_shape_capsule(held, radius=radius, half_height=half)
        builder.body_flags[held] = int(newton.BodyFlags.KINEMATIC)
    else:
        builder.add_shape_capsule(-1, xform=lower, radius=radius, half_height=half)
    top_radius = 0.04 if case == "sphere" else radius
    z = 0.2 + radius + top_radius + 2.0e-3
    turn = {"parallel": _quat((0, 1, 0), 0.5 * np.pi)}.get(case, _quat((1, 0, 0), 0.5 * np.pi))  # along x or y
    top = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, z), turn))
    if case == "sphere":
        builder.add_shape_sphere(top, radius=top_radius)
    else:
        builder.add_shape_capsule(top, radius=radius, half_height=half)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(contact_d_hat=_D_HAT))
    q_lower = np.array([*lower.p, *lower.q], np.float64)
    top_half = 0.0 if case == "sphere" else half
    distances = []

    def measure(body_q):
        below = _segment(body_q[held] if case == "bodies" else q_lower, wp.transform_identity(), half)
        distances.append(_segment_distance(_segment(body_q[top], wp.transform_identity(), top_half), below))

    _steps(model, solver, 50, each=measure)
    return np.array(distances), radius + top_radius


def test_rounded_shapes_keep_their_radii_apart(test, device):
    """Keep capsules and spheres in contact the sum of their radii apart, and rest them within ``d_hat`` of it.

    A capsule dropped across a static capsule and across a kinematic capsule body, one dropped along a parallel static
    capsule, and a sphere dropped onto a static capsule: after every step their centres are at least the sum of the
    radii apart, up to the rounding of Newton's float32 poses, and after 0.5 s less than that plus ``d_hat``.
    """
    for case in ("crossed", "bodies", "parallel", "sphere"):
        with test.subTest(case=case):
            distances, radii = _pair_distances(device, case)
            test.assertGreater(distances.min(), radii - 1.0e-6)
            test.assertLess(distances[-1], radii + _D_HAT)


def test_rods_in_contact_keep_their_radii_apart(test, device):
    """Drop a rod of ``add_rod`` across another lying on the ground: no two capsules come closer than their radii.

    Two rods of 12 capsules of radius 0.02 m and 0.05 m length, crossed at right angles, the upper 5 mm above the lower:
    after every step of 1 s every pair of capsules that the rods' filters let collide (other than neighbours on one rod)
    is at least 2 r apart and every capsule at least r above the ground, up to float32 rounding; the upper rod comes to
    rest across the lower one, within ``d_hat`` of 2 r of it. The upper rod drapes over the lower one onto the ground,
    so that the crossing carries a light load, which libuipc-warp's gap barrier holds near the edge of d_hat, at
    0.983 mm (a light load rests at a share of d_hat close to 1, whatever d_hat is); the rod rings on the crossing until
    about 0.65 s, lifting off it to 1.07 mm at 0.6 s, and rests from then on.
    """
    radius, n, length = 0.02, 12, 0.6
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    for start, direction, z in (
        ((-0.3, 0.0), (1.0, 0.0), radius + 1.0e-3),
        ((0.0, -0.3), (0.0, 1.0), 3 * radius + 6e-3),
    ):
        rod = newton.Rod.create_straight(
            start=wp.vec3(start[0], start[1], z), direction=wp.vec3(*direction, 0.0), length=length, segment_count=n,
            radius=radius,
        )  # fmt: skip
        builder.add_rod(rod=rod, bend_stiffness=1.0e-2)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(contact_d_hat=_D_HAT))
    half = float(model.shape_scale.numpy()[1, 1])
    shapes = [s for s in range(model.shape_count) if model.shape_type.numpy()[s] == newton.GeoType.CAPSULE]
    body = model.shape_body.numpy()
    xform = model.shape_transform.numpy()
    pairs = {tuple(sorted(p)) for p in model.shape_contact_pairs.numpy().tolist()}
    across = [(a, b) for a in shapes for b in shapes if a < b and (a, b) in pairs]
    test.assertGreater(len(across), n * n)  # every pair across the rods, and the rods' own pairs beyond neighbours
    closest, lowest = [], []

    def measure(body_q):
        ends = {
            s: _segment(body_q[body[s]], wp.transform(wp.vec3(*xform[s, :3]), wp.quat(*xform[s, 3:])), half)
            for s in shapes
        }
        closest.append(min(_segment_distance(ends[a], ends[b]) for a, b in across))
        lowest.append(min(float(e[:, 2].min()) for e in ends.values()))

    _steps(model, solver, 100, each=measure)
    test.assertGreater(min(closest), 2.0 * radius - 1.0e-6)
    test.assertLess(closest[-1], 2.0 * radius + _D_HAT)
    test.assertGreater(min(lowest), radius - 1.0e-6)


def test_contact_rows_of_rounded_shapes(test, device):
    """Write a sphere's rigid row with its point at the centre and its radius in its margin, as Newton's narrow phase
    writes a sphere's, and a particle's soft row on a capsule with its body point on the capsule's surface.

    A sphere of radius 0.05 m and margin 1 mm rests on the ground: its rows with the plane hold the sphere's centre as
    ``rigid_contact_point0`` (the body origin), ``margin0`` = 0.051 and ``offset0`` = ``margin0`` times the normal,
    which points down, toward the plane: ``point0 + offset0`` is the bottom of the sphere's margin. A particle resting on
    a static horizontal capsule of radius 0.03 m has its soft row's body point 0.03 m from the capsule's axis. Both start
    1.5 mm above what they rest on, outside d_hat.
    """
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    ball = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.05 + 0.001 + _START), wp.quat_identity()))
    builder.add_shape_sphere(ball, radius=0.05, cfg=newton.ModelBuilder.ShapeConfig(margin=0.001))
    capsule = builder.add_shape_capsule(
        -1, xform=wp.transform(wp.vec3(1.0, 0.0, 0.5), _quat((0, 1, 0), 0.5 * np.pi)), radius=0.03, half_height=0.2
    )
    builder.add_particle((1.0, 0.0, 0.5 + 0.03 + 0.01 + _START), (0.0, 0.0, 0.0), mass=0.01, radius=0.01)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(contact_d_hat=_D_HAT))
    contacts = _native_contacts(solver, model)
    observables = solver.observables({_CONTACT_F}, contacts=contacts)
    s0, s1 = model.state(), model.state()
    for _ in range(20):
        solver.step(s0, s1, None, contacts, 0.01, observables=observables)
        s0, s1 = s1, s0
    shape0, shape1, forces = _rigid_rows(contacts, observables)
    rows = np.flatnonzero((shape0 == 1) | (shape1 == 1))
    test.assertGreater(len(rows), 0)
    for r in rows:
        side = 0 if shape0[r] == 1 else 1
        point = getattr(contacts, f"rigid_contact_point{side}").numpy()[r]
        margin = getattr(contacts, f"rigid_contact_margin{side}").numpy()[r]
        offset = getattr(contacts, f"rigid_contact_offset{side}").numpy()[r]
        normal = contacts.rigid_contact_normal.numpy()[r] * (1.0 if side == 0 else -1.0)
        np.testing.assert_allclose(point, 0.0, atol=1.0e-6)
        test.assertAlmostEqual(float(margin), 0.051, delta=1.0e-7)
        np.testing.assert_allclose(offset, margin * normal, atol=1.0e-6)
        np.testing.assert_allclose(normal, [0.0, 0.0, -1.0], atol=1.0e-3)
    test.assertGreater(float(forces[rows, 2].sum() * (1.0 if shape0[rows[0]] == 1 else -1.0)), 0.0)
    n = min(int(contacts.soft_contact_count.numpy()[0]), contacts.soft_contact_max)
    soft = np.flatnonzero(contacts.soft_contact_shape.numpy()[:n] == capsule)
    test.assertGreater(len(soft), 0)
    for r in soft:
        p = contacts.soft_contact_body_pos.numpy()[r]  # a static shape: in the world
        axis_distance = float(np.hypot(p[1], p[2] - 0.5))
        test.assertAlmostEqual(axis_distance, 0.03, delta=1.0e-5)
        test.assertGreater(float(contacts.soft_contact_normal.numpy()[r][2]), 0.99)


def _ball_on_slope(device, rounded):
    """A ball of radius 0.05 m set ``_START`` above a slope of 20 degrees with friction 0.5, after 0.5 s: (distance
    moved down the slope, speed down the slope, angular speed about the axis across the slope)."""
    builder = newton.ModelBuilder()
    builder.default_shape_cfg.mu = 0.5
    turn = _quat((0, 1, 0), np.radians(20.0))
    # its top face through the origin
    builder.add_shape_box(
        -1, xform=wp.transform(wp.quat_rotate(turn, wp.vec3(0.0, 0.0, -0.5)), turn), hx=2.0, hy=0.5, hz=0.5
    )
    up = np.array(wp.quat_rotate(turn, wp.vec3(0.0, 0.0, 1.0)), np.float64)
    down = np.array(wp.quat_rotate(turn, wp.vec3(1.0, 0.0, 0.0)), np.float64)  # (cos, 0, -sin): downhill
    start = up * (0.05 + _START)
    ball = builder.add_body(xform=wp.transform(wp.vec3(*start), wp.quat_identity()))
    builder.add_shape_sphere(ball, radius=0.05)
    model = builder.finalize(device=device)
    state = _steps(
        model,
        newton.solvers.SolverUIPC(
            model, newton.solvers.SolverUIPC.Config(contact_d_hat=_D_HAT, body_rounded_shapes=rounded)
        ),
        50,
    )
    q, qd = state.body_q.numpy()[ball].astype(np.float64), state.body_qd.numpy()[ball].astype(np.float64)
    return float((q[:3] - start) @ down), float(qd[:3] @ down), float(qd[3:] @ np.cross(up, down))


def test_ball_rolls(test, device):
    """Roll a ball down a slope without slipping, as its triangulation does.

    Friction measures the slip of the point of the ball that touches the slope and acts there (libuipc-warp's friction
    of affine-body primitives with a thickness), so it turns the ball. With friction 0.5 on 20 degrees, above
    2/7 tan(20 degrees), a ball rolls without slipping at 5/7 g sin(20 degrees): 0.306 m in 0.5 s of implicit Euler's
    steps of 0.01 s (measured: 0.305 m), its angular speed its speed over its radius (measured: 1.009 of it). Before,
    its friction acted at its centre, held it and did not turn it (it crept 1.7 mm). The triangulated ball
    (``body_rounded_shapes="mesh"``), whose friction acts at its vertices on the surface, rolls 4.5% less, 0.292 m, its
    facets knocking on the slope.
    """
    rolling = 5.0 / 7.0 * 9.81 * np.sin(np.radians(20.0)) * 0.01**2 * 50 * 51 / 2.0  # implicit Euler from rest
    moved, speed, spin = _ball_on_slope(device, "exact")
    test.assertAlmostEqual(moved / rolling, 1.0, delta=0.03)
    test.assertAlmostEqual(spin * 0.05 / speed, 1.0, delta=0.02)
    mesh = _ball_on_slope(device, "mesh")
    test.assertTrue(0.9 < mesh[0] / moved < 1.0, (mesh[0], moved))


def test_wheel_drives_its_body(test, device):
    """Drive a chassis by a sphere wheel turned by its joint.

    The chassis slides along x on a prismatic joint to the world, without contact of its own; the wheel, a sphere of
    radius 0.05 m on a revolute joint about y, is driven at 10 rad/s (``target_qd``, ``target_kd``) and rests on the
    ground with friction 0.8. The joints hold the wheel at its height, 0.5 mm above the ground, inside d_hat on purpose:
    the barrier, compressed from the start, is what presses the wheel on the ground, and the solver warns of that start.
    Friction at the wheel's contact point turns its spin into the chassis' motion: after 1 s the chassis moves at the
    rolling speed, 0.5 m/s (measured: 0.499 m/s; with friction at the wheel's centre the chassis did not move).
    """
    builder = newton.ModelBuilder()
    builder.default_shape_cfg.mu = 0.8
    builder.add_ground_plane()
    r, z = 0.05, 0.05 + 0.5e-3
    chassis = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity()), mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01)
    )
    wheel = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity()))
    builder.add_shape_sphere(wheel, radius=r)
    slider = builder.add_joint_prismatic(
        -1, chassis, axis=wp.vec3(1.0, 0.0, 0.0), parent_xform=wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity())
    )
    axle = builder.add_joint_revolute(chassis, wheel, axis=wp.vec3(0.0, 1.0, 0.0), target_qd=10.0, target_kd=5.0)
    builder.add_articulation([slider, axle])
    model = builder.finalize(device=device)
    with test.assertWarnsRegex(newton.NewtonWarning, r"start 0\.000[45]\d* m apart .*inside the d_hat of 0\.001 m"):
        solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(contact_d_hat=_D_HAT))
    s0, s1 = model.state(), model.state()
    newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
    control = model.control()
    for _ in range(100):
        solver.step(s0, s1, control, None, 0.01)
        s0, s1 = s1, s0
    speed = float(s0.body_qd.numpy()[chassis, 0])
    test.assertAlmostEqual(speed / (10.0 * r), 1.0, delta=0.05)


def _twisted_cable(test, device, rounded):
    """A cable of 10 capsules (radius 0.02 m, 0.1 m each) lying on the ground along x, its first segment kinematic
    and turned about x at 2 rad/s for 1 s: (sideways displacement of every segment along y, turn of the last segment
    about x [rad]: its rotation's angle times the x part of its axis). The cable lies 0.5 mm above the ground, inside
    the d_hat of 1 mm, so that friction holds it from the first step: the solver warns of that start."""
    builder = newton.ModelBuilder()
    builder.default_shape_cfg.mu = 0.5
    builder.add_ground_plane()
    straight = newton.Rod.create_straight(
        start=wp.vec3(0.0, 0.0, 0.02 + 0.5e-3),
        direction=wp.vec3(1.0, 0.0, 0.0),
        length=1.0,
        segment_count=10,
        radius=0.02,
    )
    bodies, _ = builder.add_rod(rod=straight, bend_stiffness=1.0, twist_stiffness=1.0)
    builder.body_flags[bodies[0]] = int(newton.BodyFlags.KINEMATIC)
    model = builder.finalize(device=device)
    with test.assertWarnsRegex(newton.NewtonWarning, r"start 0\.000[45]\d* m apart .*inside the d_hat of 0\.001 m"):
        solver = newton.solvers.SolverUIPC(
            model, newton.solvers.SolverUIPC.Config(contact_d_hat=_D_HAT, body_rounded_shapes=rounded)
        )
    q0 = model.body_q.numpy().copy()
    s0, s1 = model.state(), model.state()
    for k in range(100):
        q = s0.body_q.numpy()
        turn = wp.mul(_quat((1, 0, 0), 2.0 * 0.01 * (k + 1)), wp.quat(*q0[bodies[0], 3:]))
        q[bodies[0], 3:] = [turn[0], turn[1], turn[2], turn[3]]
        s0.body_q.assign(q)
        qd = s0.body_qd.numpy()
        qd[bodies[0]] = [0.0, 0.0, 0.0, 2.0, 0.0, 0.0]
        s0.body_qd.assign(qd)
        solver.step(s0, s1, None, None, 0.01)
        s0, s1 = s1, s0
    q = s0.body_q.numpy().astype(np.float64)
    last = bodies[-1]
    rel = wp.mul(wp.quat(*q[last, 3:]), wp.quat_inverse(wp.quat(*q0[last, 3:])))
    axis = np.array([rel[0], rel[1], rel[2]], np.float64)
    angle = 2.0 * np.arctan2(np.linalg.norm(axis), rel[3])
    return q[bodies, 1] - q0[bodies, 1], float(angle * axis[0] / np.linalg.norm(axis))  # its turn about x


def test_twisted_cable_rolls(test, device):
    """Twist a cable lying on the ground at one end: its segments roll off sideways, as its triangulation's do.

    The first of 10 capsules is turned about the cable's axis at 2 rad/s for 1 s. Friction at the segments' contact
    points resists their turn and rolls them along the ground: the far half of the cable moves 39 mm sideways, and its
    last segment turns 1.96 rad, the rest of the end's turn held back by the ground. The triangulated cable
    (``body_rounded_shapes="mesh"``) moves 38 mm and its last segment turns 1.93 rad. With friction at the segments' centre
    lines the ground held nothing back: the whole cable turned with its end, its last segment by 2.02 rad, and did not
    move sideways.
    """
    side, turn = _twisted_cable(test, device, "exact")
    mesh_side, mesh_turn = _twisted_cable(test, device, "mesh")
    test.assertGreater(-side[-1], 0.03)
    test.assertLess(abs(side[-1] - mesh_side[-1]), 0.003)
    test.assertLess(turn, 1.98)
    test.assertLess(abs(turn - mesh_turn), 0.05)


def test_bdf2_ball_on_a_mesh_vertex_gains_no_energy(test, device):
    """Bounce a ball of 1 kg and radius 0.1 m dropped from 1 m onto a flat height field under BDF2 at 0.002 s no higher
    than it started, above a vertex of the field's triangles, above the middle of an edge and inside a triangle.

    The exact sphere is a point with a contact thickness of 0.1 m. Above a vertex it meets every triangle and edge
    around the vertex at one distance, 13 pairs of the same point-point distance, above an edge's middle 3, inside a
    triangle 1. With libuipc's barrier, whose force grows with the thickness, by about (0.1 / (g + d_hat))^2 at a gap g,
    the 13 pairs stopped the ball within a step, and BDF2, whose steps do not keep energy on so stiff and nonlinear an
    impact, threw it back to 1.0685 m above the vertex (0.845 above the edge, 0.636 inside the triangle and on a plane);
    a one-dimensional model, solved to convergence and without any change of the pairs' distance types, does the same
    (13 pairs: 1.23 at 0.002 s, 0.52 at 0.0005 s). libuipc-warp's gap barrier, a function of the gap alone, is not made
    stiffer by the thickness: the ball rebounds to 0.49, 0.55 and 0.57 m.
    """
    from newton import Heightfield  # noqa: PLC0415

    for xy in ((0.0, 0.0), (0.5, 0.0), (0.25, 0.6)):
        builder = newton.ModelBuilder()
        data = np.full((9, 9), 0.5, dtype=np.float32)
        builder.add_shape_heightfield(
            heightfield=Heightfield(data=data, nrow=9, ncol=9, hx=4.0, hy=4.0, min_z=0.0, max_z=0.8)
        )
        ball = builder.add_body(xform=wp.transform((xy[0], xy[1], 1.0), wp.quat_identity()), mass=1.0)
        builder.add_shape_sphere(body=ball, radius=0.1)
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(integrator="bdf2"))
        s0, s1 = model.state(), model.state()
        z = []
        for _ in range(450):
            solver.step(s0, s1, None, None, 0.002)
            s0, s1 = s1, s0
            z.append(float(s0.body_q.numpy()[ball, 2]))
        z = np.array(z)
        lowest = int(np.argmin(z))
        test.assertLess(z[lowest], 0.12, xy)  # it reached the ground
        test.assertGreater(z[lowest:].max(), 0.3, xy)  # and bounced
        test.assertLess(z[lowest:].max(), 1.0, xy)  # no higher than it started


def test_start_inside_names_the_bodies(test, device):
    """Move a sphere that starts inside a capsule out of it, naming the two bodies, not a particle: the ball, the
    lighter, takes most of the move."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    capsule = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()), label="capsule")
    builder.add_shape_capsule(capsule, radius=0.05, half_height=0.2)
    ball = builder.add_body(xform=wp.transform(wp.vec3(0.08, 0.0, 1.1), wp.quat_identity()), label="ball")
    builder.add_shape_sphere(ball, radius=0.04)
    model = builder.finalize(device=device)
    with test.assertWarnsRegex(
        newton.NewtonWarning, r"body 1 \('ball'\) started 0\.08 m from body 0 \('capsule'\), at or inside"
    ):
        solver = newton.solvers.SolverUIPC(model)
    shift = solver._start_shift[0]
    test.assertGreater(shift[1, 0], 0.009)
    test.assertLess(shift[0, 0], 0.0)
    test.assertGreater(shift[1, 0], 5.0 * abs(shift[0, 0]))


def test_list_limit_names_what_to_change(test, device):
    """Say in SolverUIPC's terms why a contact list would be longer than libuipc-warp holds (2^28 pairs).

    libuipc-warp refuses such a list when it builds an engine, with ``ContactListLimit``, whose message names its own
    capacity options, which SolverUIPC does not expose. SolverUIPC raises ``ValueError`` instead, with the list, its
    pairs and what makes it long in its own inputs (the shapes' triangles, ``body_shape_segments``, ``body_rounded_shapes``,
    ``contact_d_hat``), and for lists grown after an overflow also bodies that lose their shape (``body_stiffness``).
    """
    import uipc_warp  # noqa: PLC0415

    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    # the capsule's axis along z, its lower end 0.15 m above the ground: the start check passes
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.3), wp.quat_identity()))
    builder.add_shape_capsule(body, radius=0.05, half_height=0.1)
    model = builder.finalize(device=device)
    limit = uipc_warp.arrays.ContactListLimit("a stored PE list of 442368000 pairs", "PE", 442368000)
    with mock.patch.object(uipc_warp, "make_engine", side_effect=limit):
        with test.assertRaises(ValueError) as raised:
            newton.solvers.SolverUIPC(model)
    text = str(raised.exception)
    test.assertIs(raised.exception.__cause__, limit)
    test.assertTrue(text.startswith("SolverUIPC: the model's contact lists need 442368000 point-edge candidate pairs"))
    for name in ("268435456 (2^28)", "body_shape_segments", "body_rounded_shapes='exact'", "contact_d_hat"):
        test.assertIn(name, text)
    test.assertNotIn("body_stiffness", text)
    solver = newton.solvers.SolverUIPC(model)
    with mock.patch.object(solver._engine, "grow", side_effect=limit):
        with test.assertRaisesRegex(
            ValueError, "the lists grown after a step that overflowed would need .* body_stiffness=1e8"
        ) as grown:
            solver._regrow()
    test.assertIs(grown.exception.__cause__, limit)


devices = get_cuda_test_devices()


@requires("uipc_warp")
class TestSolverUIPCRoundedShapes(unittest.TestCase):
    pass


for name, func in (
    ("test_spheres_and_capsules_rest_at_their_radius", test_spheres_and_capsules_rest_at_their_radius),
    ("test_rounded_shapes_keep_their_radii_apart", test_rounded_shapes_keep_their_radii_apart),
    ("test_rods_in_contact_keep_their_radii_apart", test_rods_in_contact_keep_their_radii_apart),
    ("test_contact_rows_of_rounded_shapes", test_contact_rows_of_rounded_shapes),
    ("test_ball_rolls", test_ball_rolls),
    ("test_wheel_drives_its_body", test_wheel_drives_its_body),
    ("test_twisted_cable_rolls", test_twisted_cable_rolls),
    ("test_bdf2_ball_on_a_mesh_vertex_gains_no_energy", test_bdf2_ball_on_a_mesh_vertex_gains_no_energy),
    ("test_start_inside_names_the_bodies", test_start_inside_names_the_bodies),
    ("test_list_limit_names_what_to_change", test_list_limit_names_what_to_change),
):
    add_function_test(TestSolverUIPCRoundedShapes, name, func, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
