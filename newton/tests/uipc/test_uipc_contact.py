# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""SolverUIPC's contact: which pairs collide, with which friction and at which distance."""

import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton._src.utils.heightfield import HeightfieldData, get_triangle_shape_from_heightfield
from newton.tests.uipc._fixtures import _TIGHT, D_HAT, _implicit_euler_oscillator, _run, _scene_calls, _soft_cube
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, requires


def _engine_z(solver, body):
    """The float64 height of a body's origin in the solver (its translation pseudo-vertex)."""
    return float(solver._engine.positions()[solver._scene.layout().body_base[body], 2])


def _free_fall(model, body, k, dt=0.01, g=9.81):
    """Implicit Euler's height of a body's origin after k steps of free fall from rest, from the model's (float32)
    pose. Under ``_TIGHT`` a step ends once a Newton update moves no vertex by more than 1e-8 m (1e-6 m/s times the
    step of 0.01 s); a free fall's step is quadratic and ends far closer to its minimum, and the differences carry over
    to the later steps through the velocity: the tests hold 30 steps to 1e-6 m, where a contact would move a body by
    millimetres."""
    return float(model.body_q.numpy()[body, 2]) - g * dt * dt * k * (k + 1) / 2.0


def test_friction_of_each_pair(test, device):
    """Slide each body with the arithmetic mean of its pair's two friction coefficients.

    Two boxes of friction 0.1 and 0.3 and a particle (soft_contact_mu 0.2) slide over a ground of friction 0.5 under
    gravity tilted to tan 0.8: each accelerates with g_t - mu g_n, mu the arithmetic mean of the pair's two coefficients
    (0.3, 0.4 and 0.35), and a box of friction 1.3 (pair 0.9) sticks.
    """
    g, tan_theta, dt = 9.81, 0.8, 0.01
    th = np.arctan(tan_theta)
    g_t, g_n = g * np.sin(th), g * np.cos(th)
    builder = newton.ModelBuilder()
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
    boxes = []
    for k, mu in enumerate((0.1, 0.3, 1.3)):  # side by side across the slope
        b = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.5 * k, 0.052), wp.quat_identity()))
        builder.add_shape_box(b, hx=0.05, hy=0.05, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(mu=mu))
        boxes.append(b)
    particle = builder.add_particle(wp.vec3(0.0, 2.0, 0.004), wp.vec3(0.0, 0.0, 0.0), 1.0e-3, radius=0.002)
    model = builder.finalize(device=device)
    model.soft_contact_mu = 0.2
    model.set_gravity((g_t, 0.0, -g_n))
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(contact_d_hat=1.0e-3, **_TIGHT))
    s0, s1 = model.state(), model.state()
    v_box, v_particle = [], []
    for _ in range(80):
        solver.step(s0, s1, None, None, dt)
        s0, s1 = s1, s0
        v_box.append(s0.body_qd.numpy()[boxes, 0].astype(np.float64))
        v_particle.append(float(s0.particle_qd.numpy()[particle, 0]))
    # the steps after the bodies land, from their velocities (float32: about 1e-7 m/s)
    a_box = (v_box[79] - v_box[19]) / (60 * dt)
    a_particle = (v_particle[79] - v_particle[19]) / (60 * dt)
    np.testing.assert_allclose(a_box[:2], [g_t - 0.3 * g_n, g_t - 0.4 * g_n], rtol=1e-4)
    test.assertAlmostEqual(a_particle / (g_t - 0.35 * g_n), 1.0, delta=1e-5)
    test.assertLess(abs(v_box[79][2]), 0.01)  # the friction's smoothing velocity, eps_velocity


def test_rest_heights_follow_radius_and_margin(test, device):
    """Rest particles, boxes and cloth at their contact thickness above their supports, within d_hat.

    Contact thickness: a free particle of radius r comes to rest between r plus the ground's margin (0.003) and that
    plus d_hat above the ground, and one of radius 0.02 on a kinematic particle of radius 0.01 between 0.03 and 0.03 +
    d_hat above it. A box of margin 0.002 rests between the sum of its margin and the ground's and that plus d_hat above
    the ground, and between the sum of its margin and the static box's (0.004) and that plus d_hat above a static box
    beside it. A cloth of particle radius 0.2 rests between the ground's margin and that plus d_hat above the ground, its
    thickness (the solver's, 0) being independent of the radius.
    """
    d_hat, dt = 1.0e-3, 0.01
    builder = newton.ModelBuilder()
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(margin=0.003))
    builder.add_shape_box(-1, xform=wp.transform(wp.vec3(1.0, 0.0, 0.05), wp.quat_identity()), hx=0.1, hy=0.1, hz=0.05,
                          cfg=newton.ModelBuilder.ShapeConfig(margin=0.004))  # fmt: skip
    on_ground = builder.add_particle(wp.vec3(0.0, 0.0, 0.015), wp.vec3(0.0, 0.0, 0.0), 1.0e-3, radius=0.01)
    below = builder.add_particle(wp.vec3(0.0, 0.5, 0.2), wp.vec3(0.0, 0.0, 0.0), 0.0, radius=0.01)  # kinematic
    above = builder.add_particle(wp.vec3(0.0, 0.5, 0.235), wp.vec3(0.0, 0.0, 0.0), 1.0e-3, radius=0.02)
    margin = newton.ModelBuilder.ShapeConfig(margin=0.002)
    boxes = []
    for x, z in ((0.5, 0.06), (1.0, 0.16)):  # 1 cm above the surfaces of the ground and the static box
        boxes.append(builder.add_body(xform=wp.transform(wp.vec3(x, 0.0, z), wp.quat_identity())))
        builder.add_shape_box(boxes[-1], hx=0.05, hy=0.05, hz=0.05, cfg=margin)
    n = builder.particle_count
    builder.add_cloth_grid(
        pos=wp.vec3(-1.2, -0.1, 0.005),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0, 0.0, 0.0),
        dim_x=4,
        dim_y=4,
        cell_x=0.05,
        cell_y=0.05,
        mass=1.0e-3,
        tri_ke=1.0e3,
        tri_ka=1.0e3,
        tri_kd=0.0,
        particle_radius=0.2,
    )
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(contact_d_hat=d_hat))
    s0, s1 = model.state(), model.state()
    for _ in range(100):
        solver.step(s0, s1, None, None, dt)
        s0, s1 = s1, s0
    q = s0.particle_q.numpy().astype(np.float64)
    z = s0.body_q.numpy()[:, 2].astype(np.float64) - 0.05  # the boxes' bottoms
    for name, value, low in (
        ("particle on the ground", q[on_ground, 2], 0.01 + 0.003),
        ("particle on a particle", np.linalg.norm(q[above] - q[below]), 0.03),
        ("box on the ground", z[0], 0.002 + 0.003),
        ("box on a box", z[1] - 0.1, 0.002 + 0.004),
        ("cloth on the ground", q[n:, 2].min(), 0.003),
    ):
        with test.subTest(name=name):
            test.assertGreater(value, low)
            test.assertLess(value, low + d_hat)


def test_springs_oscillate_as_implicit_euler(test, device):
    """Oscillate particles joined by springs as the implicit-Euler oscillator, frame by frame.

    Without gravity, two free particles of mass m are joined by a spring of stiffness k along x, started 1 cm short of
    its rest length, and a free particle is joined to a kinematic one, 1 cm beyond it. The stretch of each follows the
    implicit-Euler oscillator of omega^2 = 2 k / m and k / m frame by frame, and the free pair's centre stays put.
    """
    m, k, L0, dt, steps = 0.01, 4.0, 0.1, 0.01, 60  # a period and a half of the pair: 2 pi / omega = 0.22 s
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    for x in (0.0, L0 - 0.01):
        builder.add_particle(wp.vec3(x, 0.0, 1.0), wp.vec3(0.0, 0.0, 0.0), m, radius=0.001)
    builder.add_particle(wp.vec3(0.0, 1.0, 1.0), wp.vec3(0.0, 0.0, 0.0), 0.0, radius=0.001)  # kinematic
    builder.add_particle(wp.vec3(L0 + 0.01, 1.0, 1.0), wp.vec3(0.0, 0.0, 0.0), m, radius=0.001)
    for spring, i in enumerate((0, 2)):
        builder.add_spring(i, i + 1, k, 0.0, 0.0)
        builder.spring_rest_length[spring] = L0  # add_spring took the distance at the start
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**_TIGHT))
    rest = model.spring_rest_length.numpy().astype(np.float64)  # float32, as the positions
    x0 = solver._engine.positions()[:4, 0]
    stretch = {first: x0[first + 1] - x0[first] - rest[spring] for spring, first in enumerate((0, 2))}
    expected = {
        0: _implicit_euler_oscillator(stretch[0], np.sqrt(2.0 * k / m), dt, steps),
        2: _implicit_euler_oscillator(stretch[2], np.sqrt(k / m), dt, steps),
    }
    s0, s1 = model.state(), model.state()
    measured = {first: [] for first in expected}
    for _ in range(steps):
        solver.step(s0, s1, None, None, dt)
        s0, s1 = s1, s0
        x = solver._engine.positions()[:4, 0]  # float64
        for spring, first in enumerate(expected):
            measured[first].append(x[first + 1] - x[first] - rest[spring])
        test.assertAlmostEqual(x[0] + x[1], x0[0] + x0[1], delta=1e-12)
    # along its line a spring's energy is quadratic, so each step ends far inside _TIGHT's 1e-8 m (1e-6 m/s times dt):
    # the stretches follow the recurrence to 1e-9 m
    for first, u in expected.items():
        np.testing.assert_allclose(measured[first], u, rtol=0.0, atol=1e-9)


def _box_on_ramp(builder, center, angle, mu, half=0.05, gap=0.002):
    """A box of friction ``mu`` resting ``gap`` above the top of a ramp tilted by ``angle`` about x whose top centre is
    ``center``; returns the body."""
    q = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), float(angle))
    up = np.array(wp.quat_rotate(q, wp.vec3(0.0, 0.0, 1.0)))
    b = builder.add_body(xform=wp.transform(wp.vec3(*(np.asarray(center) + (half + gap) * up)), q))
    builder.add_shape_box(b, hx=half, hy=half, hz=half, cfg=newton.ModelBuilder.ShapeConfig(mu=mu))
    return b


def test_ramp_sticks_and_slips(test, device):
    """Slide a box down a 20 degree ramp when its pair friction is below tan 20, and stick one above it.

    Boxes sit on a static ramp of 20 degrees (friction 0.3): one of friction 0.2 (pair 0.25, below tan 20 = 0.364)
    slides down with g (sin - 0.25 cos), one of friction 0.6 (pair 0.45) sticks.

    The sliding box moves away from the diagonal that splits the ramp's top face (along x = y in the ramp's frame). A
    box that crosses it meets edge-edge pairs besides its point-triangle pairs there, which change its acceleration over
    a few steps (by 2% to 4% over ten steps at this ``d_hat``).
    """
    g, angle, dt = 9.81, np.radians(20.0), 0.01
    q = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), float(angle))
    up = np.array(wp.quat_rotate(q, wp.vec3(0.0, 0.0, 1.0)))
    down = -np.array(wp.quat_rotate(q, wp.vec3(0.0, 1.0, 0.0)))  # down the slope
    builder = newton.ModelBuilder()
    ramp_center = np.array([0.0, 0.0, 0.5])
    builder.add_shape_box(
        -1,
        xform=wp.transform(wp.vec3(*ramp_center), q),
        hx=0.5,
        hy=0.5,
        hz=0.05,
        cfg=newton.ModelBuilder.ShapeConfig(mu=0.3),
    )
    top = ramp_center + 0.05 * up
    slides = _box_on_ramp(builder, top + np.array([0.2, 0.0, 0.0]), angle, 0.2)
    sticks = _box_on_ramp(builder, top + np.array([-0.2, 0.0, 0.0]), angle, 0.6)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(contact_d_hat=1.0e-3, **_TIGHT))
    s0, s1 = model.state(), model.state()
    v = []
    for _ in range(60):
        solver.step(s0, s1, None, None, dt)
        s0, s1 = s1, s0
        v.append(s0.body_qd.numpy()[[slides, sticks], :3].astype(np.float64) @ down)
    a = (v[59][0] - v[19][0]) / (40 * dt)
    test.assertAlmostEqual(a / (g * (np.sin(angle) - 0.25 * np.cos(angle))), 1.0, delta=2e-4)
    test.assertLess(abs(v[59][1]), 0.01)


def test_excluded_pairs_never_collide(test, device):
    """Let a box fall through a table as in free fall when Newton's rules exclude the pair.

    A box over a static table falls through it as in free fall, without a contact candidate in any step, where Newton's
    rules exclude the pair: collision groups 2 and 3, one negative group (-1 and -1), or a filter pair. In groups 2 and
    2, or -1 and -2, the box comes to rest on the table.
    """
    dt, half, table_top = 0.01, 0.05, 0.1
    z0 = table_top + half + 0.002
    for box_group, table_group, filtered, falls in (
        (2, 3, False, True),
        (-1, -1, False, True),
        (1, 1, True, True),
        (2, 2, False, False),
        (-1, -2, False, False),
    ):
        with test.subTest(box_group=box_group, table_group=table_group, filtered=filtered):
            builder = newton.ModelBuilder()
            table = builder.add_shape_box(
                -1,
                xform=wp.transform(wp.vec3(0.0, 0.0, 0.5 * table_top), wp.quat_identity()),
                hx=0.3,
                hy=0.3,
                hz=0.5 * table_top,
                cfg=newton.ModelBuilder.ShapeConfig(collision_group=table_group),
            )
            body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, z0), wp.quat_identity()))
            box = builder.add_shape_box(
                body, hx=half, hy=half, hz=half, cfg=newton.ModelBuilder.ShapeConfig(collision_group=box_group)
            )
            if filtered:
                builder.add_shape_collision_filter_pair(table, box)
            model = builder.finalize(device=device)
            test.assertEqual(model.shape_contact_pair_count, 0 if falls else 1)
            solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(contact_d_hat=1.0e-3, **_TIGHT))
            s0, s1 = model.state(), model.state()
            candidates = 0
            for k in range(1, 31):
                solver.step(s0, s1, None, None, dt)
                s0, s1 = s1, s0
                candidates += solver._engine.frame_stats()["contact_candidates"]
                if falls:
                    test.assertAlmostEqual(_engine_z(solver, body), _free_fall(model, body, k), delta=1e-6)
            if falls:
                test.assertEqual(candidates, 0)
            else:
                test.assertGreater(candidates, 0)
                z = float(s0.body_q.numpy()[body, 2])
                test.assertGreater(z, table_top + half)
                test.assertLess(z, table_top + half + 1.0e-3)


def test_any_pair_array(test, device):
    """Collide the pairs that a pair array assigned to the model lists, whatever Newton's rules say.

    Box A (collision group 2) 2 cm over box B (group 3), which starts 2 mm over the ground plane: Newton's rules keep A
    and B apart, and A falls through B onto the ground. With the pairs (A, B) and (B, ground) assigned, A comes to rest
    on B; with (A, ground) alone, B falls through the ground as in free fall and A through B onto the ground.
    """
    dt, half = 0.01, 0.05
    for listed, a_on_b in (("rules", False), ("A-B B-ground", True), ("A-ground", False)):
        with test.subTest(listed=listed):
            builder = newton.ModelBuilder()
            # the ground in a negative group, which meets every group (a ground plane's own group, 1, meets neither box)
            ground = builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(collision_group=-1))
            shapes, bodies = [], []
            for z, group in ((3.0 * half + 0.022, 2), (half + 0.002, 3)):
                body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity()))
                cfg = newton.ModelBuilder.ShapeConfig(collision_group=group)
                shapes.append(builder.add_shape_box(body, hx=half, hy=half, hz=half, cfg=cfg))
                bodies.append(body)
            model = builder.finalize(device=device)
            (a, b), (body_a, body_b) = shapes, bodies
            if listed != "rules":
                pairs = [(a, b), (b, ground)] if listed == "A-B B-ground" else [(a, ground)]
                model.shape_contact_pairs = wp.array(pairs, dtype=wp.vec2i, device=device)
            solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(contact_d_hat=1.0e-3, **_TIGHT))
            s0, s1 = model.state(), model.state()
            for k in range(1, 41):
                solver.step(s0, s1, None, None, dt)
                s0, s1 = s1, s0
                if listed == "A-ground":
                    test.assertAlmostEqual(_engine_z(solver, body_b), _free_fall(model, body_b, k), delta=1e-6)
            za = float(s0.body_q.numpy()[body_a, 2])
            if a_on_b:  # on B, which rests on the ground
                test.assertGreater(za, 3.0 * half)
                test.assertLess(za, 3.0 * half + 2.0e-3)
            else:  # through B, on the ground
                test.assertGreater(za, half)
                test.assertLess(za, half + 1.0e-3)


def test_particle_only_shapes(test, device):
    """Collide shapes with ``has_shape_collision=False`` with particles only.

    Such a shape keeps COLLIDE_PARTICLES. A static box of that kind holds a particle on its top and lets a box fall
    through it as in free fall. Two such boxes on bodies, which start inside each other, fall freely through each other
    and through the ground, whether the model has particles or not (without particles they are not even triangulated).
    """
    dt = 0.01
    particle_only = newton.ModelBuilder.ShapeConfig(has_shape_collision=False)
    builder = newton.ModelBuilder()
    builder.add_shape_box(-1, xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()), hx=0.5, hy=0.5, hz=0.05,
                          cfg=particle_only)  # fmt: skip
    particle = builder.add_particle(wp.vec3(-0.25, 0.0, 0.104), wp.vec3(0.0, 0.0, 0.0), 1.0e-3, radius=0.002)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.25, 0.0, 0.152), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(contact_d_hat=1.0e-3, **_TIGHT))
    s0, s1 = model.state(), model.state()
    for k in range(1, 31):
        solver.step(s0, s1, None, None, dt)
        s0, s1 = s1, s0
        test.assertAlmostEqual(_engine_z(solver, body), _free_fall(model, body, k), delta=1e-6)
    z = float(s0.particle_q.numpy()[particle, 2])
    test.assertGreater(z, 0.1)
    test.assertLess(z, 0.1 + 1.0e-3 + 0.002)

    for with_particle in (False, True):
        with test.subTest(with_particle=with_particle):
            builder = newton.ModelBuilder()
            bodies = []
            for _ in range(2):
                bodies.append(builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.15), wp.quat_identity())))
                builder.add_shape_box(bodies[-1], hx=0.1, hy=0.1, hz=0.1, cfg=particle_only)
            builder.add_ground_plane()
            if with_particle:
                builder.add_particle(wp.vec3(1.0, 0.0, 2.0), wp.vec3(0.0, 0.0, 0.0), 1.0, radius=0.01)
            model = builder.finalize(device=device)
            solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**_TIGHT))
            s0, s1 = model.state(), model.state()
            for k in range(1, 21):
                solver.step(s0, s1, None, None, dt)
                s0, s1 = s1, s0
                for b in bodies:  # 5.6 cm below the ground at the end
                    test.assertAlmostEqual(_engine_z(solver, b), _free_fall(model, b, k), delta=1e-6)


def test_inactive_particles_do_not_collide(test, device):
    """Let a box fall through an inactive particle and rest on an active kinematic one.

    A box falls onto a particle: through it as in free fall when the particle is not ACTIVE (Newton gives an inactive
    particle no contact), onto it when the particle is active and kinematic (zero mass).
    """
    dt, z0 = 0.01, 0.054
    for active in (False, True):
        with test.subTest(active=active):
            builder = newton.ModelBuilder()
            flags = int(newton.ParticleFlags.ACTIVE) if active else 0
            builder.add_particle(wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 0.0), 0.0, radius=0.001, flags=flags)
            body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, z0), wp.quat_identity()))
            builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
            model = builder.finalize(device=device)
            solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(contact_d_hat=1.0e-3, **_TIGHT))
            s0, s1 = model.state(), model.state()
            for k in range(1, 21):
                solver.step(s0, s1, None, None, dt)
                s0, s1 = s1, s0
                if not active:
                    test.assertAlmostEqual(_engine_z(solver, body), _free_fall(model, body, k), delta=1e-6)
            if active:
                test.assertGreater(float(s0.body_q.numpy()[body, 2]), 0.05)  # held above the particle


def test_particle_contact_follows_the_particle_grid(test, device):
    """Collide particles with each other only while the model has its particle grid.

    Two free particles of radius 2 cm closing at 2 m/s without gravity stop apart, as Newton's particle solvers collide
    particles while the model has its particle grid. With Model.particle_grid set to None, Newton's switch of particle
    contact, they pass through each other, whether it is set so at construction or after notify_model_changed with
    MODEL_PROPERTIES.
    """

    def two_particles():
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_particle(wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0, 0.0, 1.0), mass=1.0, radius=0.02)
        builder.add_particle(wp.vec3(0.0, 0.0, 1.1), wp.vec3(0.0, 0.0, -1.0), mass=1.0, radius=0.02)
        return builder.finalize(device=device)

    def heights(model, solver):
        return _run(model, solver, 20)[-1, :, 2]  # after 0.2 s

    model = two_particles()
    test.assertIsNotNone(model.particle_grid)
    z = heights(model, newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(contact_d_hat=0.005)))
    test.assertGreater(z[1] - z[0], 0.04)  # held apart by their radii
    model.particle_grid = None
    np.testing.assert_allclose(
        heights(model, newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(contact_d_hat=0.005))),
        [1.2, 0.9],
        atol=1e-6,
    )
    model = two_particles()
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(contact_d_hat=0.005))
    model.particle_grid = None
    solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)
    np.testing.assert_allclose(heights(model, solver), [1.2, 0.9], atol=1e-6)


def test_warns_of_unread_contact_coefficients(test, device):
    """Warn once at construction of the contact coefficients the solver does not read.

    The warning names the non-zero coefficients that a colliding shape or the particles set to other than Newton's
    defaults: restitution, a static friction above a dynamic one of 0 (a static friction above a dynamic one above 0 is
    read, test_static_friction_holds_a_box_on_a_slope), and torsional and rolling friction, each named with its first
    shape. Newton's defaults (which MJCF's default friction "1 0.005 0.0001" holds) and explicit zeros (which already
    match SolverUIPC's physics) draw no warning.
    """

    def model(cfg=None, mjcf=False, particle_restitution=0.0):
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        if mjcf:
            builder.add_mjcf(
                '<mujoco><worldbody><body pos="0 0 1"><freejoint/><geom type="box" size="0.1 0.1 0.1"/></body>'
                "</worldbody></mujoco>"
            )
        else:
            body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()))
            builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
        builder.add_particle(wp.vec3(1.0, 0.0, 1.0), wp.vec3(0.0, 0.0, 0.0), 1.0, radius=0.01)
        model = builder.finalize(device=device)
        model.soft_contact_restitution = particle_restitution
        return model

    Shape = newton.ModelBuilder.ShapeConfig
    for kwargs in (
        {},
        {"mjcf": True},
        {"cfg": Shape(mu=0.5, mu_static=0.8)},
        {"cfg": Shape(restitution=0.0, mu_torsional=0.0, mu_rolling=0.0)},
        {"cfg": Shape(mu=0.0, mu_static=0.0, mu_torsional=0.0, mu_rolling=0.0)},
    ):
        m = model(**kwargs)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            newton.solvers.SolverUIPC(m)
    for kwargs, named in (
        ({"cfg": Shape(restitution=0.5)}, "shape_material_restitution 0.5 of shape 1"),
        ({"cfg": Shape(mu=0.0, mu_static=0.8)}, "shape_material_mu_static 0.8 of shape 1"),
        ({"cfg": Shape(mu_torsional=0.5, mu_rolling=0.0)}, "shape_material_mu_torsional 0.5 of shape 1"),
        (
            {"cfg": Shape(mu_torsional=0.01, mu_rolling=0.002)},
            "shape_material_mu_torsional 0.01 of shape 1, shape_material_mu_rolling 0.002 of shape 1",
        ),
        ({"particle_restitution": 0.3}, "soft_contact_restitution 0.3"),
    ):
        with test.subTest(named):
            m = model(**kwargs)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                newton.solvers.SolverUIPC(m)
            messages = [str(w.message) for w in caught if issubclass(w.category, newton.NewtonWarning)]
            test.assertEqual(len(messages), 1, messages)
            test.assertIn(f"SolverUIPC does not read {named}: its contact has no restitution", messages[0])


def test_static_friction_holds_a_box_on_a_slope(test, device):
    """Hold a box on a slope steeper than its kinetic friction and below its static friction, and slide it at the
    kinetic friction past the static one (``shape_material_mu_static``, libuipc-warp's static and kinetic friction).

    A 0.2 m box with friction 0.4 and static friction 0.6, box and ground alike, settles on the ground for 0.3 s; then
    gravity is tilted by the slope: at a slope of 0.5 it creeps at less than 1 mm/s, where with one coefficient 0.4 it
    slides at g (sin - 0.4 cos); at 0.7 it slides at g (sin - 0.4 cos) within 1%. (Dropped onto the slope it would land
    sliding, and the kinetic friction 0.4 does not stop it on a slope of 0.5.)
    """

    def slide(tan_theta, mu_static):
        cfg = newton.ModelBuilder.ShapeConfig(mu=0.4, mu_static=mu_static)
        builder = newton.ModelBuilder()
        builder.add_ground_plane(cfg=cfg)
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1 + 0.0111), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverUIPC(
            model, newton.solvers.SolverUIPC.Config(contact_friction_epsilon=1e-3, **_TIGHT)
        )
        s0, s1 = model.state(), model.state()
        for _ in range(30):  # settled on the ground, at rest
            solver.step(s0, s1, None, None, 0.01)
            s0, s1 = s1, s0
        th = np.arctan(tan_theta)
        model.set_gravity((9.81 * np.sin(th), 0.0, -9.81 * np.cos(th)))
        solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)
        x = []
        for _ in range(150):
            solver.step(s0, s1, None, None, 0.01)
            s0, s1 = s1, s0
            x.append(float(s0.body_q.numpy()[body, 0]))
        x = np.array(x)
        return x, 9.81 * (np.sin(th) - 0.4 * np.cos(th))

    x, _ = slide(0.5, 0.6)
    test.assertLess(abs(x[-1] - x[-51]) / 0.5, 1e-3)  # creeps
    for tan_theta, mu_static in ((0.5, None), (0.7, 0.6)):
        x, a_ref = slide(tan_theta, mu_static)
        a = np.diff(x[60:], 2).mean() / 0.01**2
        test.assertAlmostEqual(a / a_ref, 1.0, delta=0.01, msg=(tan_theta, mu_static))


@wp.kernel
def _newton_heightfield_triangles(
    fields: wp.array[HeightfieldData],
    elevations: wp.array[wp.float32],
    xform: wp.transform,
    out: wp.array2d[wp.vec3],
):
    """The world vertices of triangle ``tid`` of a height field, as Newton's narrow phase takes them."""
    t = wp.tid()
    shape, v0 = get_triangle_shape_from_heightfield(fields[0], elevations, xform, t)
    q = wp.transform_get_rotation(xform)
    out[t, 0] = v0
    out[t, 1] = v0 + wp.quat_rotate(q, shape.scale)
    out[t, 2] = v0 + wp.quat_rotate(q, shape.auxiliary)


def test_heightfield_triangles_and_rest(test, device):
    """Collide with a height field as the triangle mesh Newton's narrow phase uses, and rest spheres on it.

    The height field's triangles in the solver are those of get_triangle_shape_from_heightfield, in the field's scaled
    and moved frame. Spheres dropped on its two plateaus (heights 0 and 0.2 of a scaled field, moved up by 0.1) rest
    there, within d_hat of touching. A triangulated sphere lands on the vertex at its pole and may tip onto a face,
    which moves it by up to one facet, the radius times 2 pi / 24, and lowers its centre by up to twice the sagitta of
    a facet, 1.4 mm (the third does, by 2.1 cm, at the default tolerances as in a run solved to 1e-6 m/s; libuipc's
    0.05 m/s left it on its pole).
    """
    d_hat, radius = 1.0e-3, 0.08
    data = np.zeros((9, 9), np.float32)
    data[:, 4] = 0.5
    data[:, 5:] = 1.0
    field = newton.Heightfield(data=data, nrow=9, ncol=9, hx=0.5, hy=0.5, min_z=0.0, max_z=0.1)
    xform = wp.transform(wp.vec3(0.3, 0.0, 0.1), wp.quat_identity())
    builder = newton.ModelBuilder()
    builder.add_shape_heightfield(xform=xform, heightfield=field, scale=(2.0, 2.0, 2.0))
    # the plateaus: x below -0.25 and above 0.25 in the field's frame, at 0 and 0.2 there
    spots = [(-0.6, -0.5, 0.0), (-0.6, 0.5, 0.0), (0.6, 0.0, 0.2)]
    bodies = []
    for x, y, top in spots:
        bodies.append(
            builder.add_body(xform=wp.transform(wp.vec3(0.3 + x, y, 0.1 + top + radius + 0.005), wp.quat_identity()))
        )
        builder.add_shape_sphere(bodies[-1], radius=radius)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(contact_d_hat=d_hat))

    expected = wp.empty((2 * 8 * 8, 3), dtype=wp.vec3, device=device)
    wp.launch(
        _newton_heightfield_triangles,
        len(expected),
        inputs=[model.heightfield_data, model.heightfield_elevations, xform],
        outputs=[expected],
        device=device,
    )
    layout = solver._scene.layout()
    first, end = layout.obstacle_offsets[0], layout.obstacle_offsets[1]
    tris = np.asarray(solver._engine.surface["triangles"])
    tris = tris[(tris >= first).all(axis=1) & (tris < end).all(axis=1)]
    x = solver._engine.positions()

    def rows(t):  # the triangles' vertices in order, sorted by triangle
        t = np.asarray(t, np.float64).reshape(-1, 9)
        return t[np.lexsort(t.T[::-1])]

    np.testing.assert_allclose(rows(x[tris]), rows(expected.numpy()), rtol=0.0, atol=1e-6)

    s0, s1 = model.state(), model.state()
    for _ in range(60):
        solver.step(s0, s1, None, None, 0.01)
        s0, s1 = s1, s0
    q = s0.body_q.numpy()
    facet = radius * 2.0 * np.pi / 24
    sagitta = radius * (1.0 - np.cos(np.pi / 24))
    for b, (x, y, top) in zip(bodies, spots, strict=True):
        test.assertLess(np.linalg.norm(q[b, :2] - [0.3 + x, y]), facet)
        test.assertGreater(q[b, 2], 0.1 + top + radius - 2.0 * sagitta)
        test.assertLess(q[b, 2], 0.1 + top + radius + d_hat)


def _sheet(builder, x, tris, rows=None, rest=None, mass=0.01, tri_k=1.0e3, edge_ke=30.0):
    """Particles at ``x`` with the triangles ``tris`` and, given, the bending edge ``rows`` (o0, o1, v1, v2) with their
    rest angles (None: Newton measures them at ``x``), without damping."""
    n = len(x)
    builder.add_particles([wp.vec3(*p) for p in x], [wp.vec3(0.0, 0.0, 0.0)] * n, [mass] * n, radius=[0.001] * n)
    t = np.asarray(tris)
    builder.add_triangles(
        t[:, 0], t[:, 1], t[:, 2], tri_ke=[tri_k] * len(t), tri_ka=[tri_k] * len(t), tri_kd=[0.0] * len(t)
    )
    if rows is not None:
        r = np.asarray(rows)
        builder.add_edges(
            r[:, 0], r[:, 1], r[:, 2], r[:, 3], rest=rest, edge_ke=[edge_ke] * len(r), edge_kd=[0.0] * len(r)
        )


def _newton_angles(model, x):
    """Newton's angle of every bending edge row at the positions ``x``, as it measures rest angles."""
    from newton._src.geometry.rest_shape import _dihedral_angles  # noqa: PLC0415

    e = model.edge_indices.numpy().reshape(-1, 4)
    x = np.asarray(x, np.float64)
    return _dihedral_angles(x[e[:, 0]], x[e[:, 1]], x[e[:, 2]], x[e[:, 3]], x[e[:, 2]], x[e[:, 3]])


def _shell_inputs(model, **options):
    """The cloth SolverUIPC gives the engine for ``model``: the arguments of its one call of libuipc-warp's
    ``ArrayScene.add_shell``."""
    import uipc_warp.arrays  # noqa: PLC0415

    with _scene_calls(uipc_warp.arrays.ArrayScene.add_shell) as calls:
        newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**options))
    [shell] = calls
    return shell


def test_rest_shapes_from_tri_poses_and_edge_rest_angle(test, device):
    """Take Newton's rest shapes from tri_poses and edge_rest_angle.

    The scenes run without gravity. A flat hinge whose edge_rest_angle is 0.6 folds until Newton's angle of its row is
    0.6, and the same with the row given in another order (o0's triangle running v2 -> v1) and the rest angle that order
    measures (-0.6). A triangle whose tri_poses are scaled by 1 / 1.2 grows until its edges are 1.2 times as long. A
    curved sheet gets the same rest angles from its builder's rows as from the rows given by hand in the other order.
    The hinge of a sheet whose second triangle is wound the other way, so that both run the edge the same way, folds
    as that of the sheet wound consistently: the solver winds each cloth consistently. A Moebius strip, which has no
    consistent winding, is refused with its hinges, and taken without them.
    """
    dt, flat = 0.01, np.array([[0.5, -1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0]])
    tris = [[0, 1, 2], [3, 2, 1]]  # (0, 1, 2) runs the edge 1 -> 2, (3, 2, 1) runs it 2 -> 1
    folded = {}
    for row, rest in (((0, 3, 1, 2), 0.6), ((3, 0, 1, 2), -0.6), ((0, 3, 2, 1), -0.6)):
        with test.subTest(row=row):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            _sheet(builder, flat, tris, [row], [rest])
            model = builder.finalize(device=device)
            solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**_TIGHT))
            s0, s1 = model.state(), model.state()
            for _ in range(200):
                solver.step(s0, s1, None, None, dt)
                s0, s1 = s1, s0
            test.assertAlmostEqual(float(_newton_angles(model, s0.particle_q.numpy())[0]), rest, delta=1e-4)
            folded[row] = s0.particle_q.numpy()
    for x in folded.values():
        np.testing.assert_allclose(x, folded[(0, 3, 1, 2)], atol=1e-5)

    x = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.03, 0.08, 0.0]])
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    _sheet(builder, x, [[0, 1, 2]])
    model = builder.finalize(device=device)
    model.tri_poses.assign(model.tri_poses.numpy() / 1.2)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(cloth_strain_rate=0.0, **_TIGHT))
    s0, s1 = model.state(), model.state()
    for _ in range(200):
        solver.step(s0, s1, None, None, dt)
        s0, s1 = s1, s0
    y = s0.particle_q.numpy().astype(np.float64)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        test.assertAlmostEqual(np.linalg.norm(y[b] - y[a]) / np.linalg.norm(x[b] - x[a]), 1.2, delta=1.2e-5)

    # a 3 x 3 sheet bent around a cylinder; the same rows by hand with their opposite vertices swapped
    u, v = np.meshgrid(np.linspace(0.0, 0.3, 4), np.linspace(0.0, 0.3, 4), indexing="ij")
    curved = np.stack([0.5 * np.sin(u / 0.5), v, 0.5 * (1.0 - np.cos(u / 0.5))], axis=-1).reshape(-1, 3)
    quads = [(4 * i + j, 4 * i + j + 4, 4 * i + j + 5, 4 * i + j + 1) for i in range(3) for j in range(3)]
    sheet = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_cloth_mesh(
        pos=wp.vec3(0.0, 0.0, 0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(0.0, 0.0, 0.0),
        vertices=[wp.vec3(*p) for p in curved],
        indices=[i for t in sheet for i in t],
        density=0.1,
        tri_ke=1.0e3,
        tri_ka=1.0e3,
        tri_kd=0.0,
        edge_ke=1.0,
        edge_kd=0.0,
    )
    given = builder.finalize(device=device)
    rows = given.edge_indices.numpy().reshape(-1, 4)
    rows = rows[(rows[:, 0] >= 0) & (rows[:, 1] >= 0)][:, [1, 0, 2, 3]]
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    _sheet(builder, curved, sheet, rows, edge_ke=1.0)
    by_hand = builder.finalize(device=device)
    hinges = []
    for model in (given, by_hand):
        # explicit hinges (o0, v1, v2, o1) and Newton's edge_rest_angle are passed directly to add_shell
        shell = _shell_inputs(model)
        st = np.asarray(shell["hinges"])
        angles = np.asarray(shell["rest_angles"])
        # canonicalize each hinge by its sorted edge and opposite pair to compare given vs opposite-swapped rows
        edges = np.sort(st[:, 1:3], axis=1)
        order = np.lexsort(edges.T[::-1])
        hinges.append((edges[order], st[order], angles[order]))
    (edges, st_given, angles), (edges_by_hand, st_hand, angles_by_hand) = hinges
    np.testing.assert_array_equal(edges_by_hand, edges)
    test.assertEqual(len(edges), len(rows))
    test.assertGreater(np.abs(angles).max(), 0.1)  # the edges along the cylinder's axis are folded (0.2 rad)
    # swapping (o0, o1) reverses the hinge orientation and flips the sign of edge_rest_angle
    np.testing.assert_array_equal(st_hand[:, [3, 1, 2, 0]], st_given)
    np.testing.assert_allclose(angles_by_hand, -angles, rtol=0.0, atol=1e-6)

    # the second triangle wound the other way: (0, 1, 2) and (3, 1, 2) both run the edge 1 -> 2
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    _sheet(builder, flat, [[0, 1, 2], [3, 1, 2]], [(0, 3, 1, 2)], [0.6])
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**_TIGHT))
    s0, s1 = model.state(), model.state()
    for _ in range(200):
        solver.step(s0, s1, None, None, dt)
        s0, s1 = s1, s0
    np.testing.assert_allclose(s0.particle_q.numpy(), folded[(0, 3, 1, 2)], atol=1e-5)
    # and with rest shapes of tri_poses that are not the start's: both sheets grow alike, by 1.2
    grown = []
    for sheet in ([[0, 1, 2], [3, 2, 1]], [[0, 1, 2], [3, 1, 2]]):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        _sheet(builder, flat, sheet, [(0, 3, 1, 2)])
        model = builder.finalize(device=device)
        model.tri_poses.assign(model.tri_poses.numpy() / 1.2)
        solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(cloth_strain_rate=0.0, **_TIGHT))
        s0, s1 = model.state(), model.state()
        for _ in range(200):
            solver.step(s0, s1, None, None, dt)
            s0, s1 = s1, s0
        y = s0.particle_q.numpy().astype(np.float64)
        test.assertAlmostEqual(np.linalg.norm(y[3] - y[0]) / np.linalg.norm(flat[3] - flat[0]), 1.2, delta=1e-4)
        grown.append(y)
    np.testing.assert_allclose(grown[1], grown[0], atol=1e-5)

    # a Moebius strip of 12 quads, whose triangles no winding makes consistent
    count, ring = 12, []
    for k in range(count):
        a, t = 2.0 * np.pi * k / count, np.pi * k / count
        for w in (-0.1, 0.1):
            r = 0.5 + w * np.cos(t)
            ring.append([r * np.cos(a), r * np.sin(a), w * np.sin(t)])
    strip = []
    for k in range(count):
        a, b = 2 * k, 2 * k + 1
        c, d = (2 * k + 2, 2 * k + 3) if k + 1 < count else (1, 0)  # the last quad joins the first with a half turn
        strip += [[a, b, c], [b, d, c]]
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_cloth_mesh(
        pos=wp.vec3(0.0, 0.0, 0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(0.0, 0.0, 0.0),
        vertices=[wp.vec3(*p) for p in ring],
        indices=[i for t in strip for i in t],
        density=0.1,
        tri_ke=1.0e3,
        tri_ka=1.0e3,
        tri_kd=0.0,
        edge_ke=1.0,
        edge_kd=0.0,
    )
    # with explicit hinges, a non-orientable Moebius strip builds and steps cleanly with its hinges
    moebius = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(moebius, newton.solvers.SolverUIPC.Config(**_TIGHT))
    s0, s1 = moebius.state(), moebius.state()
    for _ in range(5):
        solver.step(s0, s1, None, None, dt)
        s0, s1 = s1, s0
    test.assertTrue(np.isfinite(s0.particle_q.numpy()).all())
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    _sheet(builder, np.asarray(ring), strip)
    newton.solvers.SolverUIPC(builder.finalize(device=device))


def _flat_sheet(device, rot=None):
    """A 6 x 6 cloth grid of 3 cm cells built at rest at 0.9 m: flat, and Newton measures its rest angles as 0."""
    builder = newton.ModelBuilder()
    builder.add_cloth_grid(
        pos=wp.vec3(-0.1, -0.1, 0.9),
        rot=wp.quat_identity() if rot is None else rot,
        vel=wp.vec3(0.0, 0.0, 0.0),
        dim_x=6,
        dim_y=6,
        cell_x=0.03,
        cell_y=0.03,
        mass=0.01,
        tri_ke=1.0e3,
        tri_ka=1.0e3,
        tri_kd=0.0,
        edge_ke=5.0e-3,
        edge_kd=0.0,
    )
    return builder.finalize(device=device)


def test_cloth_at_rest_starts_without_bending_force(test, device):
    """Start a flat cloth at rest with Newton's edge_rest_angle=0 directly, without bending force.

    With atan2 dihedral angles and explicit hinges, a flat hinge reads 0 to rounding, so passing Newton's
    edge_rest_angle=0 directly leaves a flat sheet without gravity completely flat (no out-of-plane force).
    """
    model = _flat_sheet(device)
    model.set_gravity((0.0, 0.0, 0.0))
    test.assertFalse(np.any(model.edge_rest_angle.numpy()))
    shell = _shell_inputs(model)
    test.assertGreater(len(shell["hinges"]), 0)
    test.assertFalse(np.any(shell["rest_angles"]))
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**_TIGHT))
    s0, s1 = model.state(), model.state()
    start = s0.particle_q.numpy().astype(np.float64).copy()
    for _ in range(5):
        solver.step(s0, s1, None, None, 0.01)
        s0, s1 = s1, s0
    np.testing.assert_allclose(solver._engine.positions()[: model.particle_count], start, rtol=0.0, atol=1e-12)


def test_cloth_at_rest_takes_its_rest_triangles_from_particle_q(test, device):
    """Take the rest triangles of a cloth built at rest from particle_q, not from the float32 tri_poses.

    Newton's builders compute a cloth triangle's rest shape in float64 from particle_q and keep its inverse in float32
    (tri_poses). For a cloth built at rest the solver gives the engine no rest edges, so that the engine takes the rest
    shapes of particle_q, as libuipc computes them from its rest geometry (libuipc-warp's
    tests/test_arrays_rest_shapes.py holds them to libuipc's, bit for bit), not those of the float32 tri_poses, which
    are off by their rounding, a strain the sheet would start with. A triangle whose tri_poses were changed keeps them;
    the others then take the rest edges of particle_q in float64.
    """
    from newton._src.solvers.uipc.scene import _triangle_rest_geometry  # noqa: PLC0415

    model = _flat_sheet(device, rot=wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.3))
    x = model.particle_q.numpy().astype(np.float64)
    tris = model.tri_indices.numpy().reshape(-1, 3)
    test.assertIsNone(_shell_inputs(model)["rest_edges"])
    edges, _ = _triangle_rest_geometry(x[tris[:, 1]] - x[tris[:, 0]], x[tris[:, 2]] - x[tris[:, 0]])
    poses = model.tri_poses.numpy()
    rounded = np.linalg.inv(poses.astype(np.float64))
    entries = edges != 0.0
    test.assertGreater(np.abs(rounded[entries] / edges[entries] - 1.0).max(), 1e-8)  # the float32 tri_poses are not it

    poses[0] /= 1.2
    model.tri_poses.assign(poses)
    rest = _shell_inputs(model)["rest_edges"]
    np.testing.assert_array_equal(rest[0], np.linalg.inv(poses[0].astype(np.float64)))
    np.testing.assert_array_equal(rest[1:], edges[1:])


def _libuipc_corridor(model, dt, d_hat):
    """libuipc's contact stiffness range of a model of particles over a plane through the origin, from the particles'
    positions and masses: libuipc-warp's stiffness policy (libuipc's, which its own tests hold to libuipc) of a scene
    laid out here, apart from the solver's, of the particles alone over that plane, in which every particle and the
    plane's point are libuipc's vertices and the plane has no mass."""
    import uipc_warp  # noqa: PLC0415
    import uipc_warp.arrays  # noqa: PLC0415

    scene = uipc_warp.arrays.ArrayScene(kappa_corridor=True)
    scene.add_vertices(model.particle_q.numpy(), mass=model.particle_mass.numpy())
    scene.add_half_plane((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    engine = scene.build(uipc_warp.SimConfig(dt=dt, d_hat=d_hat, kappa=None), device=model.device)
    _, _, lo, hi, _ = engine.contact_stiffness.resolve(dt)
    return lo, hi


def test_kappa_is_taken_as_given(test, device):
    """Take contact_kappa as given, at every step size and also outside libuipc's range.

    Every pair takes it, without a warning. A stiffness that is not finite and positive is refused when the config is
    built.
    """
    model = _soft_cube(device, height=0.05)
    lo = _libuipc_corridor(model, 0.01, D_HAT)[0]
    for kappa in (1.0e9, 0.1 * lo):
        solver = newton.solvers.SolverUIPC(
            model, newton.solvers.SolverUIPC.Config(contact_d_hat=D_HAT, contact_kappa=kappa)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _run(model, solver, 3)
        for dt in (0.01, 1.0 / 600.0):
            test.assertEqual(solver.contact_stiffness(dt).tolist(), [kappa])
        tabular = solver._scene.engine_inputs(solver._config, "cpu")["contact_tabular"]  # what the engine is given
        np.testing.assert_array_equal(solver._config.kappa if tabular is None else tabular["kappa"], kappa)
    for kappa in (0.0, -1.0e9, float("nan"), float("inf")):
        with test.assertRaisesRegex(ValueError, "contact_kappa must be None or finite and positive"):
            newton.solvers.SolverUIPC.Config(contact_kappa=kappa)


def test_adaptive_kappa_is_libuipcs(test, device):
    """Take the lower bound of libuipc's stiffness range for contact_kappa=None.

    contact_kappa=None takes the lower bound of libuipc's range for the model and the step, which scales with 1/dt^2,
    without a warning.
    """
    model = _soft_cube(device, height=0.05)
    for dt in (0.01, 1.0 / 600.0):
        lo, _ = _libuipc_corridor(model, dt, D_HAT)
        solver = newton.solvers.SolverUIPC(
            model, newton.solvers.SolverUIPC.Config(contact_d_hat=D_HAT, contact_kappa=None)
        )
        default = solver.contact_stiffness(dt)
        test.assertEqual(default.shape, (1,))
        test.assertAlmostEqual(default[0] / lo, 1.0, places=12)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _run(model, solver, 2)


def test_adaptive_kappa_follows_dt_in_captured_steps(test, device):
    """Give every pair the stiffness of its step's dt in captured steps under contact_kappa=None.

    Steps captured at two step sizes, replayed in turn and between eager steps of a third, each run with their own
    stiffness, as eager steps of those sizes do (to rounding: the solver adds with float atomics). That a graph captured
    at a dt writes the engine's table of that dt is libuipc-warp's (its tests/test_arrays_contact_stiffness.py,
    test_graphs_of_different_dt).
    """
    tight = {"newton_velocity_tolerance": 1e-7, "pcg_tolerance": 1e-12, "newton_semi_implicit": False}
    model = _soft_cube(device, height=0.012)
    captured, eager = (
        newton.solvers.SolverUIPC(
            model,
            newton.solvers.SolverUIPC.Config(contact_d_hat=D_HAT, contact_kappa=None, **tight),
        )
        for _ in range(2)
    )
    states = {solver: (model.state(), model.state()) for solver in (captured, eager)}
    graphs = {}
    for dt in (0.01, 0.005):
        s0, s1 = model.state(), model.state()
        with wp.ScopedCapture(device=device) as cap:
            captured.step(s0, s1, None, None, dt)
        graphs[dt] = (cap.graph, s0, s1)
    for k, dt in enumerate((0.01, 0.005, 0.02, 0.01, 0.02, 0.005, 0.01)):
        for solver in (captured, eager):
            a, b = states[solver]
            if solver is captured and dt in graphs:
                graph, g0, g1 = graphs[dt]
                g0.assign(a)
                wp.capture_launch(graph)
                b.assign(g1)
            else:
                solver.step(a, b, None, None, dt)
            states[solver] = (b, a)
        np.testing.assert_allclose(
            states[captured][0].particle_q.numpy(),
            states[eager][0].particle_q.numpy(),
            rtol=0.0,
            atol=1e-6,
            err_msg=f"step {k}, dt {dt}",
        )
    test.assertLess(states[eager][0].particle_q.numpy()[:, 2].min(), D_HAT)  # the cube reached the ground


@requires("uipc_warp")
class TestSolverUIPCContact(unittest.TestCase):
    """Which pairs collide, with which friction and at which distance."""


devices = get_cuda_test_devices()
for name, func in (
    ("test_friction_of_each_pair", test_friction_of_each_pair),
    ("test_ramp_sticks_and_slips", test_ramp_sticks_and_slips),
    ("test_excluded_pairs_never_collide", test_excluded_pairs_never_collide),
    ("test_any_pair_array", test_any_pair_array),
    ("test_particle_only_shapes", test_particle_only_shapes),
    ("test_inactive_particles_do_not_collide", test_inactive_particles_do_not_collide),
    ("test_warns_of_unread_contact_coefficients", test_warns_of_unread_contact_coefficients),
    ("test_static_friction_holds_a_box_on_a_slope", test_static_friction_holds_a_box_on_a_slope),
    ("test_particle_contact_follows_the_particle_grid", test_particle_contact_follows_the_particle_grid),
    ("test_rest_heights_follow_radius_and_margin", test_rest_heights_follow_radius_and_margin),
    ("test_springs_oscillate_as_implicit_euler", test_springs_oscillate_as_implicit_euler),
    ("test_heightfield_triangles_and_rest", test_heightfield_triangles_and_rest),
    ("test_kappa_is_taken_as_given", test_kappa_is_taken_as_given),
    ("test_adaptive_kappa_is_libuipcs", test_adaptive_kappa_is_libuipcs),
    ("test_adaptive_kappa_follows_dt_in_captured_steps", test_adaptive_kappa_follows_dt_in_captured_steps),
    ("test_rest_shapes_from_tri_poses_and_edge_rest_angle", test_rest_shapes_from_tri_poses_and_edge_rest_angle),
    ("test_cloth_at_rest_starts_without_bending_force", test_cloth_at_rest_starts_without_bending_force),
    (
        "test_cloth_at_rest_takes_its_rest_triangles_from_particle_q",
        test_cloth_at_rest_takes_its_rest_triangles_from_particle_q,
    ),
):
    add_function_test(TestSolverUIPCContact, name, func, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
