# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Scenes of every kind of content SolverUIPC takes: soft bodies, cloth, rigid bodies and their contact."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.tests.uipc._fixtures import _TINY_LISTS, D_HAT, _box_body, _cloth, _run, _soft_cube
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, requires


def test_drop_on_ground(test, device):
    """Drop a soft cube onto the ground and rest it inside d_hat with every vertex above the plane.

    The cube is dropped from 5 cm onto the ground plane. The barrier keeps every vertex above the plane, the cube comes
    to rest inside the activation distance d_hat, and the last step converges.
    """
    model = _soft_cube(device)
    solver = newton.solvers.SolverUIPC(model)
    traj = _run(model, solver, 80)
    test.assertTrue(np.isfinite(traj).all())
    min_z = traj[:, :, 2].min(axis=1)
    test.assertGreater(min_z.min(), 0.0)  # the barrier keeps every vertex above the plane
    test.assertLess(min_z[-1], 0.01)  # and it settles inside the activation distance
    test.assertLess(np.abs(traj[-1] - traj[-2]).max(), 1e-5)
    stats = solver.frame_stats()
    test.assertEqual(
        set(stats), {"newton_iterations", "pcg_iterations", "line_search_trials", "converged", "new_body_states"}
    )
    test.assertEqual(stats["new_body_states"], 0)  # a soft cube: no body
    test.assertTrue(stats["converged"])


def test_free_fall_matches_implicit_euler(test, device):
    """Match implicit Euler's heights for a soft cube in free fall, to 1e-5 m over ten steps.

    A soft cube falling freely, without contact, follows implicit Euler's heights ``z_0 - g dt^2 k (k + 1) / 2`` to 1e-5
    m (the float32 output) over ten steps.
    """
    model = _soft_cube(device, height=1.0, ground=False)
    solver = newton.solvers.SolverUIPC(
        model, newton.solvers.SolverUIPC.Config(newton_velocity_tolerance=1e-5, pcg_tolerance=1e-12)
    )
    x0 = model.particle_q.numpy().astype(np.float64)
    traj = _run(model, solver, 10)
    k = np.arange(1, 11)
    expected = x0[None, :, 2] - 9.81 * 0.01**2 * (k * (k + 1) / 2.0)[:, None]
    np.testing.assert_allclose(traj[:, :, 2], expected, atol=1e-5)  # float32 output


def _strap(hx, hz, width, nu, nv):
    """A closed strap of ``nu`` x ``nv`` vertices around a rectangle of half sizes ``hx`` (x) and ``hz`` (z), ``width``
    along y, as Newton's softbody_gift example ties around its blocks: (vertices, triangles)."""
    s = np.arange(nu) * 4.0 * (hx + hz) / nu
    a, b, c = 2.0 * hx, 2.0 * hx + 2.0 * hz, 4.0 * hx + 2.0 * hz
    x = np.select([s < a, s < b, s < c], [-hx + s, np.full(nu, hx), hx - (s - b)], -hx)
    z = np.select([s < a, s < b, s < c], [np.full(nu, -hz), -hz + (s - a), np.full(nu, hz)], hz - (s - c))
    y = (np.arange(nv) / (nv - 1) - 0.5) * width
    verts = np.stack([np.repeat(x, nv), np.tile(y, nu), np.repeat(z, nv)], axis=1)
    i, j = np.meshgrid(np.arange(nu), np.arange(nv - 1), indexing="ij")
    v00, v10 = i * nv + j, ((i + 1) % nu) * nv + j
    tris = np.stack([np.stack([v00, v10, v00 + 1], -1), np.stack([v10, v10 + 1, v00 + 1], -1)], 2).reshape(-1, 3)
    return verts, tris


def test_light_stiff_cloth_falls_with_gravity(test, device):
    """Keep a light, stiff cloth in free fall on implicit Euler's heights with the default settings.

    A strap of Newton's softbody_gift example, a closed loop of cloth of 0.02 kg/m^2 with a membrane of 1e5 N/m, falls
    freely for 60 steps of 1/600 s. Its motion as a whole barely shows in the PCG's preconditioned residual, and a step
    from rest moves it by g dt^2 = 27 um, less than the default Newton tolerance lets through, so the PCG's tolerance
    decides how far it falls: at libuipc's 1e-3 its mean height fell 7% of the fall behind (a level sheet, whose
    membrane barely resists its fall, much less). At the default it follows implicit Euler to 1e-3 of the fall.
    """
    builder = newton.ModelBuilder()
    verts, tris = _strap(1.01, 2.02, 0.6, 120, 6)
    builder.add_cloth_mesh(
        pos=wp.vec3(0.0, 0.0, 1.0), rot=wp.quat_identity(), scale=1.0, vel=wp.vec3(0.0, 0.0, 0.0),
        vertices=verts.tolist(), indices=tris.ravel().tolist(), density=0.02, tri_ke=1.0e5, tri_ka=1.0e5, tri_kd=0.0,
        edge_ke=1.0e-2, edge_kd=0.0,
    )  # fmt: skip
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model)
    mass = model.particle_mass.numpy().astype(np.float64)
    z0 = float(model.particle_q.numpy()[:, 2].astype(np.float64) @ mass / mass.sum())
    steps, dt = 60, 1.0 / 600.0
    traj = _run(model, solver, steps, dt=dt)
    fall = 9.81 * dt * dt * steps * (steps + 1) / 2.0
    z = float(traj[-1][:, 2].astype(np.float64) @ mass / mass.sum())
    test.assertLess(abs(z - (z0 - fall)), 1.0e-3 * fall)


def test_kinematic_particles_stay(test, device):
    """Keep particles of zero mass where they are, bit for bit, while the rest of the cube falls.

    The particles of zero mass are a soft cube's fixed left face.
    """
    model = _soft_cube(device, height=0.5, ground=False, fix_left=True)
    fixed = model.particle_mass.numpy() == 0.0
    test.assertTrue(fixed.any())
    solver = newton.solvers.SolverUIPC(model)
    x0 = model.particle_q.numpy()
    traj = _run(model, solver, 20)
    np.testing.assert_array_equal(traj[-1][fixed], x0[fixed])
    test.assertLess(traj[-1][~fixed, 2].min(), x0[~fixed, 2].min())


def test_soft_bodies_stack_without_intersection(test, device):
    """Stack a small soft cube on a larger one without intersection.

    A small soft cube falls onto a larger one on the ground: in no step does an edge cross a triangle or two surfaces
    touch, and the small cube comes to rest on top of the large one.
    """
    from uipc_warp.validation import SurfaceChecker  # noqa: PLC0415

    builder = newton.ModelBuilder()
    for z, n, cell in ((0.0005, 4, 0.05), (0.26, 2, 0.05)):
        builder.add_soft_grid(
            pos=wp.vec3(-0.5 * n * cell, -0.5 * n * cell, z),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0, 0.0, 0.0),
            dim_x=n,
            dim_y=n,
            dim_z=n,
            cell_x=cell,
            cell_y=cell,
            cell_z=cell,
            density=1000.0,
            k_mu=3.4e4,
            k_lambda=1.6e5,
            k_damp=0.0,
        )
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model)
    checker = SurfaceChecker.from_engine(solver._engine)
    s0, s1 = model.state(), model.state()
    hits = 0
    dmin = np.inf
    for _ in range(60):
        solver.step(s0, s1, None, None, 0.01)
        s0, s1 = s1, s0
        hits += checker.intersections(solver._engine.vm.x)
        dmin = min(dmin, checker.min_distance(solver._engine.vm.x))
    test.assertEqual(hits, 0)
    test.assertGreater(dmin, 0.0)
    z = s0.particle_q.numpy()[:, 2]
    n_lower = 5 * 5 * 5
    test.assertGreater(z[n_lower:].min(), 0.15)  # the upper box rests on the lower one
    test.assertLess(z[n_lower:].min(), 0.21 + 0.01)


def test_friction_on_tilted_gravity(test, device):
    """Stick a box below the friction angle and slide it with g (sin - mu cos) above it.

    The box rests on the ground under tilted gravity; mu is the mean of the ground's 0.5 and the particles'
    soft_contact_mu, 0.5.
    """
    g = 9.81
    for tan_theta, sticks in ((0.3, True), (0.8, False)):
        th = np.arctan(tan_theta)
        builder = newton.ModelBuilder()
        builder.add_soft_grid(
            pos=wp.vec3(-0.05, -0.05, 0.005),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0, 0.0, 0.0),
            dim_x=2,
            dim_y=2,
            dim_z=2,
            cell_x=0.05,
            cell_y=0.05,
            cell_z=0.05,
            density=1000.0,
            k_mu=3.8e5,
            k_lambda=5.8e5,
            k_damp=0.0,
        )
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
        model = builder.finalize(device=device)
        model.soft_contact_mu = 0.5
        model.set_gravity((g * np.sin(th), 0.0, -g * np.cos(th)))
        solver = newton.solvers.SolverUIPC(
            model, newton.solvers.SolverUIPC.Config(newton_velocity_tolerance=1e-4, newton_semi_implicit=False)
        )
        s0, s1 = model.state(), model.state()
        cx = []
        for _ in range(60):
            solver.step(s0, s1, None, None, 0.01)
            s0, s1 = s1, s0
            cx.append(s0.particle_q.numpy()[:, 0].astype(np.float64).mean())
        a = np.diff(np.array(cx[30:]), 2).mean() / 0.01**2
        if sticks:
            test.assertLess(abs(cx[-1] - cx[-2]) / 0.01, 0.01)
        else:
            test.assertAlmostEqual(a / (g * (np.sin(th) - 0.5 * np.cos(th))), 1.0, delta=0.01)


def test_graph_capture_matches_eager(test, device):
    """Match eager steps with a soft cube's steps replayed from a CUDA graph, to 1e-6 m.

    Steps of a soft cube dropping onto the ground, captured in a CUDA graph and replayed, follow eager steps to 1e-6 m
    over 21 steps. The solver adds with float atomics (SpMV, triplet reduction), as libuipc does, so converged tightly
    the captured and eager runs agree to rounding rather than bit for bit.
    """
    tight = {"newton_velocity_tolerance": 1e-7, "pcg_tolerance": 1e-12, "newton_semi_implicit": False}
    model = _soft_cube(device)
    eager = _run(model, newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**tight)), 21)
    model = _soft_cube(device)
    graph = _run(model, newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**tight)), 21, capture=True)
    np.testing.assert_allclose(graph, eager[::2], rtol=0.0, atol=1e-6)


def _run_checked(model, solver, frames, dt=0.01):
    """Steps with an edge-triangle intersection count and the minimum distance between bodies after each."""
    from uipc_warp.validation import SurfaceChecker  # noqa: PLC0415

    checker = SurfaceChecker.from_engine(solver._engine)
    s0, s1 = model.state(), model.state()
    hits, dmin = 0, np.inf
    for _ in range(frames):
        solver.step(s0, s1, None, None, dt)
        s0, s1 = s1, s0
        hits += checker.intersections(solver._engine.vm.x)
        dmin = min(dmin, checker.min_distance(solver._engine.vm.x))
    return s0, hits, dmin


def test_cloth_drapes_over_sphere(test, device):
    """Drape a cloth over a fixed sphere without intersection or contact list overflow.

    A cloth grid falls onto a fixed sphere above the ground: in no step does an edge cross a triangle or two surfaces
    touch, the cloth rests within d_hat of the sphere's surface (the sphere is its centre point with its radius as
    thickness, which meets the cloth's triangles) and no vertex is inside the sphere, its middle vertex rests on the
    sphere's top, within d_hat + 2 mm (it is up to 1.5 mm above the point of the cloth's triangles that touches), while
    the sheet hangs down around it, and no contact list overflows.
    """
    builder = newton.ModelBuilder()
    _cloth(builder, 20, 0.03, 0.40)
    center, radius = np.array([0.0, 0.0, 0.2]), 0.15
    builder.add_shape_sphere(-1, xform=wp.transform(wp.vec3(*center), wp.quat_identity()), radius=radius)
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model)
    state, hits, dmin = _run_checked(model, solver, 80)
    test.assertEqual(hits, 0)
    test.assertGreater(dmin, 0.0)
    from uipc_warp.validation import SurfaceChecker  # noqa: PLC0415

    # the distance of the sphere's centre to the cloth's triangles less the radius
    gap = SurfaceChecker.from_engine(solver._engine).min_gap(solver._engine.vm.x)
    test.assertGreater(gap.gap, 0.0)
    test.assertLess(gap.gap, D_HAT)
    q = state.particle_q.numpy()
    test.assertTrue(np.isfinite(q).all())
    test.assertGreater(np.linalg.norm(q - center, axis=1).min(), radius)
    mid = np.argmin(np.linalg.norm(model.particle_q.numpy()[:, :2], axis=1))
    test.assertGreater(q[mid, 2], center[2] + radius)  # the middle rests on the top of the sphere
    test.assertLess(q[mid, 2], center[2] + radius + D_HAT + 2e-3)
    test.assertLess(q[:, 2].min(), center[2])  # and the sheet hangs down around it
    test.assertFalse(solver._engine.frame_stats()["contact_overflow"])


def test_cloth_self_contact_folded_sheet(test, device):
    """Drop the top layer of a sheet folded over itself onto the bottom one without passing through it."""
    nx, ny, ds, r, z0 = 28, 10, 0.025, 0.03, 0.02
    builder = newton.ModelBuilder()
    builder.add_cloth_grid(
        pos=wp.vec3(0.0, 0.0, z0),  # the flat rest shape, apart from the ground as the solver requires
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0, 0.0, 0.0),
        dim_x=nx,
        dim_y=ny,
        cell_x=ds,
        cell_y=ds,
        mass=1.0e-3,
        tri_ke=1.0e3,
        tri_ka=1.0e3,
        tri_kd=0.0,
        edge_ke=1.0e-3,
        edge_kd=0.0,
    )
    # the sheet's friction with the ground 0.5 (the mean of this and soft_contact_mu): at the 0.75 of Newton's default
    # materials a fold of the top layer stays up 1 cm above the bottom one in about one run in ten
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model)  # flat rest shape

    # fold the sheet along x without stretching it: bottom layer, a half circle of radius r, top layer
    flat = model.particle_q.numpy().astype(np.float64)
    s = flat[:, 0]
    a = 0.5 * (nx * ds - np.pi * r)
    theta = np.clip((s - a) / r, 0.0, np.pi)
    x = np.where(s <= a, s, np.where(s >= a + np.pi * r, 2.0 * a + np.pi * r - s, a + r * np.sin(theta)))
    z = z0 + r - r * np.cos(theta)
    folded = np.stack([x, flat[:, 1], z], axis=1)
    from uipc_warp.validation import SurfaceChecker  # noqa: PLC0415

    checker = SurfaceChecker.from_engine(solver._engine)
    s0, s1 = model.state(), model.state()
    s0.particle_q.assign(folded.astype(np.float32))
    hits, pairs = 0, 0
    for _ in range(60):
        solver.step(s0, s1, None, None, 0.01)
        s0, s1 = s1, s0
        hits += checker.intersections(solver._engine.vm.x)
        pairs = max(pairs, solver._engine.frame_stats()["contact_candidates"])
    test.assertEqual(hits, 0)
    test.assertGreater(pairs, 0)  # the only surface is the sheet's: these are self-contact pairs
    # particles are numbered row by row along x; column i of the top layer lies over column nx - i
    q = s0.particle_q.numpy().reshape(ny + 1, nx + 1, 3)
    outer = np.flatnonzero(s.reshape(ny + 1, nx + 1)[0] > a + np.pi * r + 0.5 * a)  # outer half of the top layer
    gap = q[:, outer, 2] - q[:, nx - outer, 2]
    test.assertGreater(gap.min(), 0.0)  # still on top
    test.assertLess(gap.max(), D_HAT + 1e-3)  # and resting on the bottom layer (the fold started 2 r apart)


def test_rigid_box_free_fall_matches_implicit_euler(test, device):
    """Match implicit Euler's flight for a thrown rigid box whose centre of mass is off its origin.

    The box's shape, and with it the centre of mass, is off the body origin; the box is turned about z and thrown
    sideways. Over ten steps it moves by ``v_0 k dt - g dt^2 k (k + 1) / 2`` and its velocity is ``v_0 - g k dt``, to
    1e-5 (the float32 output), and it does not turn.
    """
    builder = newton.ModelBuilder()
    rot = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.5)
    b = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), rot))
    # off-centre shape: the centre of mass is not the body origin
    builder.add_shape_box(b, xform=wp.transform(wp.vec3(0.1, 0.0, 0.0), wp.quat_identity()), hx=0.1, hy=0.05, hz=0.08)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(
        model,
        newton.solvers.SolverUIPC.Config(
            newton_velocity_tolerance=1e-6, pcg_tolerance=1e-12, newton_semi_implicit=False
        ),
    )
    v0 = np.array([0.3, -0.2, 0.0])
    s0, s1 = model.state(), model.state()
    s0.body_qd.assign(np.array([[*v0, 0.0, 0.0, 0.0]], np.float32))
    q0 = model.body_q.numpy()[0].astype(np.float64)
    dt, g = 0.01, 9.81
    for k in range(1, 11):
        solver.step(s0, s1, None, None, dt)
        s0, s1 = s1, s0
        q, qd = s0.body_q.numpy()[0], s0.body_qd.numpy()[0]
        expected = q0[:3] + v0 * k * dt + np.array([0.0, 0.0, -g * dt * dt * k * (k + 1) / 2.0])
        np.testing.assert_allclose(q[:3], expected, atol=1e-5)  # float32 output
        test.assertAlmostEqual(abs(float(np.dot(q[3:], q0[3:]))), 1.0, delta=1e-6)  # no rotation
        np.testing.assert_allclose(qd[:3], v0 + np.array([0.0, 0.0, -g * k * dt]), atol=1e-5)
        np.testing.assert_allclose(qd[3:], 0.0, atol=1e-5)


def test_rigid_stack_rests_without_intersection(test, device):
    """Rest three stacked rigid boxes upright on each other without intersection.

    Three rigid boxes stacked with 4 mm gaps fall onto the ground and onto each other: in no step does an edge cross a
    triangle or two surfaces touch, and after 100 steps every box rests upright on the one below, the bottom one on the
    ground, within d_hat + 1 mm.
    """
    builder = newton.ModelBuilder()
    half, gap = 0.1, 0.004
    for i in range(3):
        _box_body(builder, (0.01 * i, 0.0, half + gap + i * (2.0 * half + gap)), (half, half, half))
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model)
    state, hits, dmin = _run_checked(model, solver, 100)
    test.assertEqual(hits, 0)
    test.assertGreater(dmin, 0.0)
    q, qd = state.body_q.numpy(), state.body_qd.numpy()
    test.assertTrue(np.isfinite(q).all())
    z = q[:, 2]
    test.assertGreater(z[0], half)  # the bottom box stands on the ground
    test.assertLess(z[0], half + D_HAT + 1e-3)
    np.testing.assert_array_less(2.0 * half, np.diff(z))  # each box on the one below, without overlap
    np.testing.assert_array_less(np.diff(z), 2.0 * half + D_HAT + 1e-3)
    np.testing.assert_allclose(np.abs(q[:, 6]), 1.0, atol=1e-4)  # upright
    test.assertLess(np.abs(qd).max(), 0.05)  # at rest


def test_cloth_on_rigid_box(test, device):
    """Rest a cloth on a rigid box standing on the ground without intersection.

    A cloth falls onto a rigid box standing on the ground: in no step does an edge cross a triangle or two surfaces
    touch, the box stays upright where it stood on the ground, and the cloth's middle rests on its top, within d_hat + 1
    mm, while the edges hang over the sides.
    """
    builder = newton.ModelBuilder()
    _cloth(builder, 12, 0.025, 0.25, mass=1.0e-3, tri_k=1.0e3, edge_ke=1.0e-3)
    _box_body(builder, (0.0, 0.0, 0.1005), (0.1, 0.1, 0.1))
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model)
    state, hits, dmin = _run_checked(model, solver, 60)
    test.assertEqual(hits, 0)
    test.assertGreater(dmin, 0.0)
    body = state.body_q.numpy()[0]
    np.testing.assert_allclose(body[:2], 0.0, atol=1e-3)  # the box stays where it stood
    test.assertGreater(body[2], 0.1)  # on the ground
    test.assertLess(body[2], 0.1 + D_HAT + 1e-3)
    test.assertAlmostEqual(abs(float(body[6])), 1.0, delta=1e-4)
    top = body[2] + 0.1
    q = state.particle_q.numpy()
    mid = np.argmin(np.linalg.norm(model.particle_q.numpy()[:, :2], axis=1))
    test.assertGreater(q[mid, 2], top)  # the middle rests on the box top
    test.assertLess(q[mid, 2], top + D_HAT + 1e-3)
    test.assertLess(q[:, 2].min(), top - 0.02)  # the edges hang over the sides


def test_kinematic_body_lifts_cloth(test, device):
    """Carry the cloth lying on a kinematic box that jumps to the poses written to ``state_in``.

    The box moves with ``kinematic_motion="jump"`` and follows those poses.
    """
    from uipc_warp.validation import SurfaceChecker  # noqa: PLC0415

    builder = newton.ModelBuilder()
    _cloth(builder, 6, 0.025, 0.2095, mass=1.0e-3, tri_k=1.0e3, edge_ke=1.0e-3)
    b = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()), is_kinematic=True)
    # friction 0.5 (the mean of this and soft_contact_mu): the solve does not sweep the box's 2 mm jumps, and the
    # cloth, which moves up 2 mm against the box in every step, crumples at the 0.75 of Newton's default materials
    builder.add_shape_box(b, hx=0.1, hy=0.1, hz=0.1, cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(kinematic_motion="jump"))
    checker = SurfaceChecker.from_engine(solver._engine)
    s0, s1 = model.state(), model.state()
    hits = 0
    for k in range(1, 41):
        q = s0.body_q.numpy()
        q[0, 2] = 0.1 + 0.002 * k  # lift 2 mm per step
        s0.body_q.assign(q)
        solver.step(s0, s1, None, None, 0.01)
        s0, s1 = s1, s0
        hits += checker.intersections(solver._engine.vm.x)
    test.assertEqual(hits, 0)
    np.testing.assert_allclose(s0.body_q.numpy()[0, :3], [0.0, 0.0, 0.18], atol=1e-6)
    top = 0.28
    z = s0.particle_q.numpy()[:, 2]
    test.assertGreater(z.min(), top)  # carried up with the box
    # undamped cloth kicked by 2 mm discrete jumps ripples ~4.7 mm under isotropic StableNH (quadratic BW eta=0 is
    # ~4.9 mm; the old 1 mm margin relied on libuipc's eta=100 strain limiting)
    test.assertLess(z.max(), top + D_HAT + 5e-3)


def test_graph_capture_matches_eager_cloth_and_rigid(test, device):
    """Match eager steps with CUDA graph replays of a cloth falling onto a rigid box, to 1e-6.

    As test_graph_capture_matches_eager, with a cloth falling onto a rigid box: the particles and the body of steps
    replayed from a CUDA graph follow eager steps to 1e-6 over 21 steps.
    """
    tight = {"newton_velocity_tolerance": 1e-6, "pcg_tolerance": 1e-12, "newton_semi_implicit": False}

    def scene():
        builder = newton.ModelBuilder()
        _cloth(builder, 8, 0.025, 0.24, mass=1.0e-3, tri_k=1.0e3, edge_ke=1.0e-3)
        _box_body(builder, (0.0, 0.0, 0.1005), (0.1, 0.1, 0.1))
        builder.add_ground_plane()
        return builder.finalize(device=device)

    model = scene()
    eager = _run(
        model,
        newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**tight)),
        21,
        field=("particle_q", "body_q"),
    )
    model = scene()
    graph = _run(
        model,
        newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**tight)),
        21,
        capture=True,
        field=("particle_q", "body_q"),
    )
    np.testing.assert_allclose(graph[0], eager[0][::2], rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(graph[1], eager[1][::2], rtol=0.0, atol=1e-6)


def test_body_stiffness_takes_a_turn_in_one_iteration(test, device):
    """Lower the default body stiffness for a body that turns, as far as its turn in the step needs, and only then.

    By default a body's orthogonality stiffness is libuipc's 1e8 Pa, lowered in a step of length dt to I_n / (4 V dt^2
    theta_b^2): theta = |w| dt is the body's turn in the step, w its angular velocity at the step's start plus dt I^-1
    tau of the torque of body_f and of its free joint's joint_f, I_n its moment of inertia about w, and theta_b = 4
    theta, at most 0.1 rad, the turn the first Newton iteration then takes in full. A 1 m cube that a torque turns by
    0.06 rad in one 0.1 s step (Newton's body-force test), a 10 cm cube spinning at 0.6 rad/s over six steps of 1/60 s
    and a 1 x 0.02 x 0.02 m bar spinning at 20 rad/s about its long axis over 60 steps of 1/60 s end where the converged
    solve does. That is a rigid body's motion: the rigid flight (here under implicit Euler) predicts the step on the
    rotations, and the velocity after a converged step carries the body's angular momentum, the torque's impulse
    included, so the cube reaches tau dt / I = 0.6 rad/s and a spin about a principal axis is kept. At libuipc's
    stiffness, given as body_stiffness, and libuipc's tolerances
    (0.05 m/s, 0.1 1/s and the semi-implicit exit), the line search cuts the turn short and the next directions pass the
    displacement test long before it is done (31% and 33% of the angular velocity, none for the bar). A body at rest
    keeps libuipc's stiffness at every dt; eager and captured steps of three sizes take the stiffness of their own dt
    and turn, and so does a step solved again on grown contact lists; a given body_stiffness is taken at every step.
    """
    libuipc = {"newton_velocity_tolerance": 0.05, "newton_transrate_tolerance": 0.1, "newton_semi_implicit": True}

    def body(half, rot=None, torque=0.0, spin=(0.0, 0.0, 0.0), **kwargs):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        _box_body(builder, (1.0, 2.0, 3.0), half, rot)
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**kwargs))
        s0, s1 = model.state(), model.state()
        s0.body_qd.assign(np.array([[0.0, 0.0, 0.0, *spin]], np.float32))
        for s in (s0, s1):
            s.body_f.assign(np.array([[0.0, 0.0, 0.0, 0.0, 0.0, torque]], np.float32))
        return model, solver, s0, s1

    def spin_after(half, dt, steps, axis=5, **kwargs):
        rot = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi * 0.5)
        model, solver, s0, s1 = body(half, rot, **kwargs)
        for _ in range(steps):
            solver.step(s0, s1, None, None, dt)
            s0, s1 = s1, s0
        return float(s0.body_qd.numpy()[0, axis]), model, solver

    # one 0.1 s step of 1000 N m on a 1 m cube: the rigid flight reaches a rigid body's 0.6 rad/s
    omega, model, solver = spin_after((0.5, 0.5, 0.5), 0.1, 1, torque=1000.0)
    inertia = float(model.body_inertia.numpy()[0][2, 2])
    turn = 1000.0 / inertia * 0.1 * 0.1
    test.assertAlmostEqual(turn, 0.06, places=5)
    test.assertAlmostEqual(omega, turn / 0.1, delta=1e-4)
    given, _, _ = spin_after((0.5, 0.5, 0.5), 0.1, 1, torque=1000.0, body_stiffness=1.0e8, **libuipc)
    test.assertLess(given, 0.5 * omega)
    # a 10 cm cube at 0.6 rad/s over six steps of 1/60 s: kept by the rigid flight
    omega, _, _ = spin_after((0.05, 0.05, 0.05), 1.0 / 60.0, 6, spin=(0.0, 0.0, 0.6))
    test.assertAlmostEqual(omega, 0.6, delta=1e-4)
    given, _, _ = spin_after((0.05, 0.05, 0.05), 1.0 / 60.0, 6, spin=(0.0, 0.0, 0.6), body_stiffness=1.0e8, **libuipc)
    test.assertLess(given, 0.5 * omega)
    # a bar spinning about its long axis, which takes the stiffness of its smallest moment of inertia
    omega, _, _ = spin_after((0.5, 0.01, 0.01), 1.0 / 60.0, 60, axis=3, spin=(20.0, 0.0, 0.0))
    test.assertGreater(omega, 0.98 * 20.0)
    given, _, _ = spin_after(
        (0.5, 0.01, 0.01), 1.0 / 60.0, 60, axis=3, spin=(20.0, 0.0, 0.0), body_stiffness=1.0e8, **libuipc
    )
    test.assertLess(given, 0.5 * omega)

    def stiffness(solver):
        ortho = solver._uipc_warp.arrays.orthogonality(solver._engine)
        return float(ortho.kappa.numpy()[list(ortho.bodies).index(0)])

    def expected(model, state, dt):
        # the stiffness of a step of dt from state: the turn of the angular velocity and the torque about its axis
        q = state.body_q.numpy()[0].astype(np.float64)
        R = np.array(wp.quat_to_matrix(wp.quat(*q[3:7])), np.float64).reshape(3, 3)
        inertia = R @ model.body_inertia.numpy()[0].astype(np.float64) @ R.T
        w = state.body_qd.numpy()[0, 3:].astype(np.float64)
        w = w + dt * np.linalg.solve(inertia, state.body_f.numpy()[0, 3:].astype(np.float64))
        theta_b = min(0.1, 4.0 * np.linalg.norm(w) * dt)
        moment = w @ inertia @ w / (w @ w)
        return min(1.0e8, moment / (4.0 * 0.3 * 0.2 * 0.1 * dt * dt * theta_b * theta_b))

    # a 0.3 x 0.2 x 0.1 m box turned off its axes, turning at 1 rad/s about no principal axis under a torque: eager
    # steps of 1/600 s and 1/60 s, and a captured step of 0.1 s replayed between them
    rot = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 1.0, 0.0)), 0.3)
    spin = tuple(np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0))
    model, solver, s0, s1 = body((0.15, 0.1, 0.05), rot, torque=0.5, spin=spin)
    solver.step(s0, s1, None, None, 0.1)
    with wp.ScopedCapture(device=device) as capture:
        solver.step(s1, s0, None, None, 0.1)
    seen = []
    for dt in (1.0 / 600.0, 0.1, 1.0 / 60.0, 0.1, 1.0 / 600.0):
        if dt == 0.1:
            want = expected(model, s1, dt)
            wp.capture_launch(capture.graph)
        else:
            want = expected(model, s0, dt)
            solver.step(s0, s1, None, None, dt)
        np.testing.assert_allclose(stiffness(solver), want, rtol=1e-4)
        seen.append(want)
    test.assertEqual(seen[0], 1.0e8)  # a turn of 2 mrad
    test.assertLess(seen[2], 1.0e7)  # 4 times 17 mrad, below 0.1 rad
    test.assertLess(seen[1], 1.0e5)  # 0.1 rad: the turn is above 25 mrad
    # in-place BODY_INERTIAL_PROPERTIES updates TurnStiffness without rebuilding the solve
    engine = solver._engine
    model.body_mass.assign(2.0 * model.body_mass.numpy())
    model.body_inv_mass.assign(0.5 * model.body_inv_mass.numpy())
    model.body_inertia.assign(2.0 * model.body_inertia.numpy())
    model.body_inv_inertia.assign(0.5 * model.body_inv_inertia.numpy())
    solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
    test.assertIs(solver._engine, engine)
    s0, s1 = model.state(), model.state()
    s0.body_qd.assign(np.array([[0.0, 0.0, 0.0, *spin]], np.float32))
    s0.body_f.assign(np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.5]], np.float32))
    want = expected(model, s0, 1.0 / 60.0)
    solver.step(s0, s1, None, None, 1.0 / 60.0)
    np.testing.assert_allclose(stiffness(solver), want, rtol=1e-4)
    # the turn of the torque of the free joint's joint_f: the torque about z of body_f, the body at rest
    model, solver, s0, s1 = body((0.15, 0.1, 0.05), rot, torque=0.5)
    solver.step(s0, s1, None, None, 0.1)
    by_body_f = stiffness(solver)
    model, solver, s0, s1 = body((0.15, 0.1, 0.05), rot)
    control = model.control()
    control.joint_f.assign(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.5], np.float32))
    solver.step(s0, s1, control, None, 0.1)
    test.assertLess(by_body_f, 1.0e8)
    test.assertAlmostEqual(stiffness(solver), by_body_f, delta=1e-5 * by_body_f)

    # a step solved again on grown contact lists takes the stiffness of its start: a spinning cube 0.5 mm above a
    # static box
    def landing(tiny):
        builder = newton.ModelBuilder()
        builder.add_shape_box(
            -1, xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()), hx=0.2, hy=0.2, hz=0.1
        )
        _box_body(builder, (0.0, 0.0, 0.0505), (0.05, 0.05, 0.05))
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverUIPC(model)
        regrown = []
        regrow = solver._regrow
        solver._regrow = lambda: (regrown.append(1), regrow())
        if tiny:
            solver._make_engine(_TINY_LISTS)
        s0, s1 = model.state(), model.state()
        s0.body_qd.assign(np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.6]], np.float32))
        solver.step(s0, s1, None, None, 1.0 / 60.0)
        return stiffness(solver), len(regrown), s1.body_q.numpy()

    roomy, grown = landing(False), landing(True)
    test.assertEqual(roomy[1], 0)
    test.assertGreater(grown[1], 0)
    test.assertLess(grown[0], 1.0e7)
    test.assertEqual(grown[0], roomy[0])
    np.testing.assert_allclose(grown[2], roomy[2], rtol=0.0, atol=1e-6)
    # a body at rest keeps libuipc's stiffness
    model, solver, s0, s1 = body((0.5, 0.5, 0.5))
    for dt in (0.1, 1.0 / 600.0):
        solver.step(s0, s1, None, None, dt)
        test.assertEqual(stiffness(solver), 1.0e8)
    _, _, solver = spin_after((0.5, 0.5, 0.5), 0.1, 1, torque=1000.0, body_stiffness=1.0e7)
    np.testing.assert_array_equal(solver._uipc_warp.arrays.orthogonality(solver._engine).kappa.numpy(), 1.0e7)
    test.assertIsNone(solver._turn_stiffness)
    for kappa in (0.0, -1.0e8, float("nan"), float("inf")):
        with test.assertRaisesRegex(ValueError, "body_stiffness must be None or finite and positive"):
            newton.solvers.SolverUIPC.Config(body_stiffness=kappa)


def test_rigid_body_rotation(test, device):
    """Keep a rigid body's angular momentum in its predicted flight.

    A rigid body's prediction is a rigid body's flight that keeps its angular momentum (libuipc-warp's
    affine_rotation="rigid"), and its twist holds the angular velocity that carries that momentum.

    At converged Newton tolerances a cube spinning about any axis keeps its angular velocity over 200 steps of 0.01 s,
    where libuipc's straight-line step would keep atan2(sin t, 2 - cos t) of a turn t per step, and a box tumbling about
    no principal axis keeps the angular momentum Newton computes from its state. At the solver's default tolerances the
    Newton loop's displacement test leaves a little of each turn behind, which the twist reports: the cube loses less
    than a tenth of what libuipc's step would lose. Newton's cases at the default tolerances: a torque
    and a force on a cube whose centre of mass is off its frame (the combined force-and-torque test) give tau / I and f
    / m per second, also captured; a 0.5 x 1 x 2 m box that a torque starts turning in one 0.1 s step reports the rigid
    0.24 rad/s (the skew part of A_dot A^-1 counts the shear of its soft default stiffness); the undamped hinge of
    test_joint_damping keeps its spin.
    """
    tight = {"newton_velocity_tolerance": 1e-9, "newton_transrate_tolerance": 1e-9, "pcg_tolerance": 1e-14, "newton_semi_implicit": False,
             "newton_max_iterations": 256}  # fmt: skip

    def body(builder, half, rot=None, com=None):
        b = _box_body(builder, (0.0, 0.0, 1.0), half, rot)
        if com is not None:
            builder.body_com[b] = wp.vec3(*com)
        return b

    def run(model, steps, dt, w=None, wrench=None, captured=False, **kwargs):
        solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**kwargs))
        s0, s1 = model.state(), model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
        if w is not None:
            s0.body_qd.assign(np.array([[0.0, 0.0, 0.0, *w]], np.float32))
        if wrench is not None:
            s0.body_f.assign(np.array([wrench], np.float32))
            s1.body_f.assign(np.array([wrench], np.float32))
        if captured:  # one eager step, then pairs of steps captured once and replayed
            solver.step(s0, s1, None, None, dt)
            with wp.ScopedCapture(device=device) as capture:
                solver.step(s1, s0, None, None, dt)
                solver.step(s0, s1, None, None, dt)
            for _ in range((steps - 1) // 2):
                wp.capture_launch(capture.graph)
            return s1
        for _ in range(steps):
            solver.step(s0, s1, None, None, dt)
            s0, s1 = s1, s0
        return s0

    # a 20 cm cube spinning at 2.24 rad/s about (0.3, -0.4, 1): 200 steps of 0.01 s
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body(builder, (0.1, 0.1, 0.1))
    model = builder.finalize(device=device)
    w = np.array([0.6, -0.8, 2.0], np.float32)

    def kept(**kwargs):
        return float(np.linalg.norm(run(model, 200, 0.01, w=w, **kwargs).body_qd.numpy()[0, 3:]) / np.linalg.norm(w))

    s = run(model, 200, 0.01, w=w, **tight)
    np.testing.assert_allclose(s.body_qd.numpy()[0, 3:], w, rtol=0, atol=1e-6 * np.linalg.norm(w))
    # what libuipc's straight-line step keeps of the spin: the turn of every step projected back onto the rotations
    t = np.arctan(np.linalg.norm(w) * 0.01)
    for _ in range(199):
        t = np.arctan2(np.sin(t), 2.0 - np.cos(t))
    linear = np.sin(t) / 0.01 / np.linalg.norm(w)
    test.assertLess(1.0 - kept(), 0.1 * (1.0 - linear))

    # Newton's combined force-and-torque test: 10 N and 10 N m for ten steps of 0.01 s, the centre of mass off the frame
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body(
        builder, (0.1, 0.1, 0.1), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi * 0.5), com=(0.05, -0.03, 0.02)
    )
    model = builder.finalize(device=device)
    inertia = model.body_inertia.numpy()[0].astype(np.float64)
    mass = float(model.body_mass.numpy()[0])
    wrench = [10.0, 0.0, 0.0, 0.0, 0.0, 10.0]
    eager = run(model, 11, 0.01, wrench=wrench).body_qd.numpy()[0]
    captured = run(model, 11, 0.01, wrench=wrench, captured=True).body_qd.numpy()[0]
    np.testing.assert_allclose(captured, eager, rtol=0, atol=1e-5)
    test.assertAlmostEqual(eager[5], 10.0 / inertia[2, 2] * 0.11, delta=2e-3 * 10.0 / inertia[2, 2] * 0.11)
    test.assertAlmostEqual(eager[0], 10.0 / mass * 0.11, delta=1e-5)
    np.testing.assert_allclose(eager[[1, 2, 3, 4]], 0.0, atol=1e-4)

    # a 0.3 x 0.2 x 0.1 m box tumbling at 5 rad/s about (1, 2, 3) for 300 steps of 1/60 s
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body(builder, (0.15, 0.1, 0.05))
    model = builder.finalize(device=device)
    inertia = model.body_inertia.numpy()[0].astype(np.float64)
    w = (5.0 * np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)).astype(np.float32)

    def momentum(state):
        q = state.body_q.numpy()[0].astype(np.float64)
        R = np.array(wp.quat_to_matrix(wp.quat(*q[3:7])), np.float64).reshape(3, 3)
        return R @ inertia @ R.T @ state.body_qd.numpy()[0, 3:].astype(np.float64)

    L0 = inertia @ w.astype(np.float64)
    s = run(model, 300, 1.0 / 60.0, w=w, **tight)
    np.testing.assert_allclose(momentum(s), L0, rtol=0, atol=1e-5 * np.linalg.norm(L0))

    # Newton's D6 angular case on a free joint: 1000 N m about x on a 0.5 x 1 x 2 m box for one step of 0.1 s
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body(builder, (0.25, 0.5, 1.0))
    model = builder.finalize(device=device)
    s = run(model, 1, 0.1, wrench=[0.0, 0.0, 0.0, 1000.0, 0.0, 0.0])
    test.assertAlmostEqual(s.body_qd.numpy()[0, 3], 0.24, delta=2e-5)

    # test_joint_damping's undamped hinge: a body of unit mass and inertia on a revolute joint about z at 1 rad/s
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
    link = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True)
    joint = builder.add_joint_revolute(parent=-1, child=link, axis=newton.Axis.Z, limit_lower=-1.0e6, limit_upper=1.0e6)
    builder.add_articulation([joint])
    builder.joint_qd[0] = 1.0
    model = builder.finalize(device=device)
    test.assertAlmostEqual(float(run(model, 8, 0.01).joint_qd.numpy()[0]), 1.0, delta=1e-5)


def test_rigid_rotation_under_bdf2(test, device):
    """Turn rigid bodies as rigid bodies under BDF2 too.

    Under BDF2 the prediction is BDF2 of the angular momentum and of the rotation (docs/solvers/uipc.rst > "Rigid
    bodies"), from the flight of the implicit Euler step that starts the history. A cube keeps its spin over 50 steps of
    0.01 s at converged tolerances, as under implicit Euler, where libuipc's step keeps 0.976 of it; a box tumbling about
    no principal axis keeps its angular momentum, Newton's combined force-and-torque test gives tau / I and f / m per
    second, and the undamped hinge of test_joint_damping keeps its spin at the default tolerances, where libuipc's BDF2
    loses 1.25e-4 of it in 8 steps.
    """
    tight = {"newton_velocity_tolerance": 1e-9, "newton_transrate_tolerance": 1e-9, "pcg_tolerance": 1e-14, "newton_semi_implicit": False,
             "newton_max_iterations": 256}  # fmt: skip
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    _box_body(builder, (0.0, 0.0, 1.0), (0.1, 0.1, 0.1))
    model = builder.finalize(device=device)
    w = np.array([0.6, -0.8, 2.0], np.float32)
    atol = 1e-6 * np.linalg.norm(w)

    def run(model, steps, dt=0.01, w=None, wrench=None, **kwargs):
        solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**kwargs))
        s0, s1 = model.state(), model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
        if w is not None:
            s0.body_qd.assign(np.array([[0.0, 0.0, 0.0, *w]], np.float32))
        if wrench is not None:
            s0.body_f.assign(np.array([wrench], np.float32))
            s1.body_f.assign(np.array([wrench], np.float32))
        for _ in range(steps):
            solver.step(s0, s1, None, None, dt)
            s0, s1 = s1, s0
        return s0

    def spin(steps, **kwargs):
        return run(model, steps, w=w, **kwargs).body_qd.numpy()[0, 3:]

    np.testing.assert_allclose(spin(50, **tight), w, rtol=0, atol=atol)
    np.testing.assert_allclose(spin(50, integrator="bdf2", **tight), w, rtol=0, atol=atol)

    # a 0.3 x 0.2 x 0.1 m box tumbling at 5 rad/s about (1, 2, 3) for 300 steps of 1/60 s under BDF2
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    _box_body(builder, (0.0, 0.0, 1.0), (0.15, 0.1, 0.05))
    box = builder.finalize(device=device)
    inertia = box.body_inertia.numpy()[0].astype(np.float64)
    tumble = (5.0 * np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)).astype(np.float32)

    def momentum(state):
        q = state.body_q.numpy()[0].astype(np.float64)
        R = np.array(wp.quat_to_matrix(wp.quat(*q[3:7])), np.float64).reshape(3, 3)
        return R @ inertia @ R.T @ state.body_qd.numpy()[0, 3:].astype(np.float64)

    L0 = inertia @ tumble.astype(np.float64)
    s = run(box, 300, 1.0 / 60.0, w=tumble, integrator="bdf2", **tight)
    np.testing.assert_allclose(momentum(s), L0, rtol=0, atol=1e-5 * np.linalg.norm(L0))

    # Newton's combined force-and-torque test under BDF2: 10 N and 10 N m for ten steps of 0.01 s
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    b = _box_body(
        builder, (0.0, 0.0, 1.0), (0.1, 0.1, 0.1), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi * 0.5)
    )
    builder.body_com[b] = wp.vec3(0.05, -0.03, 0.02)
    cube = builder.finalize(device=device)
    inertia = cube.body_inertia.numpy()[0].astype(np.float64)
    mass = float(cube.body_mass.numpy()[0])
    qd = run(cube, 10, wrench=[10.0, 0.0, 0.0, 0.0, 0.0, 10.0], integrator="bdf2").body_qd.numpy()[0]
    test.assertAlmostEqual(qd[5], 10.0 / inertia[2, 2] * 0.1, delta=2e-3 * 10.0 / inertia[2, 2] * 0.1)
    test.assertAlmostEqual(qd[0], 10.0 / mass * 0.1, delta=1e-5)

    # test_joint_damping's undamped hinge under BDF2, at the default tolerances
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
    link = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True)
    joint = builder.add_joint_revolute(parent=-1, child=link, axis=newton.Axis.Z, limit_lower=-1.0e6, limit_upper=1.0e6)
    builder.add_articulation([joint])
    builder.joint_qd[0] = 1.0
    hinge = builder.finalize(device=device)
    test.assertAlmostEqual(float(run(hinge, 8, integrator="bdf2").joint_qd.numpy()[0]), 1.0, delta=1e-5)


@requires("uipc_warp")
class TestSolverUIPC(unittest.TestCase):
    """Scenes of every kind of content SolverUIPC takes."""


devices = get_cuda_test_devices()
add_function_test(TestSolverUIPC, "test_drop_on_ground", test_drop_on_ground, devices=devices)
add_function_test(TestSolverUIPC, "test_rigid_body_rotation", test_rigid_body_rotation, devices=devices)
add_function_test(TestSolverUIPC, "test_rigid_rotation_under_bdf2", test_rigid_rotation_under_bdf2, devices=devices)
add_function_test(
    TestSolverUIPC, "test_free_fall_matches_implicit_euler", test_free_fall_matches_implicit_euler, devices=devices
)
add_function_test(
    TestSolverUIPC,
    "test_light_stiff_cloth_falls_with_gravity",
    test_light_stiff_cloth_falls_with_gravity,
    devices=devices,
)
add_function_test(TestSolverUIPC, "test_kinematic_particles_stay", test_kinematic_particles_stay, devices=devices)
add_function_test(
    TestSolverUIPC,
    "test_soft_bodies_stack_without_intersection",
    test_soft_bodies_stack_without_intersection,
    devices=devices,
)
add_function_test(TestSolverUIPC, "test_friction_on_tilted_gravity", test_friction_on_tilted_gravity, devices=devices)
add_function_test(TestSolverUIPC, "test_graph_capture_matches_eager", test_graph_capture_matches_eager, devices=devices)
add_function_test(TestSolverUIPC, "test_cloth_drapes_over_sphere", test_cloth_drapes_over_sphere, devices=devices)
add_function_test(
    TestSolverUIPC, "test_cloth_self_contact_folded_sheet", test_cloth_self_contact_folded_sheet, devices=devices
)
add_function_test(
    TestSolverUIPC,
    "test_rigid_box_free_fall_matches_implicit_euler",
    test_rigid_box_free_fall_matches_implicit_euler,
    devices=devices,
)
add_function_test(
    TestSolverUIPC,
    "test_body_stiffness_takes_a_turn_in_one_iteration",
    test_body_stiffness_takes_a_turn_in_one_iteration,
    devices=devices,
)
add_function_test(
    TestSolverUIPC,
    "test_rigid_stack_rests_without_intersection",
    test_rigid_stack_rests_without_intersection,
    devices=devices,
)
add_function_test(TestSolverUIPC, "test_cloth_on_rigid_box", test_cloth_on_rigid_box, devices=devices)
add_function_test(TestSolverUIPC, "test_kinematic_body_lifts_cloth", test_kinematic_body_lifts_cloth, devices=devices)
add_function_test(
    TestSolverUIPC,
    "test_graph_capture_matches_eager_cloth_and_rigid",
    test_graph_capture_matches_eager_cloth_and_rigid,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
