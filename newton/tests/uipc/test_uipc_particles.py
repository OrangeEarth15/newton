# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""SolverUIPC's particles: friction between two particles is ``Model.particle_mu``, and a particle that is not
ACTIVE stays where ``state_in`` puts it whatever its mass."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, requires

_G = 9.81


def test_particle_friction_is_particle_mu(test, device):
    """Take particle_mu, not soft_contact_mu or the mean of the two, as the friction of particle contact.

    A particle of radius 1 cm on top of a kinematic particle of radius 2 m, set 1.5 mm above it (outside d_hat, 1 mm),
    slides under gravity tilted by atan(0.8) from the vertical, past the friction angle of particle_mu = 0.5
    (Model.soft_contact_mu, 0.1, and the mean of the two are not taken). At the angle phi from the top of the big
    particle and the distance rho from its centre, its motion along the surface is that of a particle sliding on a
    sphere: rho phi'' = g sin(alpha + phi) - mu (g cos(alpha + phi) - rho phi'^2), from the second differences of 0.4 s
    of steps of 0.01 s after the first 0.1 s, to 2% of g sin(alpha) in every step and 1% on average (the friction lags
    by a step); with particle_mu = 0.1 it slides faster, as that law has it too. The mean of the coefficients, 0.3,
    would be 1.5 m/s^2 off.
    """
    R, r, d_hat, dt, steps = 2.0, 0.01, 1.0e-3, 0.01, 50
    alpha = np.arctan(0.8)

    def slide(particle_mu):
        builder = newton.ModelBuilder()
        builder.add_particle(wp.vec3(0.0, 0.0, -R), wp.vec3(0.0), 0.0, radius=R)
        builder.add_particle(wp.vec3(0.0, 0.0, r + d_hat + 5.0e-4), wp.vec3(0.0), 0.01, radius=r)
        model = builder.finalize(device=device)
        model.set_gravity((_G * np.sin(alpha), 0.0, -_G * np.cos(alpha)))
        model.particle_mu = particle_mu
        model.soft_contact_mu = 0.1
        solver = newton.solvers.SolverUIPC(
            model,
            newton.solvers.SolverUIPC.Config(
                contact_d_hat=d_hat, newton_velocity_tolerance=1.0e-5, pcg_tolerance=1.0e-12, newton_semi_implicit=False
            ),
        )
        s0, s1 = model.state(), model.state()
        x = []
        for _ in range(steps):
            solver.step(s0, s1, None, None, dt)
            s0, s1 = s1, s0
            x.append(solver._engine.positions()[1] - [0.0, 0.0, -R])
        x = np.array(x)
        return np.arctan2(x[:, 0], x[:, 2]), np.linalg.norm(x, axis=1)

    for mu in (0.5, 0.1):
        with test.subTest(particle_mu=mu):
            phi, rho = slide(mu)
            k = np.arange(10, steps - 1)  # central differences at step k
            accel = rho[k] * (phi[k + 1] - 2.0 * phi[k] + phi[k - 1]) / dt**2
            rate = (phi[k + 1] - phi[k - 1]) / (2.0 * dt)
            law = _G * np.sin(alpha + phi[k]) - mu * (_G * np.cos(alpha + phi[k]) - rho[k] * rate**2)
            test.assertTrue(np.all(rate > 0.0))  # sliding from the start
            np.testing.assert_allclose(accel, law, rtol=0.0, atol=2.0e-2 * _G * np.sin(alpha))
            test.assertLess(abs(accel.mean() / law.mean() - 1.0), 1.0e-2)
            test.assertLess(rho.max() - rho.min(), 1.0e-3)  # on the big particle all along


def test_mesh_friction_is_soft_contact_mu(test, device):
    """Take soft_contact_mu, as SolverVBD's self-contact does, not particle_mu, as the friction of cloth on cloth.

    A cloth square of 10 cm starts 1.5 mm above a fixed cloth sheet (outside d_hat, 1 mm) under gravity tilted by
    atan(0.3) from the sheet's normal. With soft_contact_mu = 0.1 and particle_mu = 0.5 it slides at
    g (sin a - 0.1 cos a), 1.88 m/s^2, to 5% on average over the second differences of 0.45 s of steps after it lands;
    under particle_mu it would hold. With the coefficients swapped it holds, creeping less than 3 mm in 0.6 s (friction
    0.5 loaded to 0.6 of its limit creeps below 3.7 mm/s at the default contact_friction_epsilon).
    """
    alpha, dt, steps = np.arctan(0.3), 0.01, 60

    def slide(soft_contact_mu, particle_mu):
        builder = newton.ModelBuilder()
        builder.add_cloth_grid(
            pos=wp.vec3(-1.0, -0.5, 0.0),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=4,
            dim_y=2,
            cell_x=0.5,
            cell_y=0.5,
            mass=0.0,
            tri_ke=1.0e4,
            tri_ka=1.0e4,
            tri_kd=0.0,
        )
        first = len(builder.particle_q)
        builder.add_cloth_grid(
            pos=wp.vec3(-0.6, -0.05, 1.5e-3 + 1.0e-3),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=1,
            dim_y=1,
            cell_x=0.1,
            cell_y=0.1,
            mass=0.01,
            tri_ke=1.0e4,
            tri_ka=1.0e4,
            tri_kd=0.0,
        )
        model = builder.finalize(device=device)
        model.set_gravity((_G * np.sin(alpha), 0.0, -_G * np.cos(alpha)))
        model.soft_contact_mu = soft_contact_mu
        model.particle_mu = particle_mu
        solver = newton.solvers.SolverUIPC(
            model, newton.solvers.SolverUIPC.Config(contact_d_hat=1.0e-3, newton_velocity_tolerance=1.0e-5)
        )
        s0, s1 = model.state(), model.state()
        x = []
        for _ in range(steps):
            solver.step(s0, s1, None, None, dt)
            s0, s1 = s1, s0
            x.append(s0.particle_q.numpy()[first:, 0].mean())
        return np.array(x)

    x = slide(0.1, 0.5)
    k = np.arange(15, steps - 1)  # landed by then (a fall of 1.5 mm takes 18 ms)
    accel = (x[k + 1] - 2.0 * x[k] + x[k - 1]) / dt**2
    law = _G * (np.sin(alpha) - 0.1 * np.cos(alpha))
    test.assertLess(abs(accel.mean() / law - 1.0), 0.05)
    held = slide(0.5, 0.1)
    test.assertLess(held[-1] - held[0], 3.0e-3)


def test_inactive_particle_with_mass_stays_put(test, device):
    """Keep a particle with mass that is not ACTIVE where state_in puts it, as a kinematic particle.

    A particle of 1 kg that is not ACTIVE is kinematic, as one of mass 0: under gravity and a particle_f of 50 N it
    stays where state_in puts it, step after step, also when state_in moves it, while the same particle ACTIVE beside it
    falls as implicit Euler has it under gravity and that force.
    """
    dt = 0.01
    builder = newton.ModelBuilder()
    inactive = builder.add_particle(wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0), 1.0, radius=0.01, flags=0)
    active = builder.add_particle(wp.vec3(1.0, 0.0, 1.0), wp.vec3(0.0), 1.0, radius=0.01)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(
        model, newton.solvers.SolverUIPC.Config(newton_velocity_tolerance=1.0e-5, pcg_tolerance=1.0e-12)
    )
    s0, s1 = model.state(), model.state()
    for s in (s0, s1):
        s.particle_f.assign(np.array([[0.0, 50.0, 0.0], [0.0, 50.0, 0.0]], np.float32))
    k = np.arange(1, 11)
    path = []
    for _ in range(10):
        solver.step(s0, s1, None, None, dt)
        s0, s1 = s1, s0
        path.append(s0.particle_q.numpy().astype(np.float64))
    path = np.array(path)
    np.testing.assert_array_equal(path[:, inactive], np.broadcast_to([0.0, 0.0, 1.0], (10, 3)))
    falls = 1.0 - _G * dt * dt * k * (k + 1) / 2.0
    pushed = 50.0 * dt * dt * k * (k + 1) / 2.0
    np.testing.assert_allclose(path[:, active], np.stack([np.ones(10), pushed, falls], axis=1), rtol=0.0, atol=1e-5)
    q = s0.particle_q.numpy()
    q[inactive] = (0.2, 0.3, 0.4)  # state_in moves it
    s0.particle_q.assign(q)
    for _ in range(3):
        solver.step(s0, s1, None, None, dt)
        s0, s1 = s1, s0
        np.testing.assert_array_equal(s0.particle_q.numpy()[inactive], np.array([0.2, 0.3, 0.4], np.float32))


def test_kinematic_particle_preserves_velocity(test, device):
    """Kinematic particles moving at constant velocity u output particle_qd == u under both BDF1 and BDF2.

    Covers both mass-0 particles and inactive (flags=0) particles, under jump and aim kinematic motion. Previously,
    fixed FEM rows had their velocities zeroed under BDF1 and set to -u/2 under BDF2.
    """
    dt = 0.01
    u = np.array([0.8, -0.4, 0.6], np.float32)
    for integrator in ("bdf1", "bdf2"):
        for motion in ("jump", "aim"):
            with test.subTest(integrator=integrator, kinematic_motion=motion):
                builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                p_zero = builder.add_particle(wp.vec3(0.0, 0.0, 1.0), wp.vec3(*u), 0.0, radius=0.01)
                p_inactive = builder.add_particle(wp.vec3(0.5, 0.0, 1.0), wp.vec3(*u), 1.0, radius=0.01, flags=0)
                builder.add_particle(wp.vec3(1.0, 0.0, 1.0), wp.vec3(0.0), 1.0, radius=0.01)
                model = builder.finalize(device=device)
                solver = newton.solvers.SolverUIPC(
                    model,
                    newton.solvers.SolverUIPC.Config(
                        integrator=integrator,
                        kinematic_motion=motion,
                        newton_velocity_tolerance=1.0e-5,
                        pcg_tolerance=1.0e-12,
                    ),
                )
                s0, s1 = model.state(), model.state()
                q0 = model.particle_q.numpy().copy()
                for step in range(1, 6):
                    q = s0.particle_q.numpy()
                    qd = s0.particle_qd.numpy()
                    for p in (p_zero, p_inactive):
                        q[p] = q0[p] + (step - 1) * dt * u
                        qd[p] = u
                    s0.particle_q.assign(q)
                    s0.particle_qd.assign(qd)
                    solver.step(s0, s1, None, None, dt)
                    s0, s1 = s1, s0
                    out_qd = s0.particle_qd.numpy()
                    np.testing.assert_allclose(out_qd[p_zero], u, rtol=0.0, atol=1e-6)
                    np.testing.assert_allclose(out_qd[p_inactive], u, rtol=0.0, atol=1e-6)


def test_mesh_thickness_radius_and_per_part(test, device):
    """contact_mesh_thickness='radius' uses particle_radius capped by 0.25 * shortest edge per connected mesh, and
    uipc:contact_mesh_thickness sets per-part thickness across cloth sheets in one model."""
    # 1) "radius" mode: coarse sheet keeps full particle_radius=0.008; fine sheet (cell=0.01) is capped to 0.0025
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    builder.add_cloth_grid(
        pos=wp.vec3(0.0, 0.0, 0.02),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=2,
        dim_y=2,
        cell_x=0.1,
        cell_y=0.1,
        mass=0.01,
        tri_ke=1e3,
        tri_ka=1e3,
        tri_kd=0.1,
        particle_radius=0.008,
    )
    n_coarse = len(builder.particle_q)
    builder.add_cloth_grid(
        pos=wp.vec3(0.5, 0.0, 0.02),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=2,
        dim_y=2,
        cell_x=0.01,
        cell_y=0.01,
        mass=0.01,
        tri_ke=1e3,
        tri_ka=1e3,
        tri_kd=0.1,
        particle_radius=0.008,
    )
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(
        model, newton.solvers.SolverUIPC.Config(contact_mesh_thickness="radius", contact_d_hat=0.001)
    )
    th = solver._vertex_thickness[: model.particle_count]
    np.testing.assert_allclose(th[:n_coarse], 0.008, rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(th[n_coarse:], 0.0025, rtol=0.0, atol=1e-7)
    s0, s1 = model.state(), model.state()
    for _ in range(40):
        solver.step(s0, s1, None, None, 0.01)
        s0, s1 = s1, s0
    z = s0.particle_q.numpy()[:, 2]
    # coarse sheet rests near 0.008..0.009, fine sheet near 0.0025..0.0035
    test.assertGreater(float(z[:n_coarse].min()), 0.0075)
    test.assertLess(float(z[:n_coarse].max()), 0.010)
    test.assertGreater(float(z[n_coarse:].min()), 0.0022)
    test.assertLess(float(z[n_coarse:].max()), 0.0045)

    # 2) Per-part custom attribute uipc:contact_mesh_thickness
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    newton.solvers.SolverUIPC.register_custom_attributes(builder)
    for k in range(2):
        builder.add_cloth_grid(
            pos=wp.vec3(float(k), 0.0, 0.025),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=2,
            dim_y=2,
            cell_x=0.05,
            cell_y=0.05,
            mass=0.01,
            tri_ke=1e3,
            tri_ka=1e3,
            tri_kd=0.1,
        )
    model = builder.finalize(device=device)
    n_half = model.particle_count // 2
    thick = np.full(model.particle_count, -1.0, np.float32)
    thick[:n_half] = 0.002
    thick[n_half:] = 0.010
    model.uipc.contact_mesh_thickness.assign(thick)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(contact_d_hat=0.001))
    s0, s1 = model.state(), model.state()
    for _ in range(40):
        solver.step(s0, s1, None, None, 0.01)
        s0, s1 = s1, s0
    z = s0.particle_q.numpy()[:, 2]
    test.assertAlmostEqual(float(z[n_half:].mean() - z[:n_half].mean()), 0.008, delta=0.0015)

    # Non-uniform thickness across one connected mesh is refused
    thick[0] = 0.005
    model.uipc.contact_mesh_thickness.assign(thick)
    with test.assertRaisesRegex(ValueError, "uipc:contact_mesh_thickness"):
        newton.solvers.SolverUIPC(model)


def test_mesh_self_collision_disabled(test, device):
    """Disabling self-collision (globally or per part via uipc:contact_mesh_self_collision) lets a cloth pass through
    itself and start within its own thickness, while still colliding with the ground and with another cloth."""

    def build_folded_strip(*, top_z: float, per_part: int | None = None):
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        if per_part is not None:
            newton.solvers.SolverUIPC.register_custom_attributes(builder)
        # U-folded 3-quad strip: bottom quad (0,2,3,1) pinned at z=0.10, side quad up to z=top_z, overhanging top flap
        # (6,7) directly above the bottom quad so gravity pulls (6,7) onto (0,2,3,1)
        pts = [
            (0.0, 0.0, 0.10),
            (0.0, 0.1, 0.10),
            (0.1, 0.0, 0.10),
            (0.1, 0.1, 0.10),
            (0.1, 0.0, top_z),
            (0.1, 0.1, top_z),
            (0.0, 0.0, top_z),
            (0.0, 0.1, top_z),
        ]
        masses = (0.0, 0.0, 0.0, 0.0, 0.01, 0.01, 0.01, 0.01)
        for p, m in zip(pts, masses, strict=True):
            builder.add_particle(wp.vec3(*p), wp.vec3(0.0), m, radius=0.001)
        for a, b, c, d in ((0, 2, 3, 1), (2, 4, 5, 3), (4, 6, 7, 5)):
            builder.add_triangle(a, b, c, tri_ke=1e3, tri_ka=1e3, tri_kd=0.0)
            builder.add_triangle(a, c, d, tri_ke=1e3, tri_ka=1e3, tri_kd=0.0)
        n_first = len(builder.particle_q)
        # a second pinned cloth underneath at z=0.02: must still collide with the first cloth
        builder.add_cloth_grid(
            pos=wp.vec3(-0.05, -0.05, 0.02),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=2,
            dim_y=2,
            cell_x=0.15,
            cell_y=0.15,
            mass=0.0,
            tri_ke=1e3,
            tri_ka=1e3,
            tri_kd=0.0,
        )
        model = builder.finalize(device=device)
        if per_part is not None:
            flags = np.full(model.particle_count, 1, np.int32)
            flags[:n_first] = per_part
            model.uipc.contact_mesh_self_collision.assign(flags)
        return model, n_first

    # 1) Dynamic self-contact: top flap starts 3 cm above the pinned bottom flap and falls under gravity
    def drop_flap(cfg, *, per_part=None):
        model, _ = build_folded_strip(top_z=0.13, per_part=per_part)
        solver = newton.solvers.SolverUIPC(model, cfg)
        s0, s1 = model.state(), model.state()
        for _ in range(40):
            solver.step(s0, s1, None, None, 0.01)
            s0, s1 = s1, s0
        return s0.particle_q.numpy()[6:8, 2]

    # Default (self-collision enabled): top flap is stopped above the bottom flap at z = 0.10
    z_on = drop_flap(newton.solvers.SolverUIPC.Config(contact_d_hat=0.002))
    test.assertGreater(float(z_on.min()), 0.099)

    # Global disable: top flap passes through the bottom flap (below 0.08) and stops above the second cloth (z = 0.02)
    z_off = drop_flap(newton.solvers.SolverUIPC.Config(contact_d_hat=0.002, contact_mesh_self_collision=False))
    test.assertLess(float(z_off.max()), 0.08)
    test.assertGreater(float(z_off.min()), 0.019)

    # Per-part override via uipc:contact_mesh_self_collision=0 on the first cloth only
    z_part = drop_flap(newton.solvers.SolverUIPC.Config(contact_d_hat=0.002), per_part=0)
    test.assertLess(float(z_part.max()), 0.08)
    test.assertGreater(float(z_part.min()), 0.019)

    # 2) Folded garment starting inside its own contact thickness (gap 1 mm < 2 * 2 mm thickness):
    # refused when self-collision is enabled, accepted and steps cleanly when disabled
    tight_model, _ = build_folded_strip(top_z=0.101)
    with test.assertRaises(ValueError):
        newton.solvers.SolverUIPC(tight_model, newton.solvers.SolverUIPC.Config(contact_mesh_thickness=0.002))
    solver_tight = newton.solvers.SolverUIPC(
        tight_model,
        newton.solvers.SolverUIPC.Config(contact_mesh_thickness=0.002, contact_mesh_self_collision=False),
    )
    s0, s1 = tight_model.state(), tight_model.state()
    solver_tight.step(s0, s1, None, None, 0.01)


devices = get_cuda_test_devices()


@requires("uipc_warp")
class TestSolverUIPCParticles(unittest.TestCase):
    pass


for name, func in (
    ("test_particle_friction_is_particle_mu", test_particle_friction_is_particle_mu),
    ("test_mesh_friction_is_soft_contact_mu", test_mesh_friction_is_soft_contact_mu),
    ("test_inactive_particle_with_mass_stays_put", test_inactive_particle_with_mass_stays_put),
    ("test_kinematic_particle_preserves_velocity", test_kinematic_particle_preserves_velocity),
    ("test_mesh_thickness_radius_and_per_part", test_mesh_thickness_radius_and_per_part),
    ("test_mesh_self_collision_disabled", test_mesh_self_collision_disabled),
):
    add_function_test(TestSolverUIPCParticles, name, func, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
