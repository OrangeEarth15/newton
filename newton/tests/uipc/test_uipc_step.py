# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""How a SolverUIPC step ends and what carries from one step to the next."""

import unittest
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton.tests.uipc._fixtures import (
    _CONVERGED,
    _TIGHT,
    _TIGHT_ROTATIONS,
    _TINY_LISTS,
    _active_slots,
    _box_body,
    _boxes_apart,
    _cloth,
    _hinged,
    _run,
    _soft_cube,
    _stacking_cubes,
    _steps,
)
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, requires


def test_contact_at_start_fails(test, device):
    """Fail a step that starts with surfaces in touching contact.

    Eagerly the step raises; captured, it sets the status bit. The solver refuses such a start at construction, so the
    step takes it from a state written between steps.
    """
    model, touching = _boxes_apart(device)
    solver = newton.solvers.SolverUIPC(model)
    s0, s1 = model.state(), model.state()
    s0.body_q.assign(touching)
    with test.assertRaisesRegex(RuntimeError, "THICKNESS_VIOLATED"):
        solver.step(s0, s1, None, None, 0.01)

    model, touching = _boxes_apart(device)
    solver = newton.solvers.SolverUIPC(model)
    observables = solver.observables({solver.ObservableKind.STATUS, solver.ObservableKind.SOLVER_RESIDUAL})
    s0, s1 = model.state(), model.state()
    with wp.ScopedCapture(device=device) as capture:
        solver.step(s0, s1, None, None, 0.01, observables=observables)
    s0.body_q.assign(touching)
    wp.capture_launch(capture.graph)
    status = int(observables.status.numpy()[-1])
    test.assertTrue(status & newton.solvers.SolverUIPC.StatusBits.THICKNESS_VIOLATED)
    test.assertTrue(status & newton.solvers.SolverUIPC.StatusBits.FAILED)
    test.assertEqual(float(observables.solver_residual.numpy()[-1]), np.inf)
    # the caller of a captured step learns of the failure from check_status
    with test.assertRaisesRegex(RuntimeError, r"failed on THICKNESS_VIOLATED \(residual inf"):
        solver.check_status(observables)


def test_check_status(test, device):
    """Return False from check_status after a clean step and warn at the Newton iteration limit.

    check_status also refuses a container without the status.
    """
    import warnings  # noqa: PLC0415

    model, _ = _boxes_apart(device)
    observables = {}
    for max_iter in (1024, 1):
        solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(newton_max_iterations=max_iter))
        observables[max_iter] = solver.observables(
            {solver.ObservableKind.STATUS, solver.ObservableKind.SOLVER_RESIDUAL}
        )
        s0, s1 = model.state(), model.state()
        solver.step(s0, s1, None, None, 0.01, observables=observables[max_iter])  # the box lands on the static box
        if max_iter == 1:
            with test.assertWarnsRegex(newton.NewtonWarning, "newton_max_iterations without converging \\(residual"):
                test.assertFalse(solver.check_status(observables[max_iter]))
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                test.assertFalse(solver.check_status(observables[max_iter]))
    with test.assertRaisesRegex(ValueError, "STATUS"):
        solver.check_status(solver.observables({solver.ObservableKind.SOLVER_RESIDUAL}))


def test_status_bits_of_a_later_libuipc_warp(test, device):
    """Accept a libuipc-warp with extra status bits and refuse one that lacks or renames a StatusBits bit.

    A libuipc-warp with a status bit SolverUIPC does not name (a made-up LATER_FLAG, 1 << 20) is taken: the import checks
    only that every StatusBits bit is one of its flags under its name. check_status takes the extra bit as no failure
    and warns, naming it as libuipc-warp does, and still raises on a failure next to it. A libuipc-warp without a
    StatusBits bit, or with one under another name, is refused.
    """
    import enum  # noqa: PLC0415

    import uipc_warp.arrays  # noqa: PLC0415

    flags_cls = uipc_warp.arrays.FrameStatusFlags
    members = {flag.name: int(flag) for flag in flags_cls}
    members["INVALID_CCD_STEP"] = int(flags_cls["INVALID_CCD_STEP"])
    later = enum.IntFlag("FrameStatusFlags", {**members, "LATER_FLAG": 1 << 20})
    without = enum.IntFlag("FrameStatusFlags", {k: v for k, v in members.items() if k != "NEWTON_LIMIT"})
    renamed = enum.IntFlag(
        "FrameStatusFlags", {("TOO_CLOSE" if k == "THICKNESS_VIOLATED" else k): v for k, v in members.items()}
    )
    imported = newton.solvers.SolverUIPC._uipc_warp
    try:
        for flags, missing in ((without, "NEWTON_LIMIT"), (renamed, "THICKNESS_VIOLATED")):
            newton.solvers.SolverUIPC._uipc_warp = None
            with mock.patch.object(uipc_warp.arrays, "FrameStatusFlags", flags):
                with test.assertRaisesRegex(RuntimeError, f"lack SolverUIPC.StatusBits {missing} under their names"):
                    newton.solvers.SolverUIPC._import_uipc_warp()
        newton.solvers.SolverUIPC._uipc_warp = None
        with mock.patch.object(uipc_warp.arrays, "FrameStatusFlags", later):
            model, _ = _boxes_apart(device)
            solver = newton.solvers.SolverUIPC(model)
            observables = solver.observables({solver.ObservableKind.STATUS})
            s0, s1 = model.state(), model.state()
            solver.step(s0, s1, None, None, 0.01, observables=observables)
            words = observables.status.numpy()
            observables.status.assign(words | (1 << 20))
            with test.assertWarnsRegex(
                newton.NewtonWarning, "libuipc-warp set LATER_FLAG, which StatusBits do not name"
            ):
                test.assertFalse(solver.check_status(observables))
            observables.status.assign(words | (1 << 20) | int(solver.StatusBits.THICKNESS_VIOLATED))
            with test.assertRaisesRegex(RuntimeError, "a step failed on THICKNESS_VIOLATED"):
                solver.check_status(observables)
    finally:
        newton.solvers.SolverUIPC._uipc_warp = imported


def test_pcg_limit_warns_and_invalid_stitch_fails(test, device):
    """Warn on libuipc-warp's PCG_LIMIT and fail the step on its INVALID_STITCH.

    PCG_LIMIT (a linear solve stopped at its iteration limit) is a notice: check_status warns and the step stands.
    INVALID_STITCH (a stitch value written between steps that is not finite or is negative) fails the step, and
    check_status says which input to fix.
    """
    model, _ = _boxes_apart(device)
    solver = newton.solvers.SolverUIPC(model)
    observables = solver.observables({solver.ObservableKind.STATUS})
    s0, s1 = model.state(), model.state()
    solver.step(s0, s1, None, None, 0.01, observables=observables)
    words = observables.status.numpy()
    observables.status.assign(words | int(solver.StatusBits.PCG_LIMIT))
    with test.assertWarnsRegex(newton.NewtonWarning, "a linear solve stopped at its iteration limit"):
        test.assertFalse(solver.check_status(observables))
    observables.status.assign(words | int(solver.StatusBits.INVALID_STITCH))
    with test.assertRaisesRegex(RuntimeError, "failed on INVALID_STITCH.*stitch's stiffness or rest length"):
        solver.check_status(observables)


def test_default_d_hat_follows_small_features(test, device):
    """Lower the default d_hat to a quarter of the smallest colliding feature.

    Without a d_hat argument the solver lowers d_hat this way. The tip of Newton's balance_bird example, a sphere of 8
    mm radius above the 6 mm top of a static cone, overflowed the contact lists of captured steps with libuipc's 0.01 m;
    with the default 2 mm it does not. A cloth of 5 mm cells gets 2.5 mm and rests unstretched; with 0.01 m the
    barrier between its non-adjacent primitives stretches it. An explicit d_hat is kept, and a model of large features
    keeps 0.01 m. The sphere and the cloth start 3 mm above what they meet, outside these values, which the gaps of the
    start then leave as they are (test_default_d_hat_stays_below_start_gaps).
    """

    def tip():
        builder = newton.ModelBuilder()
        pedestal = newton.Mesh.create_cylinder(
            0.08, 0.06, up_axis=newton.Axis.Z, segments=32, top_radius=0.006, compute_inertia=False
        )
        builder.add_shape_mesh(-1, xform=wp.transform(wp.vec3(0.0, 0.0, 0.06), wp.quat_identity()), mesh=pedestal)
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.131), wp.quat_identity()))
        builder.add_shape_sphere(body, radius=0.008)
        return builder.finalize(device=device)

    test.assertEqual(
        newton.solvers.SolverUIPC(tip(), newton.solvers.SolverUIPC.Config(contact_d_hat=0.0025))._config.d_hat, 0.0025
    )
    model = tip()
    solver = newton.solvers.SolverUIPC(model)
    test.assertAlmostEqual(solver._config.d_hat, 0.002)
    observables = solver.observables({solver.ObservableKind.STATUS})
    s0, s1 = model.state(), model.state()
    with wp.ScopedCapture(device=device) as capture:
        solver.step(s0, s1, None, None, 1.0 / 600.0, observables=observables)
        solver.step(s1, s0, None, None, 1.0 / 600.0, observables=observables)
    for _ in range(5):
        wp.capture_launch(capture.graph)
        test.assertFalse(solver.check_status(observables))

    # a 10 cm cloth of 5 mm cells, 3 mm above the ground: its mean edge length after 30 steps over the rest length
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    _cloth(builder, 20, 0.005, 0.003, mass=7.5e-6, tri_k=1.0e2, edge_ke=1.0e-4)
    model = builder.finalize(device=device)
    tris = model.tri_indices.numpy().reshape(-1, 3)
    edges = np.unique(np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1), axis=0)

    def mean_edge(x):
        return np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1).mean()

    rest = mean_edge(model.particle_q.numpy())
    for kwargs, expected_d_hat in (({}, 0.0025), ({"contact_d_hat": 0.01}, 0.01)):
        if kwargs:  # the cloth starts inside the given d_hat, which is kept with a warning
            with test.assertWarnsRegex(newton.NewtonWarning, "inside the d_hat of 0.01 m"):
                solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**kwargs))
        else:
            solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**kwargs))
        test.assertAlmostEqual(solver._config.d_hat, expected_d_hat)
        s0, s1 = model.state(), model.state()
        for _ in range(30):
            solver.step(s0, s1, None, None, 1.0 / 600.0)
            s0, s1 = s1, s0
        if kwargs:
            test.assertGreater(mean_edge(s0.particle_q.numpy()) / rest, 1.05)
        else:
            test.assertLess(mean_edge(s0.particle_q.numpy()) / rest, 1.001)

    builder = newton.ModelBuilder()
    _box_body(builder, (0.0, 0.0, 1.0), (0.05, 0.5, 0.5))
    test.assertEqual(newton.solvers.SolverUIPC(builder.finalize(device=device))._config.d_hat, 0.01)


def test_default_d_hat_follows_small_free_particles(test, device):
    """Keep the default d_hat at or below a quarter of the smallest radius of a colliding free particle.

    Without a d_hat argument, 25 free particles of radius 1 mm, falling 3 cm onto the ground in eager steps of 1/120 s,
    get 0.25 mm and rest less than 0.3 mm above it, where libuipc's 0.01 m rested them ten radii above. Particles that
    meet nothing (no shape that collides with particles, no particle grid) and inactive ones leave d_hat as it is.
    """

    def particles(ground=True, grid=True, flags=int(newton.ParticleFlags.ACTIVE)):
        builder = newton.ModelBuilder()
        if ground:
            builder.add_ground_plane()
        xs = np.linspace(-0.12, 0.12, 5)
        for x in xs:
            for y in xs:
                builder.add_particle(
                    wp.vec3(x, y, 0.03), wp.vec3(0.0, 0.0, 0.0), mass=1.0e-3, radius=1.0e-3, flags=flags
                )
        model = builder.finalize(device=device)
        if not grid:
            model.particle_grid = None
        return model

    model = particles()
    solver = newton.solvers.SolverUIPC(model)
    test.assertAlmostEqual(solver._config.d_hat, 2.5e-4)
    s0, s1 = model.state(), model.state()
    for _ in range(72):
        solver.step(s0, s1, None, None, 1.0 / 120.0)
        s0, s1 = s1, s0
    gap = s0.particle_q.numpy()[:, 2].astype(np.float64) - 1.0e-3
    test.assertGreater(gap.min(), 0.0)
    test.assertLess(gap.max(), 3.0e-4)
    for kwargs in ({"ground": False, "grid": False}, {"flags": 0}):
        test.assertEqual(newton.solvers.SolverUIPC(particles(**kwargs))._config.d_hat, 0.01, kwargs)


def _vertex_d_hat(solver):
    """The d_hat of every vertex as the solver's scene gives it to libuipc-warp, and the scene's layout."""
    return solver._scene.engine_inputs(solver._config, "cpu")["d_hat"], solver._scene.layout()


def test_d_hat_per_shape(test, device):
    """Give every shape and particle a default d_hat of its own, as a libuipc geometry takes its meta d_hat.

    Without a d_hat argument each takes libuipc's 0.01 m, lowered to a quarter of its own size; a pair takes the
    smaller of its two values, so that it stays below both parts' shares, and a small part leaves the value of what it
    can touch as it is.

    A box of half size 0.1 m and one of 8 mm on the ground, in one collision group and in groups that never meet: the
    large box's vertices carry 0.01 m and it rests 5 to 10 mm above the ground, the small box's carry 2 mm and it rests
    less than 2 mm above it. With one value per model the large box took the small one's 2 mm, and with libuipc's mean
    of a pair it took them in one group.
    """

    def model(groups):
        builder = newton.ModelBuilder()
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(collision_group=-1))  # meets both groups
        for (half, x), group in zip(((0.1, 0.0), (0.008, 0.5)), groups, strict=True):
            body = builder.add_body(xform=wp.transform(wp.vec3(x, 0.0, half + 0.02), wp.quat_identity()))
            cfg = newton.ModelBuilder.ShapeConfig(collision_group=group)
            builder.add_shape_box(body, hx=half, hy=half, hz=half, cfg=cfg)
        return builder.finalize(device=device)

    for groups in ((1, 1), (1, 2)):
        m = model(groups)
        solver = newton.solvers.SolverUIPC(m)
        d_hat, layout = _vertex_d_hat(solver)
        offsets = layout.body_vertex_offsets
        np.testing.assert_array_equal(d_hat[offsets[0] : offsets[1]], 0.01)
        np.testing.assert_allclose(d_hat[offsets[1] : offsets[2]], 0.002, rtol=1.0e-6)  # a float32 half size
        test.assertEqual(solver._config.d_hat, d_hat[offsets[1]])  # the solve's: the smallest
    s0, s1 = m.state(), m.state()
    for _ in range(60):
        solver.step(s0, s1, None, None, 0.01)
        s0, s1 = s1, s0
    z = s0.body_q.numpy()[:, 2].astype(np.float64)
    large, small = z[0] - 0.1, z[1] - 0.008
    test.assertGreater(large, 0.005)
    test.assertLess(large, 0.01)
    test.assertGreater(small, 0.0)
    test.assertLess(small, 0.002)


def test_small_part_leaves_d_hat_of_others(test, device):
    """A small part that can touch everything leaves the default d_hat of the others as it is.

    A 0.2 m box of 8 kg on the ground and a free particle of radius 2 mm 3 m away, which collides with both: the
    particle takes a quarter of its radius, 0.5 mm, and the box keeps 0.01 m (libuipc's mean of a pair lowered it to
    the particle's 0.5 mm, at which the box rested 41 micrometres above the ground). The box rests at 0.93 of its d_hat,
    9.3 mm above the ground, where the barrier's force kappa (0.01 m)^3 psi(u) carries a quarter of its weight on each
    corner. The solve's d_hat, which bounds the CFL condition, is the smallest.
    """
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    box = _box_body(builder, (0.0, 0.0, 0.112), (0.1, 0.1, 0.1))
    builder.add_particle(wp.vec3(3.0, 0.0, 0.5), wp.vec3(0.0, 0.0, 0.0), mass=1.0e-3, radius=0.002)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model)
    shape = int(np.flatnonzero(model.shape_body.numpy() == box)[0])
    test.assertEqual(float(solver._parts.shape_d_hat[shape]), 0.01)
    test.assertAlmostEqual(float(solver._parts.particle_d_hat[0]), 5.0e-4, delta=1.0e-9)
    test.assertAlmostEqual(solver._config.d_hat, 5.0e-4, delta=1.0e-9)
    s0, s1 = model.state(), model.state()
    for _ in range(100):
        solver.step(s0, s1, None, None, 0.01)
        s0, s1 = s1, s0
    test.assertAlmostEqual(float(s0.body_q.numpy()[box, 2]) - 0.1, 0.933 * 0.01, delta=2.0e-4)


def test_shape_gap_is_not_d_hat(test, device):
    """Newton's shape gap widens the detection range of its collision pipeline and makes no force; the rest offset of a
    shape is its margin, which the solver takes as the contact thickness. The solver finds its own contacts and reads
    no gap: a box on the ground with a gap of 0.5 m on both shapes gets the default d_hat of every vertex and the
    trajectory of the box with Newton's default gap, bit for bit."""

    def model(gap):
        builder = newton.ModelBuilder()
        cfg = newton.ModelBuilder.ShapeConfig(gap=gap)
        builder.add_ground_plane(cfg=cfg)
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.13), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
        return builder.finalize(device=device)

    runs = []
    for gap in (None, 0.5):
        m = model(gap)
        solver = newton.solvers.SolverUIPC(m)
        s0, s1 = m.state(), m.state()
        q = []
        for _ in range(30):
            solver.step(s0, s1, None, None, 0.01)
            s0, s1 = s1, s0
            q.append(s0.body_q.numpy().copy())
        runs.append((_vertex_d_hat(solver)[0], solver._config.d_hat, np.array(q)))
    np.testing.assert_array_equal(runs[0][0], runs[1][0])
    test.assertEqual(runs[0][1], runs[1][1])
    np.testing.assert_array_equal(runs[0][2], runs[1][2])
    test.assertLess(float(runs[0][2][-1, 0, 2]) - 0.1, 0.01)  # it came to rest within the default 0.01 m


def test_d_hat_per_world(test, device):
    """Give the shapes of each world the default d_hat of what they can touch, as with the world alone.

    With several worlds the shapes of a world take the d_hat of their world and the global shapes. The model has a box
    of half size 8 mm in world 0 (2 mm) and one of 0.1 m in world 1 (0.01 m) over the global ground plane, which has
    none (a vertex and a half plane take the vertex's). World 1's box carries 0.01 m, and its run stays within 1e-6 m of
    the run of world 1 alone, where with one value per model it took world 0's 2 mm. A global static box that both
    worlds can touch keeps its own value: each of its pairs takes the smaller of its two parts' values.
    """

    def world(half):
        content = newton.ModelBuilder()
        _box_body(content, (0.0, 0.0, half + 0.02), (half, half, half))
        return content

    def model(*contents, global_box=False):
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        if global_box:
            builder.add_shape_box(
                -1, xform=wp.transform(wp.vec3(1.0, 0.0, 0.05), wp.quat_identity()), hx=0.05, hy=0.05, hz=0.05
            )
        for content in contents:
            builder.add_world(content)
        return builder.finalize(device=device)

    both, alone = model(world(0.008), world(0.1)), model(world(0.1))
    solver = newton.solvers.SolverUIPC(both)
    test.assertTrue(solver._independent)
    d_hat, layout = _vertex_d_hat(solver)
    offsets = layout.body_vertex_offsets
    np.testing.assert_allclose(d_hat[offsets[0] : offsets[1]], 0.002, rtol=1.0e-6)
    np.testing.assert_array_equal(d_hat[offsets[1] : offsets[2]], 0.01)
    solver_alone = newton.solvers.SolverUIPC(alone)
    np.testing.assert_array_equal(_vertex_d_hat(solver_alone)[0], 0.01)
    states = [(both.state(), both.state()), (alone.state(), alone.state())]
    for _ in range(40):
        for k, (s, (s0, s1)) in enumerate(zip((solver, solver_alone), states, strict=True)):
            s.step(s0, s1, None, None, 0.01)
            states[k] = (s1, s0)
        q_both, q_alone = states[0][0].body_q.numpy(), states[1][0].body_q.numpy()
        test.assertLess(np.abs(q_both[1, :3] - q_alone[0, :3]).max(), 1.0e-6)
    test.assertGreater(q_alone[0, 2] - 0.1, 0.005)  # world 1's box rests inside its own 0.01 m

    solver = newton.solvers.SolverUIPC(model(world(0.008), world(0.1), global_box=True))
    d_hat, layout = _vertex_d_hat(solver)
    shared = d_hat[layout.obstacle_offsets[0] : layout.obstacle_offsets[1]]
    np.testing.assert_array_equal(shared, 0.01)
    np.testing.assert_array_equal(d_hat[layout.body_vertex_offsets[1] : layout.body_vertex_offsets[2]], 0.01)


def test_cloth_takes_one_d_hat(test, device):
    """Give all particles of a cloth one d_hat, the smallest of its particles.

    libuipc-warp needs one value on the particles of a contact triangle. A cloth of 2 cm cells has three particles
    attached to a sphere of radius 4 mm, beside a box of half size 0.2 m. The attached particles do not collide with the
    sphere and are in a contact element of their own; every particle of the cloth takes the cloth's 0.01 m (half its
    edges, at most 0.01 m), the sphere its 1 mm, which bounds the pairs of the two, and the solver builds
    (libuipc-warp refuses a contact triangle whose particles differ).
    """
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    _cloth(builder, 10, 0.02, 0.5)
    ball = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.6), wp.quat_identity()))
    builder.add_shape_sphere(ball, radius=0.004)
    _box_body(builder, (1.0, 0.0, 0.6), (0.2, 0.2, 0.2))
    for particle in range(3):
        builder.add_attachment_particle_body(particle, ball, stiffness=10.0)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model)
    d_hat, _ = _vertex_d_hat(solver)
    np.testing.assert_allclose(d_hat[: model.particle_count], 0.01, rtol=1.0e-6)
    test.assertEqual(len(np.unique(d_hat[: model.particle_count])), 1)
    shape = int(np.flatnonzero(model.shape_body.numpy() == ball)[0])
    test.assertAlmostEqual(float(solver._parts.shape_d_hat[shape]), 0.001, delta=1.0e-8)
    s0, s1 = model.state(), model.state()
    for _ in range(2):
        solver.step(s0, s1, None, None, 0.01)
        s0, s1 = s1, s0


def _stacked_cards(device):
    """Two sheets of Newton's poker cards (4 x 6 cells of 1.6 cm by 1.5 cm, 0.1 g particles) 1 mm apart, falling
    freely, as the cloth_poker_cards example stacks 52 of them."""
    builder = newton.ModelBuilder()
    for k in range(2):
        builder.add_cloth_grid(
            pos=wp.vec3(0.0, 0.0, 0.5 + 0.001 * k),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0, 0.0, 0.0),
            dim_x=4,
            dim_y=6,
            cell_x=0.0635 / 4,
            cell_y=0.0889 / 6,
            mass=1.0e-4,
            tri_ke=1.0e4,
            tri_ka=1.0e4,
            tri_kd=0.0,
            edge_ke=1.0e2,
        )
    return builder.finalize(device=device)


def _stacked_start(model, solver, steps=60, dt=1.0 / 600.0):
    """The fastest particle after the first step [m/s] and the gap between the two sheets after ``steps`` steps [m]."""
    s0, s1 = model.state(), model.state()
    first = None
    for _ in range(steps):
        solver.step(s0, s1, None, None, dt)
        s0, s1 = s1, s0
        if first is None:
            first = float(np.linalg.norm(s0.particle_qd.numpy(), axis=1).max())
    z = s0.particle_q.numpy()[:, 2]
    half = len(z) // 2
    return first, float(z[half:].mean() - z[:half].mean())


def test_stacked_cloth_below_its_d_hat_falls_together(test, device):
    """Two cloth sheets that start 1 mm apart, with a d_hat of 0.4 mm, fall together.

    After the first step of 1/600 s no particle is faster than free fall gives (0.016 m/s), and after 60 steps the
    sheets are still 1 mm apart, within 0.4 mm.
    """
    model = _stacked_cards(device)
    first, gap = _stacked_start(
        model, newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(contact_d_hat=4.0e-4))
    )
    test.assertLess(first, 0.02)
    test.assertAlmostEqual(gap, 0.001, delta=4.0e-4)


def test_stacked_cloth_inside_default_d_hat_falls_together(test, device):
    """Two cloth sheets that start 1 mm apart fall together with the default d_hat.

    The default d_hat of a cloth by its size is half the median rest length of its edges, here about 7.7 mm, in which
    every pair of the two sheets would start deep inside the barrier, whose energy the first step releases: the sheets
    were kicked apart at 1.8 m/s in the first step and settled 6 mm apart, and Newton's cloth_poker_cards example, which
    stacks 52 cards 1 mm apart, launched them at 110 m/s. The default stays below the gaps of the start: a pair takes
    the smaller of its two values, and of two equal values both bound it, so both sheets take 0.9 of their gap, and
    both fall as in free fall, as with a d_hat given below the gap (test_stacked_cloth_below_its_d_hat_falls_together).
    A part with the larger value of a pair keeps it (test_start_gaps_bound_the_smaller_side_of_a_pair).
    """
    model = _stacked_cards(device)
    solver = newton.solvers.SolverUIPC(model)
    d_hat, layout = _vertex_d_hat(solver)
    half = layout.n_fem // 2
    sheets = sorted((float(d_hat[:half].max()), float(d_hat[half : layout.n_fem].max())))
    for lo, hi in ((0, half), (half, layout.n_fem)):
        test.assertEqual(len(np.unique(d_hat[lo:hi])), 1)  # one value per sheet
    np.testing.assert_allclose(sheets, [0.9e-3, 0.9e-3], rtol=1.0e-4)
    first, gap = _stacked_start(model, solver)
    test.assertLess(first, 0.02)
    test.assertAlmostEqual(gap, 0.001, delta=4.0e-4)


def test_default_d_hat_stays_below_start_gaps(test, device):
    """Lower the default d_hat of the parts that start inside their barrier to 0.9 of their gap.

    A 0.2 m box of 8 kg 2 mm above the ground and a 4 cm box of 64 g 1 mm above it start inside their 0.01 m and 5 mm
    (a quarter of the small box's half-size); a third box, 0.6 m above the ground, keeps 0.01 m. The two
    near boxes take 1.8 mm and 0.9 mm, and in the first step of 1/600 s every box falls as in free fall, g dt = 0.0164 m/s, where the 8 kg box was
    kicked up at 2.6 m/s. Then the near boxes settle and rest above the ground without crossing it: a part with a
    lowered d_hat still meets what it touches. A given d_hat is kept as given, with a warning naming the closest pair
    that starts inside it.
    """
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    heavy = _box_body(builder, (0.0, 0.0, 0.102), (0.1, 0.1, 0.1))
    light = _box_body(builder, (0.3, 0.0, 0.021), (0.02, 0.02, 0.02))
    far = _box_body(builder, (1.0, 0.0, 0.7), (0.1, 0.1, 0.1))
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model)
    shape_of = {int(b): s for s, b in enumerate(model.shape_body.numpy())}
    shape_d_hat = solver._parts.shape_d_hat[[shape_of[b] for b in (heavy, light, far)]]
    np.testing.assert_allclose(shape_d_hat, [1.8e-3, 0.9e-3, 1.0e-2], rtol=1.0e-4)
    test.assertAlmostEqual(solver._config.d_hat, 0.9e-3, delta=1.0e-7)
    s0, s1 = model.state(), model.state()
    dt = 1.0 / 600.0
    lowest = np.inf
    for k in range(300):
        solver.step(s0, s1, None, None, dt)
        s0, s1 = s1, s0
        q, qd = s0.body_q.numpy(), s0.body_qd.numpy()
        if k == 0:
            np.testing.assert_allclose(qd[:, 2], -9.81 * dt, rtol=1.0e-3)
        lowest = min(lowest, q[heavy, 2] - 0.1, q[light, 2] - 0.02)
    test.assertGreater(lowest, 0.0)  # on the ground, not through it
    test.assertLess(q[heavy, 2] - 0.1, 1.8e-3)
    test.assertLess(np.abs(qd[[heavy, light]]).max(), 0.05)  # at rest
    with test.assertWarnsRegex(newton.NewtonWarning, r"start 0\.00[01]\d* m apart .*inside the d_hat of 0\.005 m"):
        given = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(contact_d_hat=0.005))
    test.assertIsNone(given._parts.shape_d_hat)
    test.assertEqual(given._config.d_hat, 0.005)


def test_start_gaps_bound_the_smaller_side_of_a_pair(test, device):
    """Bound the part with the smaller value of a pair that starts inside its barrier, so that the pair, which takes
    the smaller of its two values, starts outside it, and leave the other part's value as it is.

    A cloth of 5 mm cells (2.5 mm by its size) 1 mm under a 4 cm box (5 mm by its size): the cloth takes 0.9 mm, the
    box keeps 5 mm, and the pair acts below 0.9 mm. The cloth starts 5 cm above the ground. The box falls onto the
    cloth, the two onto the ground, and in no step do two surfaces touch or an edge cross a triangle; the box rests on
    the cloth and the cloth on the ground.
    """
    from uipc_warp.validation import SurfaceChecker  # noqa: PLC0415

    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    _cloth(builder, 16, 0.005, 0.05, mass=1.0e-5, tri_k=1.0e3, edge_ke=1.0e-3)
    box = _box_body(builder, (0.0, 0.0, 0.05 + 0.001 + 0.02), (0.02, 0.02, 0.02))
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model)
    d_hat, layout = _vertex_d_hat(solver)
    np.testing.assert_allclose(d_hat[: layout.n_fem], 0.9e-3, rtol=1.0e-4)
    shape = int(np.flatnonzero(model.shape_body.numpy() == box)[0])
    test.assertAlmostEqual(float(solver._parts.shape_d_hat[shape]), 5.0e-3, delta=1.0e-8)
    checker = SurfaceChecker.from_engine(solver._engine)
    s0, s1 = model.state(), model.state()
    for _ in range(240):
        solver.step(s0, s1, None, None, 1.0 / 600.0)
        s0, s1 = s1, s0
        test.assertEqual(checker.intersections(solver._engine.vm.x), 0)
        test.assertGreater(checker.min_distance(solver._engine.vm.x), 0.0)
    z = s0.particle_q.numpy()[:, 2]
    test.assertGreater(z.min(), 0.0)
    test.assertLess(z.max(), 0.01)  # the cloth on the ground
    test.assertGreater(float(s0.body_q.numpy()[box, 2]) - 0.02, z.max())  # the box on it


def test_default_tolerances_slide_with_friction_as_converged(test, device):
    """End every step on its tolerance at the defaults, and slide against friction within what that tolerance allows.

    A 0.2 m box of 8 kg slides down a slope of 30 degrees with friction 0.5 (gravity tilted, the ground flat) for 1 s
    of steps of 1/600 s, with d_hat 1 mm. At the defaults (0.4 eps_velocity and twice that per metre, no semi-implicit
    exit) every step ends on its tolerance, and the box's distance from a run solved to 1e-6 m/s grows by less than the
    tolerance's tol dt in every step (measured: at most 4.7 of 6.7 um), so that it ends within the 600 tol dt = 4 mm the
    Newton criterion allows (measured: 1.5 mm short of 0.344 m). The criterion bounds a step's last update, a
    position: the box rests in the barrier of the 1 mm d_hat at 0.93 of it (libuipc-warp's gap barrier, which holds a
    load at one share of any d_hat), where the contact is about ten times stiffer than libuipc's barrier at a fixed
    kappa, which let the box sink to 0.38 of it, so that the steps stop closer to their tolerance than they did there
    (0.02 mm from the converged run), and the error shrinks with the tolerance (0.2 mm at 1e-3 m/s, none at 1e-5 m/s).
    At libuipc's tolerances (0.05 m/s and 0.1 1/s with the exit) the box hardly slides: one Newton iteration a step,
    0.34 m short.
    """

    def slide(**kwargs):
        builder = newton.ModelBuilder()
        cfg = newton.ModelBuilder.ShapeConfig(mu=0.5)
        builder.add_ground_plane(cfg=cfg)
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.102), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
        model = builder.finalize(device=device)
        g, angle = 9.81, np.radians(30.0)
        model.set_gravity((g * np.sin(angle), 0.0, -g * np.cos(angle)))
        solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(contact_d_hat=1.0e-3, **kwargs))
        s0, s1 = model.state(), model.state()
        converged, x = 0, []
        for _ in range(600):
            solver.step(s0, s1, None, None, 1.0 / 600.0)
            s0, s1 = s1, s0
            converged += bool(solver.frame_stats()["converged"])
            x.append(float(s0.body_q.numpy()[0, 0]))
        return np.array(x), converged, solver._config.newton_velocity_tol

    tight, _, _ = slide(
        newton_velocity_tolerance=1e-6, newton_transrate_tolerance=1e-6, newton_semi_implicit=False, pcg_tolerance=1e-9
    )
    x, converged, tol = slide()
    test.assertEqual(converged, 600)
    test.assertGreater(tight[-1], 0.3)  # it slides
    # the criterion's bound: tol dt a step, accumulated over the steps
    bound = tol / 600.0
    growth = np.abs(np.diff(np.concatenate([[0.0], x - tight])))
    test.assertLess(growth.max(), bound)
    test.assertLess(abs(x[-1] - tight[-1]), 600 * bound)
    libuipc, _, _ = slide(newton_velocity_tolerance=0.05, newton_transrate_tolerance=0.1, newton_semi_implicit=True)
    test.assertLess(libuipc[-1], tight[-1] - 5e-3)


def test_overflow_grows(test, device):
    """Grow contact lists that overflow, at once in an eager step and after grow() when the step is captured.

    Either way the cubes come to rest without an intersection, and a captured step sets the overflow bit.
    """
    from uipc_warp.validation import SurfaceChecker  # noqa: PLC0415

    # converged tightly, so that the two runs below agree to rounding
    tight = {"newton_velocity_tolerance": 1e-6, "pcg_tolerance": 1e-12, "newton_semi_implicit": False}
    model = _stacking_cubes(device)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**tight))
    solver._make_engine(_TINY_LISTS)
    first = solver._engine
    checker = SurfaceChecker.from_engine(solver._engine)
    s0, s1 = model.state(), model.state()
    hits = 0
    for _ in range(30):
        solver.step(s0, s1, None, None, 0.01)
        s0, s1 = s1, s0
        hits += checker.intersections(solver._engine.vm.x)
    test.assertEqual(hits, 0)
    test.assertIs(solver._engine, first)  # grown in place
    test.assertGreater(_active_slots(solver)[0], 1)  # the point-triangle list grew from _TINY_LISTS's one pair
    eager = s0.particle_q.numpy()

    model = _stacking_cubes(device)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**tight))
    solver._make_engine(_TINY_LISTS)
    first = solver._engine
    observables = solver.observables({solver.ObservableKind.STATUS})
    states = [model.state(), model.state()]

    def capture():
        graphs = []
        for a in range(2):
            with wp.ScopedCapture(device=device) as cap:
                solver.step(states[a], states[1 - a], None, None, 0.01, observables=observables)
            graphs.append(cap.graph)
        return graphs

    graphs = capture()
    overflows, hits, a = 0, 0, 0
    for _ in range(30):
        wp.capture_launch(graphs[a])
        if overflows == 0 and int(observables.status.numpy()[-1]) & newton.solvers.SolverUIPC.StatusBits.OVERFLOW:
            with test.assertRaisesRegex(RuntimeError, "OVERFLOW"):  # without grow=True an overflow is a failure
                solver.check_status(observables)
        if solver.check_status(observables, grow=True):
            # the step ran without some pairs and the lists were grown: step again from the same input state
            overflows += 1
            graphs = capture()
            wp.capture_launch(graphs[a])
            test.assertFalse(solver.check_status(observables))
        hits += checker.intersections(solver._engine.vm.x)
        a = 1 - a
    test.assertGreater(overflows, 0)
    test.assertEqual(hits, 0)
    test.assertIs(solver._engine, first)  # grown in place
    # the captured steps, grown and repeated, take the eager steps' path
    np.testing.assert_allclose(states[a].particle_q.numpy(), eager, rtol=0.0, atol=1e-6)


def test_failed_enlargement_loses_the_solve(test, device):
    """Raise when enlarging overflowing contact lists fails, until notify_model_changed builds the solve again.

    The stacking cubes step with point-triangle lists of one pair, which their first contact overflows. When
    ``engine.grow()`` raises (simulated allocation failure), the step raises that error and marks the solve as lost:
    every subsequent ``step()``, ``grow()`` and ``check_status()`` raises RuntimeError rather than silently doing
    nothing, until ``notify_model_changed`` builds the solve again.
    """
    tight = {"newton_velocity_tolerance": 1e-6, "pcg_tolerance": 1e-12, "newton_semi_implicit": False}
    model = _stacking_cubes(device)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**tight))
    solver._make_engine(_TINY_LISTS)
    observables = solver.observables({solver.ObservableKind.STATUS})
    s0, s1 = model.state(), model.state()
    with mock.patch.object(
        solver._engine, "grow", side_effect=RuntimeError("Failed to allocate the contact lists (simulated)")
    ):
        for _ in range(30):
            try:
                solver.step(s0, s1, None, None, 0.01)
            except RuntimeError as e:
                test.assertIn("simulated", str(e))
                break
            s0, s1 = s1, s0
        else:
            test.fail("no step overflowed its lists")
    for _ in range(2):
        with test.assertRaisesRegex(RuntimeError, "SolverUIPC has no solve"):
            solver.step(s0, s1, None, None, 0.01)
    with test.assertRaisesRegex(RuntimeError, "SolverUIPC has no solve"):
        solver.grow()
    with test.assertRaisesRegex(RuntimeError, "SolverUIPC has no solve"):
        solver.check_status(observables)
    solver.notify_model_changed(0)  # any notification builds the solve again
    s1.particle_q.zero_()
    solver.step(s0, s1, None, None, 0.01)
    test.assertGreater(float(np.abs(s1.particle_q.numpy()).max()), 0.0)


def test_teleport_equals_fresh_solver(test, device):
    """Continue from a state written between graph replays as a solver started from it does."""
    tight = {"newton_velocity_tolerance": 1e-6, "pcg_tolerance": 1e-12, "newton_semi_implicit": False}

    def scene():
        builder = newton.ModelBuilder()
        builder.add_soft_grid(
            pos=wp.vec3(-0.25, -0.05, 0.002),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0, 0.0, 0.0),
            dim_x=2,
            dim_y=2,
            dim_z=2,
            cell_x=0.05,
            cell_y=0.05,
            cell_z=0.05,
            density=1000.0,
            k_mu=3.4e4,
            k_lambda=1.6e5,
            k_damp=0.0,
        )
        _box_body(builder, (0.2, 0.0, 0.1005), (0.1, 0.1, 0.1))
        builder.add_ground_plane()
        return builder.finalize(device=device)

    model = scene()
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**tight))
    s0, s1 = model.state(), model.state()
    solver.step(s0, s1, None, None, 0.01)
    s0, s1 = s1, s0
    with wp.ScopedCapture(device=device) as capture:
        solver.step(s0, s1, None, None, 0.01)
        solver.step(s1, s0, None, None, 0.01)
    for _ in range(3):
        wp.capture_launch(capture.graph)
    # move both bodies up and give them a velocity: the soft cube falls back onto the ground, the box spins
    q, qd = s0.particle_q.numpy(), s0.particle_qd.numpy()
    q[:, 2] += 0.03
    qd[:] = (0.2, 0.0, -0.1)
    bq, bqd = s0.body_q.numpy(), s0.body_qd.numpy()
    bq[0, 2] += 0.02
    bqd[0] = (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    for array, value in ((s0.particle_q, q), (s0.particle_qd, qd), (s0.body_q, bq), (s0.body_qd, bqd)):
        array.assign(value)
    teleported = []
    for _ in range(8):
        wp.capture_launch(capture.graph)
        teleported.append((s0.particle_q.numpy(), s0.body_q.numpy()))

    model = scene()
    fresh = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**tight))
    f0, f1 = model.state(), model.state()
    for array, value in ((f0.particle_q, q), (f0.particle_qd, qd), (f0.body_q, bq), (f0.body_qd, bqd)):
        array.assign(value)
    for k in range(16):
        fresh.step(f0, f1, None, None, 0.01)
        f0, f1 = f1, f0
        if k % 2:
            np.testing.assert_allclose(teleported[k // 2][0], f0.particle_q.numpy(), rtol=0.0, atol=1e-6)
            np.testing.assert_allclose(teleported[k // 2][1], f0.body_q.numpy(), rtol=0.0, atol=1e-6)


def test_reset_sets_the_state_back(test, device):
    """Set the state back to the model's on reset, per StateFlags and world mask, as SolverVBD and SolverMuJoCo do.

    Three worlds, each a falling box, a pendulum on a revolute joint and a falling particle, take 10 BDF2 steps. A reset
    that selects world 1 with BODY_Q sets world 1's body poses back to the model's and leaves everything else as the
    steps left it; so do BODY_QD, PARTICLE_Q, PARTICLE_QD, JOINT_Q and JOINT_QD for theirs, and flags=0 sets nothing.
    A reset of every world and every attribute (the defaults) starts the episode anew: the next 10 steps equal those of
    a new solver from the model's state, to 1e-6, the BDF2 history started anew too.
    """
    builder = newton.ModelBuilder()
    for _ in range(3):
        builder.begin_world()
        box = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()))
        builder.add_shape_box(box, hx=0.05, hy=0.05, hz=0.05)
        link = builder.add_link(xform=wp.transform(wp.vec3(1.2, 0.0, 1.0), wp.quat_identity()))
        builder.add_shape_box(link, hx=0.05, hy=0.05, hz=0.05)
        joint = builder.add_joint_revolute(
            -1, link, axis=newton.Axis.Y, parent_xform=wp.transform(wp.vec3(1.0, 0.0, 1.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(-0.2, 0.0, 0.0), wp.quat_identity()),
        )  # fmt: skip
        builder.add_articulation([joint])
        builder.add_particle(wp.vec3(2.0, 0.0, 1.0), wp.vec3(0.1, 0.0, 0.0), 0.01, radius=0.01)
        builder.end_world()
    model = builder.finalize(device=device)
    config = newton.solvers.SolverUIPC.Config(integrator="bdf2", **_TIGHT_ROTATIONS)

    def run(solver, state, steps):
        s0, s1 = state, model.state()
        out = []
        for _ in range(steps):
            solver.step(s0, s1, None, None, 0.01)
            s0, s1 = s1, s0
            out.append(np.concatenate([s0.body_q.numpy().reshape(-1), s0.particle_q.numpy().reshape(-1)]))
        return np.array(out), s0

    solver = newton.solvers.SolverUIPC(model, config)
    _, stepped = run(solver, model.state(), 10)
    names = ("body_q", "body_qd", "particle_q", "particle_qd", "joint_q", "joint_qd")
    after = {name: getattr(stepped, name).numpy() for name in names}
    default = {name: getattr(model, name).numpy() for name in names}
    joint_world = model.joint_world.numpy()
    world = {  # the world of every row
        "body_q": model.body_world.numpy(),
        "particle_q": model.particle_world.numpy(),
        "joint_q": np.repeat(joint_world, np.diff(model.joint_q_start.numpy())),
        "joint_qd": np.repeat(joint_world, np.diff(model.joint_qd_start.numpy())),
    }
    world["body_qd"], world["particle_qd"] = world["body_q"], world["particle_q"]
    for name in names:  # every attribute has moved, in every world
        for w in range(3):
            rows = world[name] == w
            test.assertGreater(np.abs(after[name][rows] - default[name][rows]).max(), 1e-3, f"{name} of world {w}")
    mask = wp.array([False, True, False, False], dtype=wp.bool, device=device)
    flags = newton.StateFlags
    for flag, reset in (
        (flags.BODY_Q, {"body_q"}),
        (flags.BODY_QD, {"body_qd"}),
        (flags.PARTICLE_Q, {"particle_q"}),
        (flags.PARTICLE_QD, {"particle_qd"}),
        (flags.JOINT_Q, {"joint_q"}),
        (flags.JOINT_QD, {"joint_qd"}),
        (0, set()),
    ):
        with test.subTest(flags=int(flag)):
            state = model.state()
            for name in names:
                getattr(state, name).assign(after[name])
            solver.reset(state, world_mask=mask, flags=flag)
            for name in names:
                got, rows = getattr(state, name).numpy(), world[name] == 1
                expected = after[name].copy()
                if name in reset:
                    expected[rows] = default[name][rows]
                np.testing.assert_array_equal(got, expected, err_msg=name)

    state = model.state()
    for name in names:
        getattr(state, name).assign(after[name])
    solver.reset(state)
    for name in names:
        np.testing.assert_array_equal(getattr(state, name).numpy(), default[name], err_msg=name)
    again, _ = run(solver, state, 10)
    fresh, _ = run(newton.solvers.SolverUIPC(model, config), model.state(), 10)
    np.testing.assert_allclose(again, fresh, rtol=0.0, atol=1e-6)


def test_reset_inside_captured_graph(test, device):
    """Discard the last step's contact friction with a reset captured before every step.

    A cube sliding at 1 m/s on the ground then keeps its speed, as a solver started anew every step would. A mask that
    selects no world with content leaves the steps as they are without a reset: friction slows the cube.
    """
    g, mu, v0, dt = 9.81, 0.5, 1.0, 0.01
    runs = {}
    for case in ("all", "global world", "world 0 only", "none"):
        builder = newton.ModelBuilder()
        builder.add_soft_grid(
            pos=wp.vec3(-0.05, -0.05, 0.004),
            rot=wp.quat_identity(),
            vel=wp.vec3(v0, 0.0, 0.0),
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
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=mu))
        model = builder.finalize(device=device)
        model.soft_contact_mu = mu  # the pair's friction is the mean of the two
        # entries [world 0, global world -1]: without begin_world everything is global
        mask = {
            "all": None,
            "global world": wp.array([False, True], dtype=wp.bool, device=device),
            "world 0 only": wp.array([True, False], dtype=wp.bool, device=device),
        }.get(case)
        solver = newton.solvers.SolverUIPC(
            model, newton.solvers.SolverUIPC.Config(newton_velocity_tolerance=1e-4, newton_semi_implicit=False)
        )
        s0, s1 = model.state(), model.state()
        for _ in range(4):  # in contact, with friction pairs
            solver.step(s0, s1, None, None, dt)
            s0, s1 = s1, s0
        with wp.ScopedCapture(device=device) as capture:
            for a, b in ((s0, s1), (s1, s0)):
                if case != "none":
                    solver.reset(a, world_mask=mask, flags=0)
                solver.step(a, b, None, None, dt)
        m = model.particle_mass.numpy()
        v_start = m @ s0.particle_qd.numpy()[:, 0] / m.sum()  # the centre of mass's
        for _ in range(5):
            wp.capture_launch(capture.graph)
        runs[case] = (m @ s0.particle_qd.numpy()[:, 0] / m.sum() - v_start, s0.particle_q.numpy())
    for case in ("all", "global world"):
        test.assertLess(abs(runs[case][0]), 1e-3 * mu * g * 10 * dt, case)
    test.assertLess(runs["none"][0], -0.5 * mu * g * 10 * dt)
    np.testing.assert_allclose(runs["world 0 only"][1], runs["none"][1], rtol=0.0, atol=1e-6)


def _hanging_cloth(device):
    """A 32 x 32 cloth of 1 cm cells hanging from its top edge, without contact."""
    builder = newton.ModelBuilder()
    builder.add_cloth_grid(
        pos=wp.vec3(0.0, 0.0, 1.0), rot=wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.5 * np.pi),
        vel=wp.vec3(0.0, 0.0, 0.0), dim_x=32, dim_y=32, cell_x=0.01, cell_y=0.01, mass=1.0e-4,
        tri_ke=1.0e4, tri_ka=1.0e4, tri_kd=0.0, edge_ke=1.0e-3, edge_kd=0.0, fix_top=True,
    )  # fmt: skip
    return builder.finalize(device=device)


def test_graph_outdated_after_long_solves(test, device):
    """Return True from graph_outdated() after long PCG solves and keep the PCG loop after short ones.

    graph_outdated() gives the engine the Newton and PCG iterations of the captured steps replayed since it was last
    called (libuipc-warp's SimEngine.graph_outdated, whose choice of the PCG loop its own tests hold). A cloth hanging
    from its top edge, solved to 1e-12, takes about 270 PCG iterations per Newton iteration: the first call after
    replays returns True, a second call False, and the steps captured from then on, with the other loop, end where the
    steps of the old graph end, to 1e-6. A soft cube falling freely, solved to 1e-3, takes fewer than 128, and the loop
    stays.
    """
    import uipc_warp  # noqa: PLC0415

    for long in (True, False):
        with test.subTest(long_solves=long):
            if long:
                model = _hanging_cloth(device)
            else:
                model = _soft_cube(device, height=0.5, ground=False)
            outdated = long
            args = {"pcg_tolerance": 1e-12 if long else 1e-3, "newton_velocity_tolerance": 1e-4}
            s0, s1 = model.state(), model.state()
            newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**args)).step(
                s0, s1, None, None, 0.01
            )  # loads the kernels
            solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**args))
            test.assertFalse(solver.graph_outdated())  # nothing captured yet
            s0, s1 = model.state(), model.state()
            with wp.ScopedCapture(device=device) as capture:
                solver.step(s0, s1, None, None, 0.01)
                solver.step(s1, s0, None, None, 0.01)
            wp.capture_launch(capture.graph)
            after = (s0.particle_q.numpy(), s0.particle_qd.numpy())
            wp.capture_launch(capture.graph)
            outdated_of = uipc_warp.SimEngine.graph_outdated
            with mock.patch.object(
                uipc_warp.SimEngine, "graph_outdated", autospec=True, side_effect=outdated_of
            ) as asked:
                test.assertEqual(solver.graph_outdated(), outdated)
                test.assertFalse(solver.graph_outdated())  # the counts were taken
            newton_iterations, pcg_iterations = asked.call_args_list[0].kwargs["iterations"]
            test.assertGreater(newton_iterations, 0)  # the four replayed steps' sums
            test.assertEqual(pcg_iterations / newton_iterations > 128, long)
            test.assertEqual(tuple(asked.call_args_list[1].kwargs["iterations"]), (0, 0))
            if outdated:
                old = s0.particle_q.numpy()
                s0.particle_q.assign(after[0])
                s0.particle_qd.assign(after[1])
                with wp.ScopedCapture(device=device) as capture:
                    solver.step(s0, s1, None, None, 0.01)
                    solver.step(s1, s0, None, None, 0.01)
                wp.capture_launch(capture.graph)
                np.testing.assert_allclose(s0.particle_q.numpy(), old, rtol=0.0, atol=1e-6)


def test_graph_outdated_takes_the_engines_guesses(test, device):
    """Hand the engine's guesses to the next capture through graph_outdated() and drop the solver's graph.

    When the engine says that a step captured from now on would hold better guesses of its size ladders or another PCG
    loop (libuipc-warp's SimEngine.graph_outdated, whose ladders and loop its own tests hold), graph_outdated() gives it
    the iterations of the replayed steps and returns True, the engine takes the guesses for the next capture
    (prepare_capture, as libuipc-warp's FrameRunner does before it captures) and the solver drops its own graph of a
    step, which the next eager step captures anew. When the engine says no, it returns False and asks for nothing. The
    engine's answers are given here.
    """
    import uipc_warp  # noqa: PLC0415

    model = _hanging_cloth(device)
    solver = newton.solvers.SolverUIPC(model)
    answers = []
    with (
        mock.patch.object(
            uipc_warp.SimEngine,
            "graph_outdated",
            autospec=True,
            side_effect=lambda engine, iterations=None: answers.pop(0) if answers else False,
        ) as asked,
        mock.patch.object(uipc_warp.SimEngine, "prepare_capture", autospec=True) as prepared,
    ):
        s0, s1 = model.state(), model.state()
        solver.step(s0, s1, None, None, 0.01)  # an eager step: captured as the solver's own graph, which stays
        graph = solver._frame_graph
        test.assertIsNotNone(graph)
        with wp.ScopedCapture(device=device) as capture:
            solver.step(s1, s0, None, None, 0.01)
        wp.capture_launch(capture.graph)
        answers[:] = [True, False]
        test.assertTrue(solver.graph_outdated())
        newton_iterations, pcg_iterations = asked.call_args.kwargs["iterations"]  # the replayed step's
        test.assertGreater(newton_iterations, 0)
        test.assertGreater(pcg_iterations, 0)
        test.assertEqual(prepared.call_count, 1)
        test.assertIsNone(solver._frame_graph)
        test.assertFalse(solver.graph_outdated())
        test.assertEqual(prepared.call_count, 1)
        solver.step(s0, s1, None, None, 0.01)
        test.assertIsNotNone(solver._frame_graph)
        test.assertIsNot(solver._frame_graph, graph)


def test_default_control_is_built_once(test, device):
    """Build the model's default Control once, and again when the model holds other input arrays.

    step(control=None) builds the model's Control once, not at every step, and again when the model holds other arrays
    for the inputs the solver reads (here joint_f, which then drives a hinge).
    """
    model, state, _ = _hinged(device)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**_CONVERGED))
    built = []
    control = model.control

    def counted(*args, **kwargs):
        built.append(1)
        return control(*args, **kwargs)

    model.control = counted
    try:
        s0, s1 = state, model.state()
        for _ in range(3):
            solver.step(s0, s1, None, None, 0.01)
            s0, s1 = s1, s0
        test.assertEqual(len(built), 1)
        test.assertAlmostEqual(float(s0.joint_q.numpy()[0]), 0.0, delta=1e-7)
        model.joint_f = wp.array([2.0], dtype=wp.float32, device=device)
        solver.step(s0, s1, None, None, 0.01)
        test.assertEqual(len(built), 2)
        test.assertGreater(float(s1.joint_q.numpy()[0]), 0.0)
    finally:
        del model.control


def test_notify_updates_gravity_and_inertia_in_place(test, device):
    """Apply gravity, mass and inertia changed after a capture in its replays.

    A box is under a constant force and torque, next to a particle: their accelerations follow the new gravity and the
    box's doubled mass and inertia without a new capture.
    """
    builder = newton.ModelBuilder()
    builder.add_particle(wp.vec3(0.0, 1.0, 1.0), wp.vec3(0.0, 0.0, 0.0), 0.5)
    b = _box_body(builder, (0.0, 0.0, 1.0), (0.1, 0.05, 0.08))
    model = builder.finalize(device=device)
    # libuipc's body stiffness, for the rigid closed form (see test_external_forces_match_closed_form)
    solver = newton.solvers.SolverUIPC(
        model,
        newton.solvers.SolverUIPC.Config(
            newton_velocity_tolerance=1e-6, pcg_tolerance=1e-12, newton_semi_implicit=False, body_stiffness=1.0e8
        ),
    )
    m = float(model.body_mass.numpy()[b])
    I_zz = float(model.body_inertia.numpy()[b][2, 2])
    wrench = np.array([[2.0 * m, 0.0, 0.0, 0.0, 0.0, I_zz]], np.float32)  # 2 m/s^2, 1 rad/s^2
    s0, s1 = model.state(), model.state()
    for s in (s0, s1):
        s.body_f.assign(wrench)
    solver.step(s0, s1, None, None, 0.01)
    s0, s1 = s1, s0
    with wp.ScopedCapture(device=device) as capture:
        solver.step(s0, s1, None, None, 0.01)
        solver.step(s1, s0, None, None, 0.01)

    def accelerations():
        """(particle, body linear, body angular) accelerations of a replay from its velocities."""
        before = (s0.particle_qd.numpy()[0], s0.body_qd.numpy()[b])
        wp.capture_launch(capture.graph)
        after = (s0.particle_qd.numpy()[0], s0.body_qd.numpy()[b])
        return (
            (after[0] - before[0]) / 0.02,
            (after[1][:3] - before[1][:3]) / 0.02,
            (after[1][3:] - before[1][3:]) / 0.02,
        )

    # float32 velocities over two steps resolve accelerations to about 1e-6; the near-rigid rotation is within
    # 1e-5 of the rigid one (measured)
    g = np.array([0.0, 0.0, -9.81])
    a_p, a_b, alpha = accelerations()
    np.testing.assert_allclose(a_p, g, atol=1e-5)
    np.testing.assert_allclose(a_b, g + np.array([2.0, 0.0, 0.0]), atol=1e-5)
    np.testing.assert_allclose(alpha, [0.0, 0.0, 1.0], atol=1e-4)

    model.set_gravity((1.0, 0.0, -3.0))
    for name in ("body_mass", "body_inertia"):
        getattr(model, name).assign(2.0 * getattr(model, name).numpy())
    for name in ("body_inv_mass", "body_inv_inertia"):
        getattr(model, name).assign(0.5 * getattr(model, name).numpy())
    solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES | newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
    g = np.array([1.0, 0.0, -3.0])
    a_p, a_b, alpha = accelerations()
    np.testing.assert_allclose(a_p, g, atol=1e-5)
    np.testing.assert_allclose(a_b, g + np.array([1.0, 0.0, 0.0]), atol=1e-5)
    np.testing.assert_allclose(alpha, [0.0, 0.0, 0.5], atol=1e-4)


def test_notify_new_masses_without_joints(test, device):
    """Take new masses in place in a model of bodies without joints.

    The bodies are links that no joint holds: a box built with add_link, given twice its mass and inertia, falls as
    before (gravity does not depend on the mass) and the engine holds the new dyadic mass.
    """
    builder = newton.ModelBuilder()
    b = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()))
    builder.add_shape_box(b, hx=0.1, hy=0.1, hz=0.1)
    model = builder.finalize(device=device)
    test.assertEqual(model.joint_count, 0)
    solver = newton.solvers.SolverUIPC(
        model, newton.solvers.SolverUIPC.Config(newton_velocity_tolerance=1e-5, pcg_tolerance=1e-12)
    )
    mass = float(model.body_mass.numpy()[b])
    model.body_mass.assign(2.0 * model.body_mass.numpy())
    model.body_inertia.assign(2.0 * model.body_inertia.numpy())
    model.body_inv_mass.assign(0.5 * model.body_inv_mass.numpy())
    solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
    test.assertAlmostEqual(float(solver._dyadic[0][b]), 2.0 * mass, places=5)
    traj = _run(model, solver, 10, field="body_q")
    k = np.arange(1, 11)
    np.testing.assert_allclose(traj[:, b, 2], 1.0 - 9.81 * 0.01**2 * k * (k + 1) / 2.0, atol=1e-5)


def test_notify_new_particle_masses(test, device):
    """Rebuild the solve with new particle masses reported through MODEL_PROPERTIES.

    A coupled solver gives its proxy particles their masses this way. A particle pushed up by particle_f = 10 N, its
    mass doubled from 1 kg to 2 kg, accelerates at 10 / 2 - 9.81 m/s^2 in implicit Euler's steps (with 1 kg it would
    rise), and the same notification without a new mass keeps the solve.
    """
    builder = newton.ModelBuilder()
    builder.add_particle(wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0, 0.0, 0.0), mass=1.0, radius=0.01)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(
        model, newton.solvers.SolverUIPC.Config(newton_velocity_tolerance=1e-5, pcg_tolerance=1e-12)
    )
    engine = solver._engine
    solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)
    test.assertIs(solver._engine, engine)  # nothing new: the same solve
    model.particle_mass.assign(np.array([2.0], np.float32))
    model.particle_inv_mass.assign(np.array([0.5], np.float32))
    solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)
    test.assertIsNot(solver._engine, engine)
    s0, s1 = model.state(), model.state()
    z = []
    for _ in range(10):
        s0.particle_f.assign(np.array([[0.0, 0.0, 10.0]], np.float32))
        solver.step(s0, s1, None, None, 0.01)
        s0, s1 = s1, s0
        z.append(float(s0.particle_q.numpy()[0, 2]))
    k = np.arange(1, 11)
    np.testing.assert_allclose(z, 1.0 + (10.0 / 2.0 - 9.81) * 0.01**2 * k * (k + 1) / 2.0, atol=1e-5)


def _beam_cloth_particle(device):
    """A soft beam of four 5 cm cells fixed at its left face, a 6 x 6 cloth of 1 cm cells fixed at its left edge and a
    free particle, apart and without contact, sagging and falling under gravity."""
    builder = newton.ModelBuilder()
    builder.add_soft_grid(
        pos=wp.vec3(0.0, 0.0, 1.0), rot=wp.quat_identity(), vel=wp.vec3(0.0, 0.0, 0.0), dim_x=4, dim_y=1, dim_z=1,
        cell_x=0.05, cell_y=0.05, cell_z=0.05, density=1000.0, k_mu=3.4e4, k_lambda=1.6e5, k_damp=0.0, fix_left=True,
    )  # fmt: skip
    builder.add_cloth_grid(
        pos=wp.vec3(0.0, 1.0, 1.0), rot=wp.quat_identity(), vel=wp.vec3(0.0, 0.0, 0.0), dim_x=6, dim_y=6,
        cell_x=0.01, cell_y=0.01, mass=1.0e-4, tri_ke=1.0e2, tri_ka=1.0e2, tri_kd=0.0, edge_ke=1.0e-3, edge_kd=0.0,
        fix_left=True,
    )  # fmt: skip
    builder.add_particle(wp.vec3(2.0, 0.0, 1.0), wp.vec3(0.0, 0.0, 0.0), mass=1.0e-2, radius=0.01)
    return builder.finalize(device=device)


def test_notify_takes_element_arrays_changed_in_place(test, device):
    """Compare element materials, rest shapes and particle flags at every notification and rebuild on a change.

    Newton has no flag of its own for the materials and rest shapes of tetrahedra, triangles and hinges or for the
    particles' flags. Each changed in place (stiffer tetrahedra and hinges, a softer membrane, smaller rest shapes,
    other rest angles, a particle no longer ACTIVE), a notification of an unrelated flag builds the solve again, and the
    next steps equal those of a new solver on the changed model, where they leave the steps of the unchanged one. With
    nothing changed the notification keeps the solve.
    """

    def scaled(factor, columns=None):
        def change(values):
            if columns is None:
                return values * factor
            values[:, columns] *= factor
            return values

        return change

    def inactive(flags):
        flags[-1] &= ~int(newton.ParticleFlags.ACTIVE)
        return flags

    changes = {
        "tet_materials": scaled(100.0, [0, 1]),
        "tet_poses": scaled(1.1),
        "tri_materials": scaled(0.01, [0, 1]),
        "tri_poses": scaled(1.1),
        "edge_bending_properties": scaled(1.0e3, [0]),
        "edge_rest_angle": lambda angles: angles + 0.3,
        "particle_flags": inactive,
    }
    options = {"newton_velocity_tolerance": 1e-5, "pcg_tolerance": 1e-12, "newton_semi_implicit": False}

    def run(model, solver):
        return _steps(model, solver, model.state(), 15, 0.01, None, lambda s: s.particle_q.numpy().copy())[0]

    unchanged = _beam_cloth_particle(device)
    before = run(unchanged, newton.solvers.SolverUIPC(unchanged, newton.solvers.SolverUIPC.Config(**options)))
    for name, change in changes.items():
        with test.subTest(name):
            model = _beam_cloth_particle(device)
            solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**options))
            engine = solver._engine
            solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
            test.assertIs(solver._engine, engine)  # nothing changed: the same solve
            array = getattr(model, name)
            array.assign(change(array.numpy()))
            solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
            test.assertIsNot(solver._engine, engine)
            notified = run(model, solver)
            fresh = run(model, newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**options)))
            tol = 4.0 * float(np.finfo(np.float32).eps)
            np.testing.assert_allclose(notified, fresh, rtol=tol, atol=tol)
            test.assertGreater(np.abs(fresh - before).max(), 1e-4)


def test_gravity_per_world(test, device):
    """Apply each world's gravity to its particles and bodies, also after a capture.

    A global particle and body fall with the global world's gravity (the last entry of Model.gravity) and a particle and
    body of world 0 with world 0's, as implicit Euler from rest. New gravities of both worlds, set with set_gravity and
    notify_model_changed(MODEL_PROPERTIES) after a capture, take effect in its next replays.
    """
    dt = 0.01
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -2.0))  # the global world's
    bodies, particles = [], []
    for local in (False, True):
        if local:
            builder.begin_world(gravity=(0.0, 0.0, -5.0))
        x = 1.0 if local else 0.0
        particles.append(builder.add_particle(wp.vec3(x, 0.0, 1.0), wp.vec3(0.0, 0.0, 0.0), 1.0, radius=0.01))
        bodies.append(_box_body(builder, (x + 0.5, 0.0, 1.0), (0.05, 0.05, 0.05)))
        if local:
            builder.end_world()
    model = builder.finalize(device=device)
    np.testing.assert_array_equal(model.particle_world.numpy(), [-1, 0])
    np.testing.assert_array_equal(model.body_world.numpy(), [-1, 0])
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**_TIGHT))
    rows = [*particles, *solver._scene.layout().body_base[bodies]]  # the engine rows of their positions
    x = np.concatenate([model.particle_q.numpy()[particles], model.body_q.numpy()[bodies, :3]]).astype(np.float64)
    v = np.zeros_like(x)

    def check(gravity, steps):
        """Implicit Euler from the last state with the gravity of each entity's world, against the solver's."""
        nonlocal x, v
        g = np.array([gravity[-1], gravity[0], gravity[-1], gravity[0]])
        for _ in range(steps):
            v = v + g * dt
            x = x + v * dt
        np.testing.assert_allclose(solver._engine.positions()[rows], x, rtol=0.0, atol=1e-6)

    s0, s1 = model.state(), model.state()
    solver.step(s0, s1, None, None, dt)
    check({-1: (0.0, 0.0, -2.0), 0: (0.0, 0.0, -5.0)}, 1)
    with wp.ScopedCapture(device=device) as capture:
        solver.step(s1, s0, None, None, dt)
        solver.step(s0, s1, None, None, dt)
    for _ in range(2):
        wp.capture_launch(capture.graph)
    check({-1: (0.0, 0.0, -2.0), 0: (0.0, 0.0, -5.0)}, 4)
    model.set_gravity((1.0, 0.0, -3.0), world=-1)
    model.set_gravity((0.0, 2.0, -1.0), world=0)
    solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)
    for _ in range(2):
        wp.capture_launch(capture.graph)
    check({-1: (1.0, 0.0, -3.0), 0: (0.0, 2.0, -1.0)}, 4)


@requires("uipc_warp")
class TestSolverUIPCStep(unittest.TestCase):
    """How a step ends and what carries from one step to the next: status, overflow, state, reset, model changes."""


devices = get_cuda_test_devices()
for name, func in (
    ("test_contact_at_start_fails", test_contact_at_start_fails),
    ("test_check_status", test_check_status),
    ("test_status_bits_of_a_later_libuipc_warp", test_status_bits_of_a_later_libuipc_warp),
    ("test_pcg_limit_warns_and_invalid_stitch_fails", test_pcg_limit_warns_and_invalid_stitch_fails),
    ("test_default_d_hat_follows_small_features", test_default_d_hat_follows_small_features),
    ("test_default_d_hat_follows_small_free_particles", test_default_d_hat_follows_small_free_particles),
    ("test_d_hat_per_shape", test_d_hat_per_shape),
    ("test_small_part_leaves_d_hat_of_others", test_small_part_leaves_d_hat_of_others),
    ("test_shape_gap_is_not_d_hat", test_shape_gap_is_not_d_hat),
    ("test_d_hat_per_world", test_d_hat_per_world),
    ("test_cloth_takes_one_d_hat", test_cloth_takes_one_d_hat),
    ("test_stacked_cloth_below_its_d_hat_falls_together", test_stacked_cloth_below_its_d_hat_falls_together),
    ("test_stacked_cloth_inside_default_d_hat_falls_together", test_stacked_cloth_inside_default_d_hat_falls_together),
    ("test_default_d_hat_stays_below_start_gaps", test_default_d_hat_stays_below_start_gaps),
    ("test_start_gaps_bound_the_smaller_side_of_a_pair", test_start_gaps_bound_the_smaller_side_of_a_pair),
    (
        "test_default_tolerances_slide_with_friction_as_converged",
        test_default_tolerances_slide_with_friction_as_converged,
    ),
    ("test_overflow_grows", test_overflow_grows),
    ("test_failed_enlargement_loses_the_solve", test_failed_enlargement_loses_the_solve),
    ("test_teleport_equals_fresh_solver", test_teleport_equals_fresh_solver),
    ("test_reset_sets_the_state_back", test_reset_sets_the_state_back),
    ("test_reset_inside_captured_graph", test_reset_inside_captured_graph),
    ("test_notify_updates_gravity_and_inertia_in_place", test_notify_updates_gravity_and_inertia_in_place),
    ("test_notify_new_masses_without_joints", test_notify_new_masses_without_joints),
    ("test_notify_new_particle_masses", test_notify_new_particle_masses),
    ("test_notify_takes_element_arrays_changed_in_place", test_notify_takes_element_arrays_changed_in_place),
    ("test_gravity_per_world", test_gravity_per_world),
    ("test_graph_outdated_after_long_solves", test_graph_outdated_after_long_solves),
    ("test_graph_outdated_takes_the_engines_guesses", test_graph_outdated_takes_the_engines_guesses),
    ("test_default_control_is_built_once", test_default_control_is_built_once),
):
    add_function_test(TestSolverUIPCStep, name, func, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
