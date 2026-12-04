# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""SolverUIPC's kinematic_motion="aim": kinematic bodies moved inside the step toward their aims."""

import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton.tests.uipc._fixtures import _TIGHT, _box_body
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, requires


def _pusher(device, kinematic_motion, d_hat=0.005, steps=12, capture=False):
    """A kinematic box that moves 3 d_hat along x in every step of 0.01 s toward a box of 1 kg 2 cm ahead of it, which
    starts 0.5 mm above the ground's barrier (d_hat + 0.5 mm above the ground) and falls onto it, the pusher's pose and
    twist written into state_in before every step as Newton's kinematic bodies take them. Returns the pusher's and the
    box's x after every step, the edge-triangle crossings of every step, the status bits of every step, the step that
    raised, if one did, and the solver."""
    from uipc_warp.validation import SurfaceChecker  # noqa: PLC0415

    z = 0.05 + d_hat + 5.0e-4
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    box = _box_body(builder, (0.0, 0.0, z), (0.05, 0.05, 0.05))
    pusher = builder.add_body(xform=wp.transform(wp.vec3(-0.12, 0.0, z), wp.quat_identity()), is_kinematic=True)
    builder.add_shape_box(pusher, hx=0.05, hy=0.05, hz=0.05)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(
        model, newton.solvers.SolverUIPC.Config(contact_d_hat=d_hat, kinematic_motion=kinematic_motion)
    )
    observables = solver.observables({solver.ObservableKind.STATUS})
    checker = SurfaceChecker.from_engine(solver._engine)
    dt, speed = 0.01, 3.0 * d_hat / 0.01
    s0, s1 = model.state(), model.state()
    xs, crossings, bits, raised = [], [], [], None

    def prescribe(state, k):
        q, qd = state.body_q.numpy(), state.body_qd.numpy()
        q[pusher, :3] = (-0.12 + speed * k * dt, 0.0, z)
        qd[pusher] = (speed, 0.0, 0.0, 0.0, 0.0, 0.0)
        state.body_q.assign(q)
        state.body_qd.assign(qd)

    graph = None
    for k in range(steps):
        prescribe(s0, k)
        try:
            if not capture or k == 0:  # the first step loads the kernels
                solver.step(s0, s1, None, None, dt, observables=observables)
            else:
                if graph is None:
                    with wp.ScopedCapture(device=device) as cap:
                        solver.step(s0, s1, None, None, dt, observables=observables)
                    graph = cap.graph
                wp.capture_launch(graph)
        except RuntimeError:
            raised = k
            break
        s0.assign(s1)  # the next step starts where this one ended
        xs.append(s0.body_q.numpy()[[pusher, box], 0].copy())
        crossings.append(checker.intersections(solver._engine.vm.x))
        bits.append(int(np.bitwise_or.reduce(observables.status.numpy())))
    return np.array(xs).reshape(-1, 2), crossings, bits, raised, solver


def test_kinematic_pusher_is_swept(test, device):
    """Drive a box across the ground with a kinematic pusher under kinematic_motion="aim" without crossings.

    This is the acceptance test of kinematic aims: a kinematic box that moves three times d_hat in every step drives a
    box across the ground. With kinematic_motion="aim" no edge crosses a triangle in any step, no status bit is set, the
    box stays ahead of the pusher, a face apart at most, and is carried 10 cm. With kinematic_motion="jump", the
    negative control, the pusher lands inside the box: a step fails, or edges cross, or the box ends behind it.
    """
    xs, crossings, bits, raised, _ = _pusher(device, "aim")
    test.assertIsNone(raised)
    test.assertEqual(sum(crossings), 0)
    test.assertEqual(bits, [0] * len(bits))
    gap = xs[:, 1] - xs[:, 0] - 0.1  # the faces' distance
    test.assertGreater(gap.min(), 0.0)
    test.assertGreater(xs[-1, 1], 0.1)
    np.testing.assert_allclose(xs[-1, 0], -0.12 + 12 * 0.015, atol=1e-3)  # the pusher kept to its path
    xs, crossings, bits, raised, _ = _pusher(device, "jump")
    failed = (
        raised is not None
        or sum(crossings) > 0
        or any(b & int(newton.solvers.SolverUIPC.StatusBits.FAILED) for b in bits)
    )
    test.assertTrue(failed or (xs[:, 1] - xs[:, 0] - 0.1).min() <= 0.0, (raised, crossings, bits))


def test_kinematic_aims_captured_equal_eager(test, device):
    """Match eager steps with the pusher's steps captured in a graph, to 1e-6 m.

    The captured steps write the pusher's aims with a kernel inside the graph, from the state_in written before every
    replay. They end where eager steps end, to 1e-6 m (the float32 output).
    """
    eager, _, _, _, _ = _pusher(device, "aim", steps=8)
    captured, crossings, bits, raised, _ = _pusher(device, "aim", steps=8, capture=True)
    test.assertIsNone(raised)
    test.assertEqual(sum(crossings), 0)
    test.assertEqual(bits, [0] * len(bits))
    np.testing.assert_allclose(captured, eager, rtol=0.0, atol=1e-6)


def test_kinematic_aims_under_bdf2(test, device):
    """End every BDF2 step of an accelerating, turning kinematic body on its aim, to 1e-9.

    With integrator="bdf2" a kinematic body moved by kinematic_motion="aim" along a path that accelerates and turns
    faster at every step (its pose and twist written into state_in before every step) ends every step on its aim, to
    1e-9: the history of a restart that the solver writes for its rows puts BDF2's prediction on the aim, as implicit
    Euler's is.
    """
    builder = newton.ModelBuilder()
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()), is_kinematic=True)
    builder.add_shape_box(body, hx=0.1, hy=0.05, hz=0.02)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(
        model, newton.solvers.SolverUIPC.Config(kinematic_motion="aim", integrator="bdf2", **_TIGHT)
    )
    base = solver._scene.layout().body_base[body]
    dt, a, alpha = 0.01, 2.0, 30.0
    s0, s1 = model.state(), model.state()
    for k in range(12):
        t = k * dt
        q, qd = s0.body_q.numpy(), s0.body_qd.numpy()
        q[body, :3] = (0.5 * a * t * t, 0.0, 0.5)
        q[body, 3:] = (0.0, 0.0, np.sin(0.25 * alpha * t * t), np.cos(0.25 * alpha * t * t))  # a turn about z
        qd[body] = (a * t, 0.0, 0.0, 0.0, 0.0, alpha * t)
        s0.body_q.assign(q)
        s0.body_qd.assign(qd)
        solver.step(s0, s1, None, None, dt)
        reached = solver._engine.positions()[base : base + 4]
        np.testing.assert_allclose(reached, solver._aim_group.q_aim.numpy()[0:4], rtol=0.0, atol=1e-9)
        s0, s1 = s1, s0


def _platform(device, kinematic_motion, steps, speed=0.5, dt=0.01, load_density=1000.0, platform_density=1000.0):
    """A kinematic platform 4 cm thick, sliding along x at ``speed`` (its pose and twist written into state_in before
    every step), with a box resting on it 2 mm up, under gravity. Returns the solver, the model, the platform, the box
    and the final state."""
    builder = newton.ModelBuilder()
    platform = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), is_kinematic=True)
    builder.add_shape_box(
        platform, hx=0.3, hy=0.3, hz=0.02, cfg=newton.ModelBuilder.ShapeConfig(density=platform_density)
    )
    box = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.072), wp.quat_identity()))
    builder.add_shape_box(box, hx=0.05, hy=0.05, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(density=load_density))
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(
        model, newton.solvers.SolverUIPC.Config(kinematic_motion=kinematic_motion, **_TIGHT)
    )
    s0, s1 = model.state(), model.state()
    for k in range(steps):
        q, qd = s0.body_q.numpy(), s0.body_qd.numpy()
        q[platform, :3] = (speed * k * dt, 0.0, 0.0)
        qd[platform] = (speed, 0.0, 0.0, 0.0, 0.0, 0.0)
        s0.body_q.assign(q)
        s0.body_qd.assign(qd)
        solver.step(s0, s1, None, None, dt)
        s0, s1 = s1, s0
    return solver, model, platform, box, s0


def test_kinematic_platform_carries_a_box(test, device):
    """Carry a resting box by friction on a kinematic platform sliding at 0.5 m/s under kinematic_motion="aim".

    With kinematic_motion="aim", after 40 steps the box moves within eps_velocity of the platform's speed. With the
    jump, friction never sees the platform's motion, and the box stays behind (below 0.05 m/s).
    """
    for mode, check in (("aim", lambda v: abs(v - 0.5) < 0.01), ("jump", lambda v: abs(v) < 0.05)):
        _, _, _, box, state = _platform(device, mode, 40)
        v = float(state.body_qd.numpy()[box, 0])
        test.assertTrue(check(v), f"{mode}: the box moves at {v} m/s")


def test_kinematic_body_lags_under_load(test, device):
    """Rest a loaded kinematic platform below its aim by the sag its soft constraint predicts, to 5%.

    A kinematic platform held still with kinematic_motion="aim" carries a box of weight F. It rests F dt^2 / ((1 + eta)
    m) below its aim, with eta = kinematic_strength_ratio and m its mass, to 5%.
    """
    dt = 1.0 / 60.0
    solver, model, platform, box, _ = _platform(device, "aim", 60, speed=0.0, dt=dt, platform_density=100.0)
    m = float(solver._dyadic[0][platform])
    F = float(model.body_mass.numpy()[box]) * 9.81
    base = solver._scene.layout().body_base[platform]
    sag = -float(solver._engine.positions()[base, 2])
    test.assertAlmostEqual(sag / (F * dt * dt / (101.0 * m)), 1.0, delta=0.05)


def test_left_kinematic_body_stays_on_its_aim(test, device):
    """Hold a loaded kinematic platform that the caller leaves alone at its lag, not lower at every step.

    A kinematic platform held still with kinematic_motion="aim" carries a box of weight F, the caller writing nothing
    after the first step: state_in holds the pose the platform reached, a lag below its aim. Its aim stays where it was
    and the platform rests F dt^2 / ((1 + eta) m) below it, to 5%, after 120 steps as after 60. An aim taken from the
    pose the platform reached sank by that lag at every step, 2.2 mm over 120 steps.
    """
    dt = 1.0 / 60.0
    builder = newton.ModelBuilder()
    platform = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), is_kinematic=True)
    builder.add_shape_box(platform, hx=0.3, hy=0.3, hz=0.02, cfg=newton.ModelBuilder.ShapeConfig(density=100.0))
    box = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.072), wp.quat_identity()))
    builder.add_shape_box(box, hx=0.05, hy=0.05, hz=0.05)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(kinematic_motion="aim", **_TIGHT))
    m = float(solver._dyadic[0][platform])
    F = float(model.body_mass.numpy()[box]) * 9.81
    lag = F * dt * dt / (101.0 * m)
    base = solver._scene.layout().body_base[platform]
    s0, s1 = model.state(), model.state()
    sags = []
    for k in range(120):
        solver.step(s0, s1, None, None, dt)
        s0, s1 = s1, s0
        if k in (59, 119):
            sags.append(-float(solver._engine.positions()[base, 2]))
    for sag in sags:
        test.assertAlmostEqual(sag / lag, 1.0, delta=0.05)


def test_kinematic_root_tracks_its_angle(test, device):
    """Track the joint angle of a kinematic revolute link driven through eval_fk, to 1e-5 rad.

    A kinematic link on a revolute joint to the world is driven through eval_fk at 2 rad/s, with kinematic_motion="aim".
    Its pose ends every step at the joint's angle to 1e-5 rad, and joint_q reports it.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    link = builder.add_link(is_kinematic=True)
    builder.add_shape_box(
        link, xform=wp.transform(wp.vec3(0.3, 0.0, 0.0), wp.quat_identity()), hx=0.2, hy=0.05, hz=0.05
    )
    joint = builder.add_joint_revolute(-1, link, axis=newton.Axis.Z)
    builder.add_articulation([joint])
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(kinematic_motion="aim", **_TIGHT))
    s0, s1 = model.state(), model.state()
    dt, omega = 0.01, 2.0
    for k in range(30):
        s0.joint_q.assign(np.array([omega * k * dt], np.float32))
        s0.joint_qd.assign(np.array([omega], np.float32))
        newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0, body_flag_filter=newton.BodyFlags.KINEMATIC)
        solver.step(s0, s1, None, None, dt)
        s0, s1 = s1, s0
        q = s0.body_q.numpy()[link, 3:7]
        angle = 2.0 * np.arctan2(q[2], q[3])
        test.assertAlmostEqual(angle, omega * (k + 1) * dt, delta=1e-5)
        test.assertAlmostEqual(float(s0.joint_q.numpy()[0]), omega * (k + 1) * dt, delta=1e-5)


def test_frame_stats_count_the_bodies_rewritten(test, device):
    """Count in frame_stats the dynamic bodies whose state a step takes from state_in.

    A kinematic root link turns at 2 rad/s, driven by eval_fk, and a dynamic link hangs from it on a revolute joint
    under gravity. The first step takes the dynamic link from state_in (``new_body_states`` 1; the kinematic root does
    not count). With eval_fk restricted to the kinematic bodies (``body_flag_filter=BodyFlags.KINEMATIC``) no later
    step takes it again (0); eval_fk over the whole chain rewrites the dynamic link from the joint coordinates, the
    float32 rounding of the pose the solver wrote, and the steps take it from state_in, discarding its friction.
    """
    builder = newton.ModelBuilder()
    root = builder.add_link(is_kinematic=True)
    builder.add_shape_box(root, hx=0.05, hy=0.05, hz=0.05)
    child = builder.add_link()
    builder.add_shape_box(child, hx=0.05, hy=0.05, hz=0.05)
    joints = [
        builder.add_joint_revolute(-1, root, axis=newton.Axis.Z),
        builder.add_joint_revolute(
            root, child, axis=newton.Axis.X, parent_xform=wp.transform(wp.vec3(0.0, 0.2, 0.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.3), wp.quat_identity()),
        ),
    ]  # fmt: skip
    builder.add_articulation(joints)
    model = builder.finalize(device=device)
    dt, omega = 0.01, 2.0
    counts = {}
    for name, flags in (("kinematic", newton.BodyFlags.KINEMATIC), ("all", None)):
        solver = newton.solvers.SolverUIPC(model)
        s0, s1 = model.state(), model.state()
        counts[name] = []
        for k in range(20):
            q = s0.joint_q.numpy()
            q[0] = omega * k * dt
            s0.joint_q.assign(q)
            qd = s0.joint_qd.numpy()
            qd[0] = omega
            s0.joint_qd.assign(qd)
            if flags is None:
                newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
            else:
                newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0, body_flag_filter=flags)
            solver.step(s0, s1, None, None, dt)
            s0, s1 = s1, s0
            counts[name].append(solver.frame_stats()["new_body_states"])
    test.assertEqual(counts["kinematic"][0], 1)
    test.assertEqual(counts["kinematic"][1:], [0] * 19)
    test.assertEqual(counts["all"][0], 1)
    test.assertGreater(sum(counts["all"][1:]), 10)


def test_reset_teleports_a_kinematic_body(test, device):
    """Teleport a kinematic body to a new pose after reset() instead of sweeping it through a free box.

    With kinematic_motion="aim" a kinematic body moved by state_in sweeps its way there and pushes a free box in its
    path. After reset() that selects its world, it takes the new pose without sweeping, and the box stays put.
    """

    def run(reset):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        kin = builder.add_body(xform=wp.transform(wp.vec3(-0.3, 0.0, 0.0), wp.quat_identity()), is_kinematic=True)
        builder.add_shape_box(kin, hx=0.05, hy=0.05, hz=0.05)
        box = _box_body(builder, (0.0, 0.0, 0.0), (0.05, 0.05, 0.05))
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(kinematic_motion="aim"))
        s0, s1 = model.state(), model.state()
        solver.step(s0, s1, None, None, 0.01)
        s0, s1 = s1, s0
        q = s0.body_q.numpy()
        q[kin, 0] = 0.3  # beyond the box
        s0.body_q.assign(q)
        if reset:
            solver.reset(s0, wp.array([True, True], dtype=wp.bool, device=device), flags=0)
        solver.step(s0, s1, None, None, 0.01)
        return s1.body_q.numpy()[[kin, box], 0]

    swept, teleported = run(False), run(True)
    test.assertLess(swept[0], 0.3)  # blocked by the box, which it pushes
    test.assertGreater(swept[1], 0.001)
    test.assertAlmostEqual(float(teleported[0]), 0.3, delta=1e-6)
    test.assertEqual(float(teleported[1]), 0.0)


def test_jump_mode_builds_the_engine_of_before(test, device):
    """Build a kinematic body fixed under "jump", and free with a soft transform constraint under "aim".

    kinematic_motion="jump" builds a kinematic body fixed, without a soft transform constraint, with one contact element
    for the shapes of the model, its state_out a copy of state_in. "aim", which the default picks for this model, builds
    it free, with the constraint and the kinematic and static shapes in elements of their own. Invalid options and
    AL-IPC with an explicit "aim" are refused; AL-IPC with the default takes the jump.
    """
    from newton._src.solvers.uipc.contacts import _contact_elements  # noqa: PLC0415

    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    _box_body(builder, (0.0, 0.0, 0.2), (0.05, 0.05, 0.05))
    kin = builder.add_body(xform=wp.transform(wp.vec3(0.5, 0.0, 0.2), wp.quat_identity()), is_kinematic=True)
    builder.add_shape_box(kin, hx=0.05, hy=0.05, hz=0.05)
    model = builder.finalize(device=device)
    jump, aim = (
        newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(kinematic_motion=m)) for m in ("jump", "aim")
    )
    groups = jump._uipc_warp.arrays.constraint_groups
    test.assertIsNone(groups(jump._engine).transform)
    np.testing.assert_array_equal(groups(aim._engine).bodies, [kin])
    for solver, fixed in ((jump, 1), (aim, 0)):
        base = solver._scene.layout().body_base[kin]
        test.assertEqual(int(solver._engine.vm.fixed.numpy()[base]), fixed)
    # jump: the elements of before, one class for the three shapes; aim: a class per motion (dynamic, kinematic,
    # static), the kinematic and the static one apart
    before, moving = _contact_elements(model), _contact_elements(model, aims=True)
    np.testing.assert_array_equal(jump._enabled[1:, 1:], before.enabled[1:, 1:])  # element 0 holds no vertex
    np.testing.assert_array_equal(aim._enabled[1:, 1:], moving.enabled[1:, 1:])
    test.assertEqual(len(before.enabled), 2)
    shape_body = model.shape_body.numpy()
    ground, box_shape, kin_shape = (int(np.flatnonzero(shape_body == b)[0]) for b in (-1, 0, kin))
    e = moving.shape
    test.assertFalse(moving.enabled[e[kin_shape], e[ground]])
    test.assertTrue(moving.enabled[e[kin_shape], e[box_shape]] and moving.enabled[e[box_shape], e[ground]])
    s0, s1 = model.state(), model.state()
    jump.step(s0, s1, None, None, 0.01)
    np.testing.assert_array_equal(s1.body_q.numpy()[kin], s0.body_q.numpy()[kin])
    with test.assertRaisesRegex(ValueError, "kinematic_motion must be one of 'jump', 'aim'"):
        newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(kinematic_motion="slide"))
    with test.assertRaisesRegex(ValueError, "kinematic_strength_ratio"):
        newton.solvers.SolverUIPC(
            model, newton.solvers.SolverUIPC.Config(kinematic_motion="aim", kinematic_strength_ratio=-1.0)
        )
    with test.assertRaisesRegex(NotImplementedError, "kinematic_motion='aim' would move the kinematic body"):
        newton.solvers.SolverUIPC(
            model, newton.solvers.SolverUIPC.Config(contact_constitution="al-ipc", kinematic_motion="aim")
        )
    test.assertEqual(
        newton.solvers.SolverUIPC(
            model, newton.solvers.SolverUIPC.Config(contact_constitution="al-ipc")
        ).config.kinematic_motion,
        "jump",
    )
    test.assertEqual(newton.solvers.SolverUIPC(model).config.kinematic_motion, "aim")


@requires("uipc_warp")
class TestSolverUIPCKinematicAims(unittest.TestCase):
    """kinematic_motion="aim": kinematic bodies moved inside the step toward their aims by libuipc's soft transform
    constraint, swept by the CCD."""


devices = get_cuda_test_devices()
for name, func in (
    ("test_kinematic_pusher_is_swept", test_kinematic_pusher_is_swept),
    ("test_kinematic_aims_captured_equal_eager", test_kinematic_aims_captured_equal_eager),
    ("test_kinematic_aims_under_bdf2", test_kinematic_aims_under_bdf2),
    ("test_kinematic_platform_carries_a_box", test_kinematic_platform_carries_a_box),
    ("test_kinematic_body_lags_under_load", test_kinematic_body_lags_under_load),
    ("test_left_kinematic_body_stays_on_its_aim", test_left_kinematic_body_stays_on_its_aim),
    ("test_kinematic_root_tracks_its_angle", test_kinematic_root_tracks_its_angle),
    ("test_frame_stats_count_the_bodies_rewritten", test_frame_stats_count_the_bodies_rewritten),
    ("test_reset_teleports_a_kinematic_body", test_reset_teleports_a_kinematic_body),
    ("test_jump_mode_builds_the_engine_of_before", test_jump_mode_builds_the_engine_of_before),
):
    add_function_test(TestSolverUIPCKinematicAims, name, func, devices=devices)


def _anchored_pendulum(device, sheet=False):
    """basic_joints' revolute pendulum: an anchor link of density 0 (mass 0, so kinematic) fixed to the world at
    z = 1, and a box of 1000 kg/m^3 hanging from it on a revolute joint about x, released 0.6 rad off the vertical;
    with ``sheet`` also a kinematic body of mass 0 whose only shape is a single triangle, which encloses no volume, and
    a free box of density 0. Returns the model and the pendulum's body."""
    builder = newton.ModelBuilder()
    static = newton.ModelBuilder.ShapeConfig(density=0.0)
    anchor = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()))
    builder.add_shape_box(anchor, hx=0.05, hy=0.05, hz=0.05, cfg=static)
    bob = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.7), wp.quat_identity()))
    builder.add_shape_box(bob, hx=0.03, hy=0.03, hz=0.2)
    fixed = builder.add_joint_fixed(-1, anchor, parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()))
    hinge = builder.add_joint_revolute(
        anchor,
        bob,
        axis=wp.vec3(1.0, 0.0, 0.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.05), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.25), wp.quat_identity()),
    )
    builder.add_articulation([fixed, hinge])
    builder.joint_q[-1] = 0.6
    if sheet:
        b = builder.add_body(xform=wp.transform(wp.vec3(1.0, 0.0, 0.0), wp.quat_identity()), mass=0.0)
        v = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]], np.float32)
        builder.add_shape_mesh(b, mesh=newton.Mesh(v, np.array([0, 1, 2], np.int32)), cfg=static)
        _massless_box(builder, (-1.0, 0.0, 0.0), (0.05, 0.05, 0.05))
    return builder.finalize(device=device), bob


def test_massless_kinematic_bodies_aim_unless_joined(test, device):
    """Move a free kinematic body of mass 0 toward its aims, and keep the jump for one that a joint joins to a body.

    A kinematic body of mass 0 whose colliding shapes enclose a volume aims, with the mass of what can load it spread
    over its shapes. One that a joint joins to another body keeps the jump, which holds the joint where the caller puts
    it: in basic_joints' revolute pendulum, whose anchor is a link of density 0, the anchor is fixed under "aim" as under
    "jump", and the pendulum swings in its hinge's plane and as it swings under "jump" over 60 steps, to 1e-9 m. A
    kinematic body of mass 0 whose shapes enclose no volume (a single triangle) keeps the jump too, without a
    RuntimeWarning: the solver computes no mass from its shapes. A free box of density 0 beside them aims, with the
    pendulum's mass.
    """
    model, bob = _anchored_pendulum(device)
    paths = {}
    for mode in ("jump", "aim"):
        solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(kinematic_motion=mode, **_TIGHT))
        test.assertEqual(len(solver._parts.aim_bodies), 0)
        layout = solver._scene.layout()
        test.assertTrue(np.all(solver._engine.vm.fixed.numpy()[layout.body_base[0] : layout.body_base[0] + 4] != 0))
        s0, s1 = model.state(), model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
        path = []
        for _ in range(60):
            solver.step(s0, s1, None, None, 1.0 / 240.0)
            s0, s1 = s1, s0
            path.append(s0.body_q.numpy()[bob, :3].copy())
        paths[mode] = np.array(path)
    test.assertLess(np.abs(paths["aim"][:, 0]).max(), 1e-5)  # in the hinge's plane, basic_joints' check
    test.assertGreater(np.ptp(paths["aim"][:, 1]), 0.05)  # it swings
    np.testing.assert_allclose(paths["aim"], paths["jump"], rtol=0.0, atol=1e-9)
    sheet_model, _ = _anchored_pendulum(device, sheet=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver = newton.solvers.SolverUIPC(sheet_model, newton.solvers.SolverUIPC.Config(kinematic_motion="aim"))
    test.assertEqual([str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)], [])
    free = sheet_model.body_count - 1  # the free box of density 0, after the triangle
    np.testing.assert_array_equal(solver._parts.aim_bodies, [free])
    test.assertAlmostEqual(solver._dyadic[0][free], float(sheet_model.body_mass.numpy()[bob]), places=5)


def _massless_box(builder, center, half):
    """A kinematic box of mass 0 (density 0, no KINEMATIC flag) centred at ``center``."""
    body = builder.add_body(xform=wp.transform(wp.vec3(*center), wp.quat_identity()))
    builder.add_shape_box(body, hx=half[0], hy=half[1], hz=half[2], cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
    return body


def _fingers(device, kinematic_motion=None, steps=70, dt=0.01):
    """Two fingers of mass 0 (boxes of density 0) on either side of a 8 cm box of 0.512 kg resting on the ground,
    friction 0.5, under gravity: 1 cm from its faces they close at 0.05 m/s for 0.24 s, to 2 mm inside them, then rise at
    0.1 m/s; their poses and twists written into state_in before every step. Returns the box's and the fingers' heights
    after every step, the edge-triangle crossings of every step, the status bits of every step, the step that raised, if
    one did, and the solver."""
    from uipc_warp.validation import SurfaceChecker  # noqa: PLC0415

    builder = newton.ModelBuilder()
    builder.default_shape_cfg.mu = 0.5
    builder.add_ground_plane()
    box = _box_body(builder, (0.0, 0.0, 0.042), (0.04, 0.04, 0.04))
    fingers = [_massless_box(builder, (0.0, side * 0.07, 0.05), (0.03, 0.02, 0.03)) for side in (-1.0, 1.0)]
    model = builder.finalize(device=device)
    options = {} if kinematic_motion is None else {"kinematic_motion": kinematic_motion}
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**options))
    observables = solver.observables({solver.ObservableKind.STATUS})
    checker = SurfaceChecker.from_engine(solver._engine)
    s0, s1 = model.state(), model.state()
    heights, crossings, bits, raised = [], [], [], None
    for k in range(steps):
        t = k * dt
        close = min(t, 0.24) * 0.05  # 1.2 cm: from 1 cm outside the box to 2 mm in
        rise = max(t - 0.25, 0.0) * 0.1
        vy = 0.05 if t < 0.24 else 0.0
        vz = 0.1 if t >= 0.25 else 0.0
        q, qd = s0.body_q.numpy(), s0.body_qd.numpy()
        for side, f in zip((-1.0, 1.0), fingers, strict=True):
            q[f, :3] = (0.0, side * (0.07 - close), 0.05 + rise)
            qd[f] = (0.0, -side * vy, vz, 0.0, 0.0, 0.0)
        s0.body_q.assign(q)
        s0.body_qd.assign(qd)
        try:
            solver.step(s0, s1, None, None, dt, observables=observables)
        except RuntimeError as e:
            raised = e
            break
        s0.assign(s1)
        q = s0.body_q.numpy()
        heights.append((q[box, 2], 0.5 * (q[fingers[0], 2] + q[fingers[1], 2])))
        crossings.append(checker.intersections(solver._engine.vm.x))
        bits.append(int(np.bitwise_or.reduce(observables.status.numpy())))
    return np.array(heights).reshape(-1, 2), crossings, bits, raised, solver


def test_massless_fingers_lift_a_box(test, device):
    """Lift a box by friction with two kinematic fingers of mass 0 that close on it and rise.

    This is the acceptance test of aims of mass 0: two fingers of density 0 close on a box resting on the ground, to
    2 mm inside its faces each, and rise 4.5 cm. By default they aim, pressing the box between them, and the box rises
    with them under gravity, its height within 2 mm of their rise, with no crossing and no status bit in any step. With
    kinematic_motion="jump", the negative control, the closing fingers jump into the box's barrier: a step fails with
    INVALID_CCD_STEP, or the box stays on the ground.
    """
    heights, crossings, bits, raised, solver = _fingers(device)
    test.assertEqual(solver.config.kinematic_motion, "aim")
    test.assertEqual(len(solver._parts.aim_bodies), 2)
    test.assertIsNone(raised)
    test.assertEqual(sum(crossings), 0)
    test.assertEqual(bits, [0] * len(bits))
    box_rise = heights[-1, 0] - heights[0, 0]
    finger_rise = heights[-1, 1] - heights[0, 1]
    test.assertGreater(finger_rise, 0.04)
    test.assertLess(abs(box_rise - finger_rise), 2e-3)
    heights, crossings, bits, raised, _ = _fingers(device, "jump")
    lifted = raised is None and heights[-1, 0] - heights[0, 0] > 0.02
    test.assertFalse(lifted, (raised, heights[-1]))


def test_massless_pusher_pushes_a_stack(test, device):
    """Push a stack of three boxes across the ground with a kinematic pusher of mass 0.

    A pusher of density 0 drives a stack of three 10 cm boxes of 1 kg, which it meets 2 cm ahead of it, across the
    ground in steps of 0.01 s. By default it aims with the stack's mass, 3 kg. At 0.4 m/s (4 mm per step) no edge crosses
    a triangle in any step, no status bit is set, the pusher keeps within 1e-4 m of its path (the lag of the stack's
    friction is 5e-6 m), and the stack is carried, its lowest box at least 15 cm, upright within 2 degrees. At 1.2 m/s
    (12 mm per step, more than the gap ahead of it) the same holds, the pusher within 5e-4 m of its path through the
    impact. With kinematic_motion="jump", the negative control, the pusher's jumps at 1.2 m/s meet the stack: a step
    fails with INVALID_CCD_STEP.
    """
    from uipc_warp.validation import SurfaceChecker  # noqa: PLC0415

    results = {}
    for mode, speed in ((None, 0.4), (None, 1.2), ("jump", 1.2)):
        builder = newton.ModelBuilder()
        builder.default_shape_cfg.mu = 0.5
        builder.add_ground_plane()
        boxes = [_box_body(builder, (0.0, 0.0, 0.052 + 0.102 * k), (0.05, 0.05, 0.05)) for k in range(3)]
        pusher = _massless_box(builder, (-0.12, 0.0, 0.08), (0.05, 0.1, 0.07))
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverUIPC(
            model, newton.solvers.SolverUIPC.Config(**{} if mode is None else {"kinematic_motion": mode})
        )
        observables = solver.observables({solver.ObservableKind.STATUS})
        checker = SurfaceChecker.from_engine(solver._engine)
        s0, s1 = model.state(), model.state()
        dt, raised, crossings, bits, lag = 0.01, None, 0, 0, 0.0
        for k in range(60):
            q, qd = s0.body_q.numpy(), s0.body_qd.numpy()
            q[pusher, :3] = (-0.12 + speed * k * dt, 0.0, 0.08)
            qd[pusher] = (speed, 0.0, 0.0, 0.0, 0.0, 0.0)
            s0.body_q.assign(q)
            s0.body_qd.assign(qd)
            try:
                solver.step(s0, s1, None, None, dt, observables=observables)
            except RuntimeError as e:
                raised = e
                break
            s0.assign(s1)
            crossings += checker.intersections(solver._engine.vm.x)
            bits |= int(np.bitwise_or.reduce(observables.status.numpy()))
            lag = max(lag, abs(s0.body_q.numpy()[pusher, 0] - (-0.12 + speed * (k + 1) * dt)))
        results[(mode, speed)] = (raised, crossings, bits, lag, s0.body_q.numpy()[boxes], solver)
    for speed, bound, carried in ((0.4, 1e-4, 0.15), (1.2, 5e-4, 0.5)):
        raised, crossings, bits, lag, q, solver = results[(None, speed)]
        with test.subTest(speed=speed):
            test.assertIsNone(raised)
            np.testing.assert_array_equal(solver._parts.aim_bodies, [3])
            test.assertAlmostEqual(solver._dyadic[0][3], 3.0, delta=1e-3)
            test.assertEqual(crossings, 0)
            test.assertEqual(bits, 0)
            test.assertLess(lag, bound)
            test.assertGreater(q[0, 0], carried)
            if speed == 0.4:
                tilt = 2.0 * np.degrees(np.arccos(np.minimum(1.0, np.abs(q[:, 6]))))
                test.assertLess(tilt.max(), 2.0)
    raised = results[("jump", 1.2)][0]
    test.assertIsNotNone(raised)
    test.assertIn("INVALID_CCD_STEP", str(raised))


def test_kinematic_particle_sheet_carries_a_box(test, device):
    """Carry a box by friction on a sheet of kinematic particles that slides at 0.5 m/s, its particles aiming.

    A cloth grid of particles of mass 0, a mesh the caller moves as a whole, slides under a box resting on it; its
    positions and velocities are written into state_in before every step. By default its particles aim: after 40 steps
    the box moves within 0.01 m/s of the sheet, with no crossing, and the sheet's particles end within 1e-4 m of their
    path. With kinematic_motion="jump", friction never sees the sheet's motion, and the box stays behind (below 0.05
    m/s). The particles that pin a cloth with free particles keep the jump: no particle of a cloth with pinned corners
    aims.
    """
    from uipc_warp.validation import SurfaceChecker  # noqa: PLC0415

    speed, dt = 0.5, 0.01
    for mode in (None, "jump"):
        builder = newton.ModelBuilder()
        builder.add_cloth_grid(
            pos=wp.vec3(-0.2, -0.2, 0.0),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0, 0.0, 0.0),
            dim_x=8,
            dim_y=8,
            cell_x=0.05,
            cell_y=0.05,
            mass=0.0,
        )
        box = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.054), wp.quat_identity()))
        builder.add_shape_box(box, hx=0.05, hy=0.05, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
        model = builder.finalize(device=device)
        model.soft_contact_mu = 0.5
        solver = newton.solvers.SolverUIPC(
            model, newton.solvers.SolverUIPC.Config(**{} if mode is None else {"kinematic_motion": mode})
        )
        test.assertEqual(int(solver._parts.aim_particle.sum()), 0 if mode == "jump" else model.particle_count)
        checker = SurfaceChecker.from_engine(solver._engine)
        x0 = model.particle_q.numpy().copy()
        s0, s1 = model.state(), model.state()
        crossings = 0
        for k in range(40):
            q = x0.copy()
            q[:, 0] += speed * k * dt
            qd = np.zeros_like(q)
            qd[:, 0] = speed
            s0.particle_q.assign(q)
            s0.particle_qd.assign(qd)
            solver.step(s0, s1, None, None, dt)
            s0, s1 = s1, s0
            crossings += checker.intersections(solver._engine.vm.x)
        v = float(s0.body_qd.numpy()[box, 0])
        with test.subTest(mode=mode):
            test.assertEqual(crossings, 0)
            if mode is None:
                test.assertLess(abs(v - speed), 0.01)
                path = x0[:, 0] + speed * 40 * dt
                test.assertLess(np.abs(s0.particle_q.numpy()[:, 0] - path).max(), 1e-4)
                np.testing.assert_allclose(s0.particle_qd.numpy()[:, 0], speed)  # the caller's velocity
            else:
                test.assertLess(abs(v), 0.05)
    builder = newton.ModelBuilder()
    builder.add_cloth_grid(
        pos=wp.vec3(0.0, 0.0, 1.0),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0, 0.0, 0.0),
        dim_x=4,
        dim_y=4,
        cell_x=0.05,
        cell_y=0.05,
        mass=0.01,
        fix_left=True,
    )
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model)
    test.assertEqual(solver.config.kinematic_motion, "aim")
    test.assertGreater(int((model.particle_mass.numpy() == 0.0).sum()), 0)
    test.assertFalse(solver._parts.aim_particle.any())


def test_rekinematic_body_drops_its_twist(test, device):
    """Drop the twist a body gained while dynamic when it is made kinematic again under kinematic_motion="aim".

    This is Newton's test_kinematic_runtime_toggle under kinematic_motion="aim": a kinematic sphere is made dynamic and
    pushed by 10 N for 60 steps of 1/240 s, then made kinematic again (notify_model_changed(BODY_PROPERTIES)). Its
    state_in still holds the twist it gained as a dynamic body, which the solver wrote; the body does not take it, and
    stays where it is over the next 60 steps, to 1e-6 m (it moved on at that twist, 0.12 m). A caller who writes another
    twist at the second toggle moves the body at it from the first step on.
    """

    def run(prescribed):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        body = builder.add_body(mass=1.0, is_kinematic=True)
        builder.add_shape_sphere(body, radius=0.1)
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(kinematic_motion="aim"))
        s0, s1 = model.state(), model.state()

        def phase(steps):
            nonlocal s0, s1
            for _ in range(steps):
                s0.clear_forces()
                s0.body_f.assign(np.array([[10.0, 0.0, 0.0, 0.0, 0.0, 0.0]], np.float32))
                solver.step(s0, s1, None, None, 1.0 / 240.0)
                s0, s1 = s1, s0

        def toggle(flag):
            flags = model.body_flags.numpy()
            flags[body] = int(flag)
            model.body_flags.assign(flags)
            solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)

        phase(60)
        test.assertLess(np.linalg.norm(s0.body_q.numpy()[body, :3]), 1e-6)  # kinematic: forces do not move it
        toggle(newton.BodyFlags.DYNAMIC)
        phase(60)
        start = s0.body_q.numpy()[body, :3].copy()
        test.assertGreater(start[0], 0.05)
        test.assertGreater(float(s0.body_qd.numpy()[body, 0]), 0.4)  # the twist it gained
        toggle(newton.BodyFlags.KINEMATIC)
        if prescribed:
            qd = s0.body_qd.numpy()
            qd[body] = (0.2, 0.0, 0.0, 0.0, 0.0, 0.0)
            s0.body_qd.assign(qd)
        phase(60)
        return s0.body_q.numpy()[body, :3] - start

    np.testing.assert_allclose(run(False), 0.0, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(run(True), [0.2 * 60 / 240.0, 0.0, 0.0], rtol=0.0, atol=1e-4)


def test_al_ipc_takes_aims_without_aiming_bodies(test, device):
    """Accept kinematic_motion="aim" under AL-IPC unless a body would move toward its aims.

    Under contact_constitution="al-ipc", two boxes dropped onto the ground, without a kinematic body, step under "aim"
    as under "jump" (to 1e-9 m over 30 steps). A kinematic box of mass 1 kg with a collision shape would move toward its
    aims and is refused, naming it.
    """
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    _box_body(builder, (0.0, 0.0, 0.06), (0.05, 0.05, 0.05))
    _box_body(builder, (0.0, 0.0, 0.17), (0.05, 0.05, 0.05))
    model = builder.finalize(device=device)
    paths = {}
    for mode in ("jump", "aim"):
        solver = newton.solvers.SolverUIPC(
            model,
            newton.solvers.SolverUIPC.Config(contact_d_hat=0.005, contact_constitution="al-ipc", kinematic_motion=mode),
        )
        s0, s1 = model.state(), model.state()
        path = []
        for _ in range(30):
            solver.step(s0, s1, None, None, 0.01)
            s0, s1 = s1, s0
            path.append(s0.body_q.numpy()[:, :3].copy())
        paths[mode] = np.array(path)
    np.testing.assert_allclose(paths["aim"], paths["jump"], rtol=0.0, atol=1e-9)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    kinematic = builder.add_body(mass=1.0, is_kinematic=True)
    builder.add_shape_box(kinematic, hx=0.1, hy=0.1, hz=0.1)
    with test.assertRaisesRegex(NotImplementedError, f"move the kinematic body {kinematic} toward its aims"):
        newton.solvers.SolverUIPC(
            builder.finalize(device=device),
            newton.solvers.SolverUIPC.Config(contact_constitution="al-ipc", kinematic_motion="aim"),
        )


def _lift(device, mode, steps=90, capture=False, speed=0.5):
    """A lift: a 0.2 m box of 8 kg resting 2 mm above a kinematic platform (1 x 1 x 0.1 m, friction 0.5) that after 60
    steps of 1/120 s rises at ``speed`` [m/s], its pose and twist written into state_in before every step. Returns the gap
    between the box's bottom and the platform's top at the end of every step, and the RuntimeError a step raised (an
    eager step, or ``check_status`` after a captured one), or None."""
    builder = newton.ModelBuilder()
    builder.default_shape_cfg.mu = 0.5
    platform = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()), is_kinematic=True)
    builder.add_shape_box(platform, hx=0.5, hy=0.5, hz=0.05)
    box = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.652), wp.quat_identity()))
    builder.add_shape_box(box, hx=0.1, hy=0.1, hz=0.1)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(kinematic_motion=mode))
    observables = solver.observables({solver.ObservableKind.STATUS})
    dt, s0, s1 = 1.0 / 120.0, model.state(), model.state()
    gaps, graph = [], None
    for k in range(steps):
        rising = k >= 60
        q, qd = s0.body_q.numpy(), s0.body_qd.numpy()
        q[platform, 2] = 0.5 + speed * dt * max(k - 59, 0)
        qd[platform] = (0.0, 0.0, speed if rising else 0.0, 0.0, 0.0, 0.0)
        s0.body_q.assign(q)
        s0.body_qd.assign(qd)
        try:
            if not capture or k == 0:
                solver.step(s0, s1, None, None, dt, observables=observables)
            else:
                if graph is None:
                    with wp.ScopedCapture(device=device) as cap:
                        solver.step(s0, s1, None, None, dt, observables=observables)
                    graph = cap.graph
                wp.capture_launch(graph)
                solver.check_status(observables)
        except RuntimeError as e:
            return np.array(gaps), e
        s0.assign(s1)
        q = s0.body_q.numpy()
        gaps.append(float(q[box, 2] - 0.1 - (q[platform, 2] + 0.05)))
    return np.array(gaps), None


def test_jump_through_a_surface_fails_the_step(test, device):
    """Fail the step whose swept kinematic jump meets a box with INVALID_CCD_STEP.

    A kinematic body's jump is swept at the step's start. The box rests 9.4 mm above the platform (d_hat 1 cm); the
    platform rising at 1.5 m/s jumps 12.5 mm per step, past the box's bottom, and, unswept, would take the box through
    it with no status bit. The step whose jump meets the box fails with INVALID_CCD_STEP, named as the kinematic sweep:
    an eager step raises, a captured one sets the bit and check_status raises; no step before it ends with the box
    inside the platform. (At 0.5 m/s the jumps of 4.2 mm stay inside the gap and the barrier carries the box in
    converged steps; at libuipc's tolerances the box lagged and the seventh jump met it.) With kinematic_motion="aim"
    the platform's motion is part of the step, and the box rides on it through every step.
    """
    for capture in (False, True):
        with test.subTest(capture=capture):
            gaps, raised = _lift(device, "jump", capture=capture, speed=1.5)
            test.assertIsNotNone(raised, "a jump through the box was taken")
            test.assertIn("INVALID_CCD_STEP", str(raised))
            test.assertIn("the kinematic sweep", str(raised))
            test.assertGreaterEqual(len(gaps), 60)  # while the platform rests, nothing fails
            test.assertGreater(gaps.min(), 0.0)
    gaps, raised = _lift(device, "aim")
    test.assertIsNone(raised)
    test.assertGreater(gaps.min(), 0.0)
    test.assertLess(gaps[-1], 0.011)  # on the platform, within d_hat


def test_model_without_contact_asks_for_no_sweep(test, device):
    """Ask libuipc-warp for the kinematic sweep only where the engine has a contact surface.

    The barrier's sweep of kinematic moves needs a contact surface to sweep against. A hinged box whose shape collides
    with nothing builds and steps without a warning, where libuipc-warp warned that the option had no effect; the same
    box whose shape collides builds and steps without one too, with the sweep that
    test_jump_through_a_surface_fails_the_step holds to its work.
    """
    for collide in (False, True):
        builder = newton.ModelBuilder()
        cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=collide, has_particle_collision=collide)
        pose = wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity())
        link = builder.add_link(xform=pose)
        builder.add_shape_box(link, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
        builder.add_articulation([builder.add_joint_revolute(-1, link, parent_xform=pose)])
        model = builder.finalize(device=device)
        with test.subTest(collide=collide):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                solver = newton.solvers.SolverUIPC(model)
                s0, s1 = model.state(), model.state()
                solver.step(s0, s1, None, None, 0.01)
            test.assertEqual([f"{w.category.__name__}: {w.message}" for w in caught], [])


def test_refused_first_step_takes_state_in_again(test, device):
    """Take a kinematic box's pose from state_in again after the start check refuses the first step.

    With kinematic_motion="aim" a first step that the start check refuses, its state_in putting a kinematic box through
    a body, leaves the next step the first: the step again from the model's state, where the box is clear, takes the
    box's pose from its state_in and runs. The refused step held the box at the pose it had loaded, and the step again
    failed on it.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    _box_body(builder, (0.0, 0.0, 1.0), (0.1, 0.1, 0.1))
    pusher = builder.add_body(xform=wp.transform(wp.vec3(1.0, 0.0, 1.0), wp.quat_identity()), is_kinematic=True)
    builder.add_shape_box(pusher, hx=0.1, hy=0.1, hz=0.1)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(kinematic_motion="aim"))
    np.testing.assert_array_equal(solver._parts.aim_bodies, [pusher])
    through = model.state()
    q = through.body_q.numpy()
    q[pusher, 0] = 0.05
    through.body_q.assign(q)
    with test.assertRaisesRegex(
        RuntimeError,
        r"before it ran: the state the step took from state_in puts the surfaces of body [01] and body [01] ",
    ):
        solver.step(through, model.state(), None, None, 0.01)
    frames = solver._engine.frames
    s1 = model.state()
    solver.step(model.state(), s1, None, None, 0.01)
    test.assertEqual(solver._engine.frames, frames + 1)
    np.testing.assert_allclose(s1.body_q.numpy()[pusher, :3], [1.0, 0.0, 1.0], rtol=0.0, atol=1e-6)


def test_aims_pass_the_twist_through(test, device):
    """Pass the twist of state_in through to state_out for a kinematic body under kinematic_motion="aim".

    state_out holds the pose a kinematic box reached and the twist of state_in, as Newton's solvers pass a kinematic
    body's twist through. A caller who writes only body_q, 2 mm further at every step, gets the box at that pose (to
    1e-6 m) with the twist 0 it never wrote; one who writes a twist of 0.2 m/s once gets motion at that twist. The box's
    twist in state_out was the one it reached (0.2 m/s), which the next step took as the caller's: the poses written
    alone ran a step ahead and swung about their path.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    box = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()), is_kinematic=True)
    builder.add_shape_box(box, hx=0.05, hy=0.05, hz=0.05)
    model = builder.finalize(device=device)
    dt = 0.01
    for written in ("poses", "twist"):
        solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(kinematic_motion="aim"))
        np.testing.assert_array_equal(solver._parts.aim_bodies, [box])
        s0, s1 = model.state(), model.state()
        twist = np.zeros(6, np.float32)
        if written == "twist":
            twist[0] = 0.2
            qd = s0.body_qd.numpy()
            qd[box] = twist
            s0.body_qd.assign(qd)
        for k in range(1, 11):
            if written == "poses":
                q = s0.body_q.numpy()
                q[box, 0] = 0.002 * k
                s0.body_q.assign(q)
            solver.step(s0, s1, None, None, dt)
            s0, s1 = s1, s0
            with test.subTest(written=written, step=k):
                np.testing.assert_allclose(s0.body_q.numpy()[box, :3], [0.002 * k, 0.0, 1.0], rtol=0.0, atol=1e-6)
                np.testing.assert_array_equal(s0.body_qd.numpy()[box], twist)


def _kinematic_box(builder, x):
    """A kinematic box of 1 kg, inertia 1e-3 kg m^2 about every axis, with a colliding shape of 0.1 m at ``x``."""
    body = builder.add_body(
        xform=wp.transform(wp.vec3(*x), wp.quat_identity()),
        mass=1.0,
        inertia=wp.mat33(np.eye(3) * 1.0e-3),
        is_kinematic=True,
    )
    builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
    return body


def _fallback_models(device):
    """The three models for which kinematic_motion=None takes the jump, with the explicit "aim" refusal of each: a
    kinematic box under contact_constitution="al-ipc"; a kinematic box of the global world beside two worlds with a
    box each (independent worlds); a kinematic box whose inertia has a zero principal moment."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    _box_body(builder, (0.0, 0.0, 0.0), (0.05, 0.05, 0.05))
    _kinematic_box(builder, (0.5, 0.0, 0.0))
    al = (builder.finalize(device=device), {"contact_constitution": "al-ipc"}, NotImplementedError, "toward its aims")

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    for w in range(2):
        builder.begin_world()
        _box_body(builder, (0.0, float(w), 0.0), (0.05, 0.05, 0.05))
        builder.end_world()
    _kinematic_box(builder, (0.5, 3.0, 0.0))  # after the worlds: the global world
    worlds = (builder.finalize(device=device), {}, NotImplementedError, "global world -1 is a kinematic body")

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    _box_body(builder, (0.0, 0.0, 0.0), (0.05, 0.05, 0.05))
    flat = _kinematic_box(builder, (0.5, 0.0, 0.0))
    model = builder.finalize(device=device)
    inertia = model.body_inertia.numpy()
    inertia[flat] = np.diag([1.0e-3, 1.0e-3, 0.0])
    model.body_inertia.assign(inertia)
    singular = (model, {}, ValueError, "positive-definite inertia for the kinematic body")
    return {"al-ipc": al, "global body": worlds, "singular inertia": singular}


def test_default_picks_the_mode_per_solver(test, device):
    """Pick "aim" by default where every kinematic body that would aim can, and "jump" otherwise.

    kinematic_motion=None picks "aim" on the barrier pipeline when every kinematic body that would aim can. It takes
    "jump" under AL-IPC, for such a body of the global world with independent worlds, and for one with a singular
    inertia. The fallback warns of nothing and logs its choice at the debug level; solver.config.kinematic_motion gives
    the mode, a copy that changes nothing of the solver. An explicit "aim" is refused in each fallback case; an explicit "jump" stays the jump, and so does
    a model that would aim. A kinematic_strength_ratio other than the default is refused where the default takes the
    jump.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    _box_body(builder, (0.0, 0.0, 0.0), (0.05, 0.05, 0.05))
    kinematic = _kinematic_box(builder, (0.5, 0.0, 0.0))
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model)
    test.assertEqual(solver.config.kinematic_motion, "aim")
    np.testing.assert_array_equal(solver._parts.aim_bodies, [kinematic])
    config = solver.config
    config.kinematic_motion = "jump"  # a copy: the solver keeps its own
    test.assertEqual(solver.config.kinematic_motion, "aim")
    jump = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(kinematic_motion="jump"))
    test.assertEqual(jump.config.kinematic_motion, "jump")
    test.assertEqual(len(jump._parts.aim_bodies), 0)
    for name, (model, options, error, pattern) in _fallback_models(device).items():
        with test.subTest(name):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                with test.assertLogs("newton._src.solvers.uipc.solver_uipc", "DEBUG") as logs:
                    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**options))
            test.assertEqual(solver.config.kinematic_motion, "jump")
            test.assertEqual(len(solver._parts.aim_bodies), 0)
            test.assertEqual(len(logs.records), 1)
            test.assertIn("kinematic_motion=None takes 'jump'", logs.output[0])
            s0, s1 = model.state(), model.state()
            solver.step(s0, s1, None, None, 0.01)
            with test.assertRaisesRegex(error, pattern):
                newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(kinematic_motion="aim", **options))
            with test.assertRaisesRegex(ValueError, "the default kinematic_motion=None does not take here"):
                newton.solvers.SolverUIPC(
                    model, newton.solvers.SolverUIPC.Config(kinematic_strength_ratio=50.0, **options)
                )


@requires("uipc_warp")
class TestSolverUIPCKinematicMotion(unittest.TestCase):
    """Which kinematic bodies move toward their aims, the twist of a body that becomes kinematic, and the sweep of the
    jumps."""


for name, func in (
    ("test_massless_kinematic_bodies_aim_unless_joined", test_massless_kinematic_bodies_aim_unless_joined),
    ("test_massless_fingers_lift_a_box", test_massless_fingers_lift_a_box),
    ("test_massless_pusher_pushes_a_stack", test_massless_pusher_pushes_a_stack),
    ("test_kinematic_particle_sheet_carries_a_box", test_kinematic_particle_sheet_carries_a_box),
    ("test_rekinematic_body_drops_its_twist", test_rekinematic_body_drops_its_twist),
    ("test_al_ipc_takes_aims_without_aiming_bodies", test_al_ipc_takes_aims_without_aiming_bodies),
    ("test_jump_through_a_surface_fails_the_step", test_jump_through_a_surface_fails_the_step),
    ("test_model_without_contact_asks_for_no_sweep", test_model_without_contact_asks_for_no_sweep),
    ("test_refused_first_step_takes_state_in_again", test_refused_first_step_takes_state_in_again),
    ("test_aims_pass_the_twist_through", test_aims_pass_the_twist_through),
    ("test_default_picks_the_mode_per_solver", test_default_picks_the_mode_per_solver),
):
    add_function_test(TestSolverUIPCKinematicMotion, name, func, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
