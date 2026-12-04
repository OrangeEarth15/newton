# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""SolverUIPC's D6 joints of any axes, the terms of free joints' translations, velocity limits and ``joint_act``.

* D6 joints of every combination of orthonormal axes that no libuipc joint holds (three linear axes, a planar and a
  cylindrical joint, a slot of one linear and two angular axes, two linear and three angular, all six, three angular
  axes, right- and left-handed): ``joint_q`` and ``joint_qd`` are :func:`newton.eval_ik`'s after every step of a body
  swinging and sliding under gravity.
* Against SolverFeatherstone, which takes a D6 joint's coordinates as its own: a slider of three linear axes with its
  rotation locked (the joint of the RJ45 plug), a planar joint and a gimbal of three angular axes, driven and damped
  under gravity, follow Featherstone's motion.
* Axes that are not orthonormal (two linear axes at 53 degrees, three angular axes of which the last is tilted, a
  pair of angular axes at 37 degrees): the bodies' poses are the forward kinematics of ``joint_q``, and drives take
  the coordinates to their targets as in Featherstone.
* A free joint's linear drive follows implicit Euler's recurrence.
* Velocity limits bound the rate of a revolute, a prismatic and a D6 joint's linear and angular coordinates pushed by
  ``joint_f``, to the overshoot of the joint's penalty; with ``joint_velocity_limits=False`` they are not read.
* ``Control.joint_act`` is the feedforward of Newton's actuators, which add it into ``joint_f``: a hinge turns under an
  actuator's feedforward as in Featherstone, and ``joint_act`` alone moves nothing, in either solver.
* Captured steps of a D6 joint with every term equal eager steps.
"""

import unittest

import numpy as np
import warp as wp

import newton
import newton.actuators as actuators
from newton.tests.uipc._fixtures import _TIGHT_ROTATIONS
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, requires

D = newton.ModelBuilder.JointDofConfig
_G = 9.81
_AXES = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}


def _axes(spec):
    """Unit axes of ``spec``: letters of the coordinate axes, or 3-vectors."""
    out = []
    for a in spec:
        v = np.asarray(_AXES[a] if isinstance(a, str) else a, np.float64)
        out.append(tuple(v / np.linalg.norm(v)))
    return out


def _d6_model(device, linear, angular, gravity=_G, arm=0.4, linear_dof=None, angular_dof=None, **dof):
    """A 0.2 m box (8 kg) on a D6 joint of the ``linear`` and ``angular`` axes from the world's origin, its centre
    ``arm`` below the joint's origin (z up); every degree of freedom takes ``dof``, a linear one ``linear_dof`` and an
    angular one ``angular_dof`` where given."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -gravity), up_axis=newton.Axis.Z)
    link = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, -arm), wp.quat_identity()))
    builder.add_shape_box(link, hx=0.1, hy=0.1, hz=0.1)
    lin, ang = dof if linear_dof is None else linear_dof, dof if angular_dof is None else angular_dof
    j = builder.add_joint_d6(
        -1, link, child_xform=wp.transform(wp.vec3(0.0, 0.0, arm), wp.quat_identity()),
        linear_axes=[D(axis=a, **lin) for a in _axes(linear)], angular_axes=[D(axis=a, **ang) for a in _axes(angular)],
    )  # fmt: skip
    builder.add_articulation([j])
    return builder.finalize(device=device)


def _state(model, q=None, qd=None):
    s = model.state()
    if q is not None:
        s.joint_q.assign(np.asarray(q, np.float32))
    if qd is not None:
        s.joint_qd.assign(np.asarray(qd, np.float32))
    newton.eval_fk(model, s.joint_q, s.joint_qd, s)
    return s


def _run(model, solver, steps, dt, state, control=None, each=None):
    s0, s1 = state, model.state()
    for k in range(steps):
        if isinstance(solver, newton.solvers.SolverFeatherstone):
            s0.clear_forces()
        solver.step(s0, s1, control, None, dt)
        if each is not None:
            each(k, s1)
        s0, s1 = s1, s0
    return s0


def _wrap(a):
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


# (name, linear axes, angular axes) of D6 joints that no libuipc joint holds, orthonormal
_ORTHONORMAL = (
    ("three linear", "XYZ", ""),
    ("planar", "XY", "Z"),
    ("cylindrical", "Z", "Z"),
    ("slot", "X", "YZ"),
    ("two and three", "XY", "XYZ"),
    ("six", "XYZ", "XYZ"),
    ("gimbal", "", "XYZ"),
    ("left-handed gimbal", "", "XZY"),
)


def test_coordinates_are_eval_iks(test, device):
    """Write ``eval_ik``'s coordinates and rates of D6 joints of any orthonormal axes after every step.

    A box swings and slides under gravity from a random start on D6 joints of every combination of axes that no libuipc
    joint holds. After every step ``joint_q`` is ``eval_ik``'s (the angles to a turn, SolverUIPC's being multi-turn) and
    ``joint_qd`` its rates.
    """
    rng = np.random.default_rng(3)
    for name, linear, angular in _ORTHONORMAL:
        with test.subTest(name):
            model = _d6_model(device, linear, angular)
            n = len(linear) + len(angular)
            q0, qd0 = rng.uniform(-0.4, 0.4, n), rng.uniform(-1.0, 1.0, n)
            solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**_TIGHT_ROTATIONS))
            q_ik, qd_ik = wp.zeros_like(model.joint_q), wp.zeros_like(model.joint_qd)
            seen = []

            def check(k, s, name=name, linear=linear, seen=seen, q_ik=q_ik, qd_ik=qd_ik, model=model):
                newton.eval_ik(model, s, q_ik, qd_ik)
                q, ik = s.joint_q.numpy(), q_ik.numpy()
                nl = len(linear)
                np.testing.assert_allclose(q[:nl], ik[:nl], atol=2e-5, err_msg=f"{name}, step {k}")
                np.testing.assert_allclose(_wrap(q[nl:] - ik[nl:]), 0.0, atol=2e-4, err_msg=f"{name}, step {k}")
                np.testing.assert_allclose(s.joint_qd.numpy(), qd_ik.numpy(), atol=2e-3, err_msg=f"{name}, step {k}")
                seen.append(q.copy())

            _run(model, solver, 60, 0.01, _state(model, q0, qd0), each=check)
            test.assertGreater(np.ptp(np.array(seen), axis=0).min(), 0.01)  # every coordinate moved


# the gains of the comparisons with Featherstone: resolved by the steps of 1 ms on the 8 kg box (linear, about
# critically damped) and on its moments of inertia of 0.053 kg m^2 about z and 1.33 kg m^2 about x and y (angular)
_LINEAR = {"target_ke": 800.0, "target_kd": 150.0}
_ANGULAR = {"target_ke": 20.0, "target_kd": 1.0, "damping": 0.2}


def _against_featherstone(test, device, linear, angular, q0, targets, steps=1000, dt=1.0e-3, share=0.02):
    """The joint coordinates of a box on a D6 joint driven toward ``targets`` under gravity, by SolverUIPC and by
    SolverFeatherstone, from the coordinates ``q0`` at rest: over ``steps`` steps each coordinate agrees to ``share``
    of its motion (the difference of implicit Euler and Featherstone's semi-implicit steps, first order in ``dt``)."""
    runs = []
    for make in (
        lambda m: newton.solvers.SolverUIPC(m, newton.solvers.SolverUIPC.Config(**_TIGHT_ROTATIONS)),
        newton.solvers.SolverFeatherstone,
    ):
        model = _d6_model(device, linear, angular, linear_dof=_LINEAR, angular_dof=_ANGULAR)
        solver = make(model)
        control = model.control()
        control.joint_target_q.assign(np.asarray(targets, np.float32))
        path = []
        _run(
            model, solver, steps, dt, _state(model, q0), control,
            each=lambda k, s, path=path: path.append(s.joint_q.numpy()),
        )  # fmt: skip
        runs.append(np.array(path, np.float64))
    uipc, featherstone = runs
    motion = np.ptp(featherstone, axis=0)
    test.assertGreater(motion.min(), 0.02)
    np.testing.assert_array_less(np.abs(uipc - featherstone).max(axis=0), share * motion)


def test_against_featherstone(test, device):
    """Follow SolverFeatherstone's motion of driven D6 joints under gravity.

    A slider of three linear axes whose rotation is locked (the RJ45 plug's joint), a planar joint and a gimbal of three
    angular axes, each driven toward targets with ``target_ke`` and ``target_kd`` (and damped about its angles):
    SolverUIPC's coordinates follow Featherstone's over a second at steps of 1 ms, each to 2% of its motion, the
    difference of their integrators (at 0.25 ms it is four times smaller).
    """
    with test.subTest("slider"):
        _against_featherstone(test, device, "XYZ", "", [0.0, 0.0, 0.0], [0.1, -0.15, 0.2])
    with test.subTest("planar"):
        _against_featherstone(test, device, "XY", "Z", [0.0, 0.0, 0.0], [0.1, -0.15, 0.6])
    with test.subTest("gimbal"):
        _against_featherstone(test, device, "", "XYZ", [0.2, -0.1, 0.0], [-0.3, 0.4, 0.8])


def test_axes_that_are_not_orthonormal(test, device):
    """Move bodies on D6 joints of axes that are not orthonormal by the forward kinematics of ``joint_q``.

    Two linear axes at 53 degrees with one angular axis, three angular axes of which the last is tilted 37 degrees in
    the plane of the first (the middle one perpendicular to both, Davenport's angles), and a pair of angular axes at 37
    degrees. A box swings under gravity: after every step the forward kinematics of ``joint_q`` is the box's pose (for
    the pair, by SolverUIPC's own forward kinematics ``R(a_0, q_0) R(a_1, q_1)``, since Newton's ``eval_fk``
    orthonormalizes two angular axes). Driven to targets without gravity, the coordinates reach them; those of the skew
    linear axes as SolverFeatherstone's do (Featherstone's steps of the Davenport axes from the zero pose give NaN;
    driven from a turned pose under gravity they follow SolverUIPC's within 1.3% of their motion).
    """
    tilted = (0.6, 0.0, 0.8)
    for name, linear, angular, fk in (
        ("skew linear", ("X", (0.6, 0.8, 0.0)), "Z", True),
        ("davenport", "", ("X", "Y", tilted), True),
        ("skew pair", "", ("X", (0.6, 0.8, 0.0)), False),
    ):
        with test.subTest(name):
            model = _d6_model(device, linear, angular)
            solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**_TIGHT_ROTATIONS))
            n = len(linear) + len(angular)
            body = model.state()

            def check(k, s, name=name, fk=fk, angular=angular, model=model, body=body):
                if fk:
                    newton.eval_fk(model, s.joint_q, s.joint_qd, body)
                    np.testing.assert_allclose(body.body_q.numpy(), s.body_q.numpy(), atol=2e-4, err_msg=f"step {k}")
                else:
                    q = s.joint_q.numpy().astype(np.float64)
                    a = _axes(angular)
                    R = _rotation(a[0], q[0]) @ _rotation(a[1], q[1])
                    pose = s.body_q.numpy()[0]
                    Rb = _quat_matrix(pose[3:7])
                    np.testing.assert_allclose(Rb, R, atol=2e-4, err_msg=f"step {k}")

            _run(model, solver, 60, 0.01, _state(model, np.full(n, 0.3), np.full(n, 0.5)), each=check)
    angular = {"target_ke": 100.0, "target_kd": 20.0}
    for name, linear, angulars, compare in (
        ("skew linear", ("X", (0.6, 0.8, 0.0)), "Z", True),
        ("davenport", "", ("X", "Y", tilted), False),
    ):
        with test.subTest(f"{name} driven"):
            targets = [0.2, -0.1, 0.3]
            makers = [lambda m: newton.solvers.SolverUIPC(m, newton.solvers.SolverUIPC.Config(**_TIGHT_ROTATIONS))]
            if compare:
                makers.append(newton.solvers.SolverFeatherstone)
            finals = []
            for make in makers:
                model = _d6_model(device, linear, angulars, gravity=0.0, linear_dof=_LINEAR, angular_dof=angular)
                control = model.control()
                control.joint_target_q.assign(np.asarray(targets, np.float32))
                finals.append(_run(model, make(model), 1500, 2.0e-3, _state(model), control).joint_q.numpy())
            np.testing.assert_allclose(finals[0], targets, atol=1e-3)
            if compare:
                np.testing.assert_allclose(finals[0], finals[1], atol=1e-3)


def _rotation(axis, angle):
    a = np.asarray(axis, np.float64)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * K @ K


def _quat_matrix(q):
    return np.array(wp.quat_to_matrix(wp.quat(*[float(v) for v in q])), np.float64).reshape(3, 3)


def test_free_joint_linear_drive(test, device):
    """Drive a free body along x through its free joint: implicit Euler's recurrence of ``m x'' = ke (x* - x) - kd x'``
    to 1e-6 m over 100 steps, the other coordinates still."""
    m, ke, kd, h = 8.0, 50.0, 4.0, 0.01
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    link = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()))
    builder.add_shape_box(link, hx=0.1, hy=0.1, hz=0.1)
    builder.joint_target_ke[0], builder.joint_target_kd[0] = ke, kd
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**_TIGHT_ROTATIONS))
    control = model.control()
    target = model.joint_q.numpy().copy()
    target[0] = 0.3
    control.joint_target_q.assign(target)
    x, v, got, want = 0.0, 0.0, [], []
    state = model.state()
    for _ in range(100):
        v = (m * v + h * ke * (0.3 - x)) / (m + h * kd + h * h * ke)
        x += h * v
        want.append(x)
        state = _run(model, solver, 1, h, state, control)
        got.append(float(state.joint_q.numpy()[0]))
    np.testing.assert_allclose(got, want, atol=1e-6)
    np.testing.assert_allclose(state.joint_q.numpy()[1:3], [0.0, 1.0], atol=1e-6)


def _pushed(device, kind, limit, enabled=True, steps=60, h=0.01):
    """The rate of a box's coordinate pushed by ``joint_f`` on a joint of ``kind`` with a velocity limit of ``limit``,
    no gravity: per step, the joint's penalty and the force (40 N along a linear coordinate, 2 N m about an angle: the
    box's 0.053 kg m^2 about z turns no more than a quarter turn in a step)."""
    force = 40.0 if kind in ("prismatic", "d6 linear") else 2.0
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    link = builder.add_link()
    builder.add_shape_box(link, hx=0.1, hy=0.1, hz=0.1)
    if kind == "revolute":
        j = builder.add_joint_revolute(-1, link, axis=newton.Axis.Z, velocity_limit=limit)
    elif kind == "prismatic":
        j = builder.add_joint_prismatic(-1, link, axis=newton.Axis.X, velocity_limit=limit)
    elif kind == "d6 linear":
        j = builder.add_joint_d6(-1, link, linear_axes=[D(axis=a, velocity_limit=limit) for a in _axes("XY")])
    else:  # a universal joint's first angle
        j = builder.add_joint_d6(-1, link, angular_axes=[D(axis=a, velocity_limit=limit) for a in _axes("ZX")])
    builder.add_articulation([j])
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(
        model, newton.solvers.SolverUIPC.Config(joint_velocity_limits=enabled, **_TIGHT_ROTATIONS)
    )
    control = model.control()
    f = np.zeros(model.joint_dof_count, np.float32)
    f[0] = force
    control.joint_f.assign(f)
    q = []
    _run(model, solver, steps, h, model.state(), control, each=lambda k, s: q.append(float(s.joint_q.numpy()[0])))
    K = solver._joint_strength_ratio * float(model.body_mass.numpy()[0])
    return np.diff(np.concatenate([[0.0], q])) / h, K, force


def test_velocity_limits(test, device):
    """Bound a coordinate's rate by its ``joint_velocity_limit``.

    A box pushed by a constant ``joint_f`` on a revolute joint, a prismatic joint, a D6 joint of two linear axes and a
    universal joint, each with a velocity limit of 0.5: free, the box speeds past 2 in 0.6 s; bounded, its coordinate's
    rate stays at 0.5 once it gets there, to the force's overshoot ``f dt / K`` against the joint's penalty ``K``. With
    ``joint_velocity_limits=False`` the limit is not read.
    """
    for kind in ("revolute", "prismatic", "d6 linear", "universal"):
        with test.subTest(kind):
            rate, K, force = _pushed(device, kind, 0.5)
            test.assertGreater(rate.max(), 0.49)
            np.testing.assert_allclose(rate[20:], 0.5, rtol=0.0, atol=2.0 * force * 0.01 / K + 1e-5)
            free, _, _ = _pushed(device, kind, 0.5, enabled=False)
            test.assertGreater(free[-1], 2.0)


def test_joint_act_is_an_actuators_input(test, device):
    """Take ``Control.joint_act`` as Newton's actuators do, through ``joint_f``.

    A box on a hinge: an actuator whose drive has no gains adds its feedforward ``joint_act`` of 0.5 N m into
    ``joint_f``, which turns the box as in SolverFeatherstone; ``joint_act`` without an actuator moves nothing, in
    either solver, which read ``joint_f`` and not ``joint_act``.
    """
    h = 0.01
    finals = {}
    for name, make in (
        ("uipc", lambda m: newton.solvers.SolverUIPC(m, newton.solvers.SolverUIPC.Config(**_TIGHT_ROTATIONS))),
        ("featherstone", newton.solvers.SolverFeatherstone),
    ):
        for actuated in (True, False):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
            link = builder.add_link()
            builder.add_shape_box(link, hx=0.2, hy=0.05, hz=0.05)
            builder.add_articulation([builder.add_joint_revolute(-1, link, axis=newton.Axis.Z)])
            model = builder.finalize(device=device)
            solver = make(model)
            control = model.control()
            control.joint_act = wp.full(1, 0.5, dtype=wp.float32, device=device)
            actuator = actuators.Actuator(
                indices=wp.array([0], dtype=wp.uint32, device=device),
                drive=actuators.DrivePD(
                    kp=wp.zeros(1, dtype=wp.float32, device=device), kd=wp.zeros(1, dtype=wp.float32, device=device)
                ),
            )
            s0, s1 = model.state(), model.state()
            for _ in range(50):
                control.joint_f.zero_()
                if actuated:
                    actuator.step(s0, control, dt=h)
                s0.clear_forces()
                solver.step(s0, s1, control, None, h)
                s0, s1 = s1, s0
            finals[name, actuated] = float(s0.joint_q.numpy()[0])
    test.assertGreater(finals["featherstone", True], 0.1)
    test.assertAlmostEqual(
        finals["uipc", True], finals["featherstone", True], delta=0.02 * finals["featherstone", True]
    )
    test.assertEqual(finals["featherstone", False], 0.0)
    test.assertAlmostEqual(finals["uipc", False], 0.0, delta=1e-6)


def test_captured_equal_eager(test, device):
    """Match the eager steps' states with captured steps of a planar D6 joint with every term on."""
    dof = {"target_ke": 20.0, "target_kd": 1.0, "friction": 0.2, "armature": 0.01, "damping": 0.1,
           "limit_lower": -0.5, "limit_upper": 0.5, "limit_ke": 100.0, "velocity_limit": 2.0}  # fmt: skip
    eager_model, model = _d6_model(device, "XY", "Z", **dof), _d6_model(device, "XY", "Z", **dof)
    q0, qd0 = [0.1, -0.1, 0.3], [1.0, -1.0, 1.0]
    eager = newton.solvers.SolverUIPC(eager_model)
    end = _run(eager_model, eager, 12, 0.01, _state(eager_model, q0, qd0))
    solver = newton.solvers.SolverUIPC(model)
    s0, s1 = _state(model, q0, qd0), model.state()
    solver.step(s0, s1, None, None, 0.01)  # loads the state, compiles the kernels
    with wp.ScopedCapture(device) as capture:
        solver.step(s1, s0, None, None, 0.01)
        solver.step(s0, s1, None, None, 0.01)
    for _ in range(5):
        wp.capture_launch(capture.graph)
    solver.step(s1, s0, None, None, 0.01)
    np.testing.assert_allclose(s0.body_q.numpy(), end.body_q.numpy(), atol=1e-6)
    np.testing.assert_allclose(s0.joint_q.numpy(), end.joint_q.numpy(), atol=1e-6)


@requires("uipc_warp")
class TestSolverUIPCD6(unittest.TestCase):
    """D6 joints of any axes, free joints' translation terms, velocity limits and joint_act."""


devices = get_cuda_test_devices()
for name, func in (
    ("test_coordinates_are_eval_iks", test_coordinates_are_eval_iks),
    ("test_against_featherstone", test_against_featherstone),
    ("test_axes_that_are_not_orthonormal", test_axes_that_are_not_orthonormal),
    ("test_free_joint_linear_drive", test_free_joint_linear_drive),
    ("test_velocity_limits", test_velocity_limits),
    ("test_joint_act_is_an_actuators_input", test_joint_act_is_an_actuators_input),
    ("test_captured_equal_eager", test_captured_equal_eager),
):
    add_function_test(TestSolverUIPCD6, name, func, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
