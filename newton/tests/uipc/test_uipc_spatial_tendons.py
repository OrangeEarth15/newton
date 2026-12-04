# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""SolverUIPC's MuJoCo spatial tendons (``features/tendons.py``), as libuipc-warp's spatial tendons.

* Closed forms on models of the MJCF importer: a box hangs from a tendon of a spring over a fixed cylinder, which the
  path wraps on its side site's side, where the spring holds its weight; over a pulley of divisor 2 the branch after
  it pulls with half the tension.
* The coefficients as SolverMuJoCo reads them: the spring length -1 as the length at the model's pose, a pair as a
  band, the damping, armature and friction loss, the limit's range, its stiffness in force space and from solref
  through the inverse weight ``J H^-1 J^T`` (the moment arm r of a hinged arm: ``r^2 / I``), the limit's damping.
* ``notify_model_changed``: new coefficients written in place; a moved site builds the solve again.
* Independent worlds step as each world alone; a spatial tendon's friction loss lowers the default Newton tolerances as
  a joint's friction does; a tendon of the world alone gets no term.
* MuJoCo's actuators on a spatial tendon: a position actuator holds the hanging box where its ``kp`` holds the weight
  (with the gear's square on the length's stiffness), a motor's control of the weight holds it still, and one clamped
  to its control range lets it fall at the closed-form acceleration; new gains in place.
* The refusals, each with its message: a wrap around a box, a path MuJoCo's compiler refuses, a side site inside its
  shape, an actuator of a spatial tendon that SolverUIPC cannot give it (activation dynamics, a bias that pushes the
  length away, a damping ratio, a force range), and a limit margin (``joint_terms``).
"""

import math
import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.uipc import solver_uipc
from newton.solvers import mujoco
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, requires

_TIGHT = {
    "newton_velocity_tolerance": 1e-6,
    "newton_transrate_tolerance": 1e-6,
    "newton_semi_implicit": False,
    "pcg_tolerance": 1e-10,
}

# a box of 0.1 m (1 kg) on a free joint whose top hangs from a spatial tendon: from a point of the world 0.4 m left of a
# fixed cylinder of radius 0.05 m (axis y, at height 1), over its top (a side site above it), down to the box's top
_HANGING = """<?xml version="1.0" ?>
<mujoco model="hanging">
  <option gravity="0 0 -9.81"/>
  <worldbody>
    <site name="anchor" pos="-0.4 0 1"/>
    <site name="above" pos="0 0 1.2"/>
    <geom name="wheel" type="cylinder" size="0.05 0.02" pos="0 0 1" zaxis="0 1 0" contype="0" conaffinity="0"/>
    <body name="box" pos="0.05 0 0.75">
      <freejoint/>
      <geom type="box" size="0.05 0.05 0.05" density="1000"/>
      <site name="top" pos="0 0 0.05"/>
    </body>
  </worldbody>
  <tendon>
    <spatial name="rope" {attributes}>
      <site site="anchor"/>
      <geom geom="wheel" sidesite="above"/>
      <site site="top"/>
    </spatial>
  </tendon>
</mujoco>
"""

# a hinged arm (about y at the origin) whose site at x = r, 0.3 m long, is pulled up by a tendon to a point of the
# world straight above it: the tendon's moment arm in joint space is r
_ARM = """<?xml version="1.0" ?>
<mujoco model="arm">
  <option gravity="0 0 0"/>
  <worldbody>
    <site name="up" pos="0.3 0 1"/>
    <body name="arm">
      <joint name="hinge" type="hinge" axis="0 1 0"/>
      <geom type="box" size="0.15 0.02 0.02" pos="0.15 0 0" density="1000"/>
      <site name="end" pos="0.3 0 0"/>
    </body>
  </worldbody>
  <tendon>
    <spatial name="t" {attributes}>
      <site site="up"/>
      <site site="end"/>
    </spatial>
  </tendon>
</mujoco>
"""


def _model(device, mjcf, worlds=1, **attributes):
    """The model of ``mjcf`` with the tendon's ``attributes`` (MJCF names), in ``worlds`` worlds."""
    text = mjcf.format(attributes=" ".join(f'{k}="{v}"' for k, v in attributes.items()))
    one = newton.ModelBuilder()
    one.add_mjcf(text, parse_sites=True)
    if worlds == 1:
        return one.finalize(device=device)
    builder = newton.ModelBuilder()
    for _ in range(worlds):
        builder.add_world(one)
    return builder.finalize(device=device)


def _run(model, solver, steps, dt):
    """The state after ``steps`` steps from the model's pose."""
    s0, s1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    for _ in range(steps):
        solver.step(s0, s1, None, None, dt)
        s0, s1 = s1, s0
    return s0


def _site(state, body, point):
    """A body point in the world."""
    q = state.body_q.numpy().astype(np.float64)[body]
    x, y, z, w = q[3:7]
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])  # fmt: skip
    return q[:3] + R @ np.asarray(point, np.float64)


def _over_the_wheel():
    """The fixed part of the hanging tendon: the tangent from the anchor to the wheel's top and the arc over it to its
    rightmost point, where the hanging branch leaves it straight down."""
    d, R = 0.4, 0.05
    return math.sqrt(d * d - R * R) + R * (math.pi - math.acos(R / d))


def test_a_box_hangs_over_a_cylinder(test, device):
    """Settle a box hanging from a spring tendon wrapped over a cylinder where the spring holds its weight.

    The box hangs from the tendon (500 N/m, spring length 0.6 m, critically damped) over the wheel, which the path wraps
    over its top on the side site's side. It settles where the spring holds its weight: the tendon's length is ``0.6 + m
    g / k`` (the fixed part over the wheel and the hanging branch), and the box's top is straight under the wheel's
    rightmost point.
    """
    k, m, g = 500.0, 1.0, 9.81
    model = _model(device, _HANGING, stiffness=k, springlength=0.6, damping=2.0 * math.sqrt(k * m))
    test.assertAlmostEqual(float(model.body_mass.numpy()[0]), m, delta=1e-5)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**_TIGHT))
    state = _run(model, solver, 200, 0.005)
    top = _site(state, 0, (0.0, 0.0, 0.05))
    length = _over_the_wheel() + (1.0 - top[2])
    # to 1e-5 m: the affine body gives under the 9.8 N at its top by about 2 micrometres (SolverUIPC's default body
    # stiffness at this step)
    test.assertAlmostEqual(length, 0.6 + m * g / k, delta=1e-5)
    test.assertAlmostEqual(top[0], 0.05, delta=2e-6)


def test_a_pulley_halves_its_branch(test, device):
    """Halve the length of a tendon's branch after a pulley of divisor 2.

    A tendon runs from a point of the world down to the box's top, then a pulley of divisor 2 and a branch from the
    box's top up to another point of the world. The box's top hangs where ``k (L - 0.6)`` times 1.5 holds its weight,
    ``L`` the first branch's length plus half the second's.
    """
    mjcf = """<?xml version="1.0" ?>
<mujoco model="pulley">
  <option gravity="0 0 -9.81"/>
  <worldbody>
    <site name="a" pos="0 0 1"/>
    <site name="b" pos="0 0 1.2"/>
    <body name="box" pos="0 0 0.5">
      <freejoint/>
      <geom type="box" size="0.05 0.05 0.05" density="1000"/>
      <site name="top" pos="0 0 0.05"/>
    </body>
  </worldbody>
  <tendon>
    <spatial name="t" {attributes}>
      <site site="a"/>
      <site site="top"/>
      <pulley divisor="2"/>
      <site site="top"/>
      <site site="b"/>
    </spatial>
  </tendon>
</mujoco>
"""
    k, m, g = 500.0, 1.0, 9.81
    # the box's height changes L 1.5 times as fast: k and the damping act on it 2.25 times as strongly
    model = _model(device, mjcf, stiffness=k, springlength=0.6, damping=2.0 * math.sqrt(k * m) / 1.5)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**_TIGHT))
    state = _run(model, solver, 200, 0.005)
    top = _site(state, 0, (0.0, 0.0, 0.05))
    length = (1.0 - top[2]) + 0.5 * (1.2 - top[2])
    # to 1e-5 m: the affine body gives under the 9.8 N at its top by about 2 micrometres (SolverUIPC's default body
    # stiffness at this step), which L takes 1.5 times
    test.assertAlmostEqual(length, 0.6 + m * g / (1.5 * k), delta=1e-5)


def test_coefficients(test, device):
    """Read a spatial tendon's coefficients as SolverMuJoCo reads them.

    Stiffness, damping, armature and friction loss are taken as they are; a spring length pair as a band, and -1 as the
    length at the model's pose. The limit takes its range, and its stiffness in force space, or from solref ``(T,
    zeta)`` and solimp's ``d_max`` as ``1 / (T^2 zeta^2 w)``, ``w = (r^2 / I) (1 - d_max)``, with the arm's inverse
    weight ``r^2 / I`` (r = 0.3 m, I its inertia about the hinge). Its damping is ``2 / (T w)``, which the tendon takes
    past a bound.
    """
    attributes = {"stiffness": 3.0, "damping": 0.5, "armature": 0.2, "frictionloss": 0.1, "springlength": "0.8 0.9",
                  "limited": "true", "range": "0.5 1.5", "solreflimit": "0.05 0.8", "solimplimit": "0.9 0.95 0.001"}  # fmt: skip
    model = _model(device, _ARM, **attributes)
    solver = newton.solvers.SolverUIPC(model)
    plan = solver._features.tendons.plan
    tendons = plan.tendons
    for name, array, value in (
        ("spring", tendons.spring, 3.0), ("spring_lower", tendons.spring_lower, 0.8),
        ("spring_upper", tendons.spring_upper, 0.9), ("damping", tendons.damping, 0.5),
        ("armature", tendons.armature, 0.2), ("friction", tendons.friction, 0.1),
        ("limit_lower", tendons.limit_lower, 0.5), ("limit_upper", tendons.limit_upper, 1.5),
    ):  # fmt: skip
        test.assertAlmostEqual(float(array.numpy()[0]), value, delta=1e-6, msg=name)
    m = float(model.body_mass.numpy()[0])
    inertia = m * (0.3 * 0.3 + 0.04 * 0.04) / 12.0 + m * 0.15 * 0.15  # the box about the hinge
    w = 0.3 * 0.3 / inertia * (1.0 - 0.95)
    ke_before = float(tendons.limit_ke.numpy()[0])
    test.assertAlmostEqual(ke_before * (0.05 * 0.05 * 0.8 * 0.8 * w), 1.0, delta=1e-5)
    test.assertAlmostEqual(float(tendons.limit_kd.numpy()[0]) * (0.05 * w) / 2.0, 1.0, delta=1e-5)
    # stepping at different dt does not rewrite physical limit_ke on the device
    solver.step(model.state(), model.state(), None, None, 0.01)
    test.assertEqual(float(tendons.limit_ke.numpy()[0]), ke_before)
    solver.step(model.state(), model.state(), None, None, 0.0025)
    test.assertEqual(float(tendons.limit_ke.numpy()[0]), ke_before)
    # in force space; the spring length -1: the length at the model's pose, 1 m
    model = _model(device, _ARM, stiffness=3.0, springlength=-1, limited="true", range="0.5 1.5")
    model.mujoco.tendon_solref_limit_mode.fill_(0)  # force space
    model.mujoco.tendon_limit_ke.fill_(250.0)
    model.mujoco.tendon_limit_kd.fill_(4.0)
    solver = newton.solvers.SolverUIPC(model)
    tendons = solver._features.tendons.plan.tendons
    test.assertAlmostEqual(float(tendons.limit_ke.numpy()[0]), 250.0, delta=1e-12)
    test.assertAlmostEqual(float(tendons.limit_kd.numpy()[0]), 4.0, delta=1e-12)
    test.assertAlmostEqual(float(tendons.spring_lower.numpy()[0]), 1.0, delta=1e-12)
    test.assertAlmostEqual(float(tendons.spring_upper.numpy()[0]), 1.0, delta=1e-12)


def test_linear_limit(test, device):
    """Hold a hanging box on a spatial tendon's linear limit at overshoot ``F / limit_ke`` independent of ``dt``.

    The hanging box (1 kg, gravity 9.81 m/s^2) rests past the tendon's upper limit of 0.68 m with force-space stiffness
    ``limit_ke = 500 N/m`` (overshoot 19.62 mm; old cubic 4.43 mm) and ``2e3 N/m`` (overshoot 4.905 mm; old cubic
    2.215 mm), within 1% of ``F / limit_ke``, and with the same ``limit_ke`` at ``dt = 1/60 s`` and ``dt = 1/240 s``
    without rewriting the limit array.
    """
    m, g = 1.0, 9.81
    for ke in (500.0, 2.0e3):
        expected = m * g / ke
        for dt in (1.0 / 60.0, 1.0 / 240.0):
            with test.subTest(limit_ke=ke, dt=dt):
                model = _model(device, _HANGING, limited="true", range="0.5 0.68", damping=2.0 * math.sqrt(ke * m))
                model.mujoco.tendon_solref_limit_mode.fill_(0)  # force space
                model.mujoco.tendon_limit_ke.fill_(ke)
                model.mujoco.tendon_limit_kd.fill_(0.0)
                solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**_TIGHT))
                state = _run(model, solver, round(1.5 / dt), dt)
                top = _site(state, 0, (0.0, 0.0, 0.05))
                length = _over_the_wheel() + (1.0 - top[2])
                overshoot = length - 0.68
                test.assertAlmostEqual(overshoot / expected, 1.0, delta=1e-2)
                test.assertEqual(float(solver._features.tendons.plan.tendons.limit_ke.numpy()[0]), ke)


def test_notify(test, device):
    """Write new tendon coefficients in place and rebuild the solve for a moved site.

    New coefficients (``TENDON_PROPERTIES``) are written into the tendons in place, with the limit's stiffness that new
    masses give (``BODY_INERTIAL_PROPERTIES``); a site moved (``SHAPE_PROPERTIES``) builds the solve again.
    """
    model = _model(device, _ARM, stiffness=3.0, limited="true", range="0.5 1.5")
    solver = newton.solvers.SolverUIPC(model)
    tendons, engine = solver._features.tendons.plan.tendons, solver._engine
    ke = float(tendons.limit_ke.numpy()[0])
    model.mujoco.tendon_stiffness.fill_(7.0)
    model.mujoco.tendon_damping.fill_(0.25)
    solver.notify_model_changed(newton.ModelFlags.TENDON_PROPERTIES)
    test.assertIs(solver._engine, engine)
    test.assertIs(solver._features.tendons.plan.tendons, tendons)
    test.assertEqual(float(tendons.spring.numpy()[0]), 7.0)
    test.assertEqual(float(tendons.damping.numpy()[0]), 0.25)
    model.body_mass.assign(2.0 * model.body_mass.numpy())
    model.body_inertia.assign(2.0 * model.body_inertia.numpy())
    solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
    test.assertIs(solver._engine, engine)
    test.assertAlmostEqual(float(tendons.limit_ke.numpy()[0]) / ke, 2.0, delta=1e-5)
    # Changing joint armature and notifying with DOF inertial / DOF properties updates solref limits in place
    fk_state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, fk_state)
    base_inertia = float(newton.eval_mass_matrix(model, fk_state).numpy()[0, 0, 0])
    for multiple, flag in (
        (1.0, newton.ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES),
        (2.0, newton.ModelFlags.JOINT_DOF_PROPERTIES),
    ):
        with test.subTest(flag=flag):
            model.joint_armature.fill_(multiple * base_inertia)
            solver.notify_model_changed(flag)
            test.assertIs(solver._engine, engine)
            test.assertIs(solver._features.tendons.plan.tendons, tendons)
            fresh = newton.solvers.SolverUIPC(model)
            np.testing.assert_allclose(
                tendons.limit_ke.numpy(), fresh._features.tendons.plan.tendons.limit_ke.numpy(), rtol=1e-12
            )
            np.testing.assert_allclose(
                tendons.limit_kd.numpy(), fresh._features.tendons.plan.tendons.limit_kd.numpy(), rtol=1e-12
            )
            test.assertAlmostEqual(float(tendons.limit_ke.numpy()[0]) / (2.0 * ke), 1.0 + multiple, delta=1e-5)
    xform = model.shape_transform.numpy()
    sites = np.flatnonzero(model.shape_flags.numpy() & int(newton.ShapeFlags.SITE))
    xform[sites[-1], 0] += 0.01
    model.shape_transform.assign(xform)
    solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
    test.assertIsNot(solver._engine, engine)


def test_worlds(test, device):
    """Settle each of three independent worlds of the hanging box as the model of one world does."""
    attributes = {"stiffness": 500.0, "springlength": 0.6, "damping": 44.7}
    one = _model(device, _HANGING, **attributes)
    three = _model(device, _HANGING, 3, **attributes)
    alone = _run(
        one, newton.solvers.SolverUIPC(one, newton.solvers.SolverUIPC.Config(**_TIGHT)), 40, 0.005
    ).body_q.numpy()
    worlds = _run(
        three, newton.solvers.SolverUIPC(three, newton.solvers.SolverUIPC.Config(**_TIGHT)), 40, 0.005
    ).body_q.numpy()
    for k in range(3):
        np.testing.assert_allclose(worlds[k], alone[0], rtol=0, atol=1e-6)


def test_friction_lowers_the_tolerances(test, device):
    """Lower the default Newton tolerances for a spatial tendon's friction loss as for joint friction.

    A spatial tendon's friction loss gives the model the Newton tolerances of a model with joint friction, 0.4
    ``eps_velocity``, where they are left at their default.
    """
    solver = newton.solvers.SolverUIPC(_model(device, _ARM, stiffness=3.0, frictionloss=0.5))
    bound = solver_uipc._FRICTION_TOLERANCE * solver._config.eps_velocity
    test.assertEqual(solver._config.newton_velocity_tol, bound)
    test.assertEqual(solver._config.newton_transrate_tol, bound)


def test_a_tendon_of_the_world_alone(test, device):
    """Add no term for a spatial tendon whose sites are all of the world.

    Such a tendon has a constant length and no force, as in MuJoCo.
    """
    builder = newton.ModelBuilder()
    body = builder.add_body()
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    a = builder.add_site(-1, xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()))
    b = builder.add_site(-1, xform=wp.transform((0.5, 0.0, 1.0), wp.quat_identity()))
    mujoco.add_tendon_spatial(builder, [mujoco.TendonWrapSite(s) for s in (a, b)], stiffness=10.0)
    solver = newton.solvers.SolverUIPC(builder.finalize(device=device))
    test.assertIsNone(solver._features.tendons.plan)


def _drop_from_rest(a, dt, n, integrator):
    """The drop after ``n`` steps of ``dt`` of a body that starts at rest under the constant acceleration ``a``: implicit
    Euler's ``a dt^2 n (n + 1) / 2``, or BDF2's recurrence, which starts with an implicit Euler step (SolverUIPC's
    ``bdf2_start``): ``v' = (4 v_n - v_(n-1) + 2 dt a) / 3``, ``x' = (4 x_n - x_(n-1) + 2 dt v') / 3``."""
    if integrator != "bdf2":
        return a * dt * dt * n * (n + 1) / 2.0
    x, v = [0.0, a * dt * dt], [0.0, a * dt]
    for _ in range(n - 1):
        v.append((4.0 * v[-1] - v[-2] + 2.0 * dt * a) / 3.0)
        x.append((4.0 * x[-1] - x[-2] + 2.0 * dt * v[-1]) / 3.0)
    return x[n]


def _run_controlled(model, solver, steps, dt, ctrl):
    """The state after ``steps`` steps from the model's pose with the actuators' controls ``ctrl``."""
    control = model.control()
    control.mujoco.ctrl.assign(np.asarray(ctrl, np.float32))
    s0, s1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    for _ in range(steps):
        solver.step(s0, s1, control, None, dt)
        s0, s1 = s1, s0
    return s0


def test_actuators(test, device):
    """Drive a spatial tendon by MuJoCo's actuators with MuJoCo's force on its length.

    The hanging box on a tendon without a spring: a position actuator (``kp`` 500, ``kv`` critical) of control 0.5
    holds it where ``kp (L - 0.5)`` holds its weight; with a gear of 2 the actuator's length is ``2 L``, so a control of
    1 holds the tendon at ``0.5 + m g / (4 kp)``. A motor of control ``-m g`` holds the box still; one whose control
    range clamps a control of -100 to -5 lets it fall at ``g - 5 / m``. The step's drive, force and damping are on the
    tendon; new gains (``ACTUATOR_PROPERTIES``) are written in place.
    """
    k, m, g, dt = 500.0, 1.0, 9.81, 0.005
    for gear in (1.0, 2.0):
        with test.subTest(gear=gear):
            K = gear * gear * k  # the stiffness on the tendon's length
            kv = 2.0 * math.sqrt(K * m) / (gear * gear)  # critical on the tendon's length
            actuator = f'<position tendon="rope" kp="{k}" kv="{kv}" gear="{gear}"/>'
            model = _model(device, _HANGING.replace("</tendon>", f"</tendon><actuator>{actuator}</actuator>"))
            solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**_TIGHT))
            state = _run_controlled(model, solver, 200, dt, [0.5 * gear])
            tendons = solver._features.tendons.plan.tendons
            test.assertAlmostEqual(float(tendons.drive.numpy()[0]), K, delta=1e-9)
            test.assertAlmostEqual(float(tendons.drive_target.numpy()[0]), 0.5, delta=1e-6)
            test.assertAlmostEqual(float(tendons.damping.numpy()[0]), gear * gear * kv, delta=1e-4)
            top = _site(state, 0, (0.0, 0.0, 0.05))
            # to 1e-5 m, as test_a_box_hangs_over_a_cylinder: the affine body gives under the weight at its top
            test.assertAlmostEqual(_over_the_wheel() + (1.0 - top[2]), 0.5 + m * g / K, delta=1e-5)
    motor = '<motor tendon="rope" ctrlrange="-5 0" ctrllimited="{limited}"/>'
    for limited, ctrl, fall in (("false", -m * g, 0.0), ("true", -100.0, g - 5.0 / m)):
        with test.subTest(limited=limited):
            mjcf = _HANGING.replace("</tendon>", f"</tendon><actuator>{motor.format(limited=limited)}</actuator>")
            model = _model(device, mjcf)
            solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**_TIGHT))
            state = _run_controlled(model, solver, 20, dt, [ctrl])
            tendons = solver._features.tendons.plan.tendons
            test.assertEqual(float(tendons.drive.numpy()[0]), 0.0)
            test.assertAlmostEqual(float(tendons.force.numpy()[0]), max(ctrl, -5.0) if limited == "true" else ctrl,
                                   delta=1e-6)  # fmt: skip
            # the box from rest, under the integrator's recurrence: implicit Euler's drop after n steps is
            # a h^2 n (n + 1) / 2; BDF2's starts with an implicit Euler step (_drop_from_rest)
            drop = 0.75 - float(state.body_q.numpy()[0][2])
            test.assertAlmostEqual(drop, _drop_from_rest(fall, dt, 20, solver._config.integrator), delta=1e-5)
    model = _model(
        device, _HANGING.replace("</tendon>", '</tendon><actuator><position tendon="rope" kp="10"/></actuator>')
    )
    solver = newton.solvers.SolverUIPC(model)
    engine = solver._engine
    model.mujoco.actuator_gainprm.assign(np.array([[20.0] + [0.0] * 9], np.float32))
    model.mujoco.actuator_biasprm.assign(np.array([[0.0, -20.0, -3.0] + [0.0] * 7], np.float32))
    solver.notify_model_changed(newton.ModelFlags.ACTUATOR_PROPERTIES)
    test.assertIs(solver._engine, engine)
    _run_controlled(model, solver, 1, dt, [0.4])
    tendons = solver._features.tendons.plan.tendons
    test.assertAlmostEqual(float(tendons.drive.numpy()[0]), 20.0, delta=1e-9)
    test.assertAlmostEqual(float(tendons.drive_target.numpy()[0]), 0.4, delta=1e-6)
    test.assertAlmostEqual(float(tendons.damping.numpy()[0]), 3.0, delta=1e-9)


def _refusal(test, model, **options):
    with test.assertRaises(NotImplementedError) as caught:
        newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**options))
    return str(caught.exception)


def test_refusals(test, device):
    """Refuse the tendons that SolverUIPC does not simulate, each with its message.

    The refused cases are a wrap around a box, a side site inside the shape it wraps, paths that MuJoCo's compiler
    refuses, a path of one entry, the actuators of a spatial tendon SolverUIPC cannot give it, and, through
    ``joint_terms``, a limit margin.
    """

    def wrapped(geom: str, path: str | None = None, side: str = "") -> newton.Model:
        mjcf = f"""<?xml version="1.0" ?>
<mujoco><worldbody>
  <site name="s0" pos="-0.3 0 1"/>
  <body name="b" pos="0 0 1"><freejoint/>{geom}<site name="s1" pos="0.3 0 0"/><site name="in" pos="0.01 0 0"/></body>
</worldbody><tendon><spatial stiffness="1">{path or '<site site="s0"/><geom geom="g" ' + side + '/><site site="s1"/>'}
</spatial></tendon></mujoco>"""
        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, parse_sites=True)
        return builder.finalize(device=device)

    box = '<geom name="g" type="box" size="0.05 0.05 0.05" contype="0" conaffinity="0"/>'
    sphere = '<geom name="g" type="sphere" size="0.05" contype="0" conaffinity="0"/>'
    message = _refusal(test, wrapped(box))
    test.assertRegex(
        message, "SolverUIPC: MuJoCo's spatial tendon 0 wraps shape [0-9]+, a BOX; wrap it around a sphere"
    )
    message = _refusal(test, wrapped(sphere, side='sidesite="in"'))
    test.assertRegex(message, "spatial tendon 0 has its side site [0-9]+ inside the shape [0-9]+ it wraps \\(an inside")
    for path, what in (
        ('<geom geom="g"/><site site="s0"/><site site="s1"/>', "tendon 0's sphere at entry 0 is not between two sites"),
        ('<site site="s0"/><site site="s1"/><pulley divisor="2"/>', "tendon 0's path ends with a pulley"),
        ('<site site="s0"/><site site="s1"/><pulley divisor="2"/><pulley divisor="2"/><site site="s1"/>'
         '<site site="s0"/>', "tendon 0 has two pulleys in a row at entry 3"),
        ('<site site="s0"/><site site="s1"/><pulley divisor="0"/><site site="s1"/><site site="s0"/>',
         "tendon 0, entry 2: divisor must be finite and positive"),
        ('<site site="s0"/><pulley divisor="2"/><site site="s1"/><site site="s0"/>',
         "tendon 0's site at entry 0 has no neighbour but pulleys"),
    ):  # fmt: skip
        with test.subTest(what):
            test.assertIn(f"SolverUIPC: MuJoCo's spatial {what}", _refusal(test, wrapped(sphere, path)))
    test.assertIn(
        "SolverUIPC: MuJoCo's spatial tendon 0's path must contain at least two entries",
        _refusal(test, wrapped(sphere, '<site site="s0"/>')),
    )
    for actuator, what in (
        ('<general tendon="t" dyntype="filter" dynprm="0.1"/>', "has activation dynamics"),
        ('<general tendon="t" biastype="affine" biasprm="0 5 0"/>', "has a bias coefficient of the length of 5"),
        ('<position tendon="t" kp="10" dampratio="1"/>', "has a bias coefficient of the rate of 1, a damping ratio"),
        ('<position tendon="t" kp="10" forcerange="-1 1"/>', "has a force range"),
    ):
        with test.subTest(actuator):
            actuated = _ARM.replace("</tendon>", f"</tendon><actuator>{actuator}</actuator>")
            test.assertIn(f"SolverUIPC: MuJoCo's actuator 0, which drives the spatial tendon 0, {what}",
                          _refusal(test, _model(device, actuated)))  # fmt: skip
    # what joint_terms refuses of every MuJoCo tendon: a limit margin
    test.assertIn("has a limit margin of 0.01", _refusal(test, _model(device, _ARM, margin=0.01, range="0 1")))


@requires("uipc_warp")
class TestSolverUIPCSpatialTendons(unittest.TestCase):
    """MuJoCo's spatial tendons: closed forms, coefficients, notifications, worlds and refusals."""


devices = get_cuda_test_devices()
for name, func in (
    ("test_a_box_hangs_over_a_cylinder", test_a_box_hangs_over_a_cylinder),
    ("test_a_pulley_halves_its_branch", test_a_pulley_halves_its_branch),
    ("test_coefficients", test_coefficients),
    ("test_linear_limit", test_linear_limit),
    ("test_notify", test_notify),
    ("test_worlds", test_worlds),
    ("test_friction_lowers_the_tolerances", test_friction_lowers_the_tolerances),
    ("test_a_tendon_of_the_world_alone", test_a_tendon_of_the_world_alone),
    ("test_actuators", test_actuators),
    ("test_refusals", test_refusals),
):
    add_function_test(TestSolverUIPCSpatialTendons, name, func, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
