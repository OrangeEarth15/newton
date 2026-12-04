# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""SolverUIPC's routed tendons (``features/routed_tendons.py``): Newton's own tendons, routed over anchors, pinholes and
rollers, as libuipc-warp's routed tendons.

* Closed forms: Atwood's machine of 1 kg and 3 kg on vertical sliders through two frictionless pinholes accelerates at
  ``(m2 - m1) g / (m1 + m2)`` with one tension; over a fixed roller of capstan friction 0.2 (wrap pi) the cable slides
  at Euler and Eytelwein's ratio ``T2 / T1 = exp(mu pi)``, and with 0.5 (``exp(mu pi) > 3``) it holds the weights; over
  a pulley turning on a hinge without slip the weights accelerate at ``(m2 - m1) g / (m1 + m2 + I / R^2)`` and the rim
  moves with the cable; a frictionless pulley does not turn.
* The solver's tendon attributes before the first step (the material measured at the model's pose, the tangent points,
  the total cable) and the tendons' history in the states: a step loads a state's history where it differs from what
  the solver wrote, a reset writes the reset history into the state it is given, ``notify_model_changed`` takes new
  coefficients in place and refuses new geometry.
* Capstan friction keeps the default Newton tolerances.
"""

import math
import unittest

import numpy as np
import warp as wp

import newton
from newton import Axis, TendonGuide, TendonGuideType
from newton._src.solvers.uipc import solver_uipc
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, requires

G = 9.81
_TIGHT = {
    "newton_velocity_tolerance": 1e-6,
    "newton_transrate_tolerance": 1e-6,
    "newton_semi_implicit": False,
    "pcg_tolerance": 1e-10,
}
# the closed forms below are those of converged implicit-Euler steps: their runs take implicit Euler and the barrier
# pipeline, whose Newton loop ends on its tolerance, whatever defaults a test run gives SolverUIPC. The cable rings (a
# damping ratio of 0.04 at 58 Hz), which implicit Euler's steps of 0.01 s damp within the 25 steps and BDF2's do not
# (its acceleration over the last 8 steps is 1.9e-4 off, and 14% off at steps of 2.5 ms); AL-IPC's step ends on its
# progress weight, which semi_implicit=False lets come after the first Newton iterations (the pulley's acceleration 2%
# off; exact with AL-IPC's semi_implicit=True). libuipc-warp's test_routed_tendons checks the routes under BDF2.
_CLOSED_FORMS = {**_TIGHT, "integrator": "bdf1", "contact_constitution": "ipc"}


def _weight(builder, x, mass, half=0.05):
    """A box of ``mass`` (its shape massless) at (x, 0, 1) on a vertical slider (a D6 joint of the z axis)."""
    body = builder.add_link(xform=wp.transform(p=wp.vec3(x, 0.0, 1.0)), mass=mass, inertia=wp.mat33(np.eye(3) * 0.01))
    builder.add_shape_box(body, hx=half, hy=half, hz=half, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
    joint = builder.add_joint_d6(
        parent=-1,
        child=body,
        linear_axes=[newton.ModelBuilder.JointDofConfig(axis=Axis.Z)],
        parent_xform=wp.transform(p=wp.vec3(x, 0.0, 1.0)),
    )
    builder.add_articulation([joint])
    return body


def _atwood(device, middle, m1=1.0, m2=3.0, pulley=None):
    """Two weights 0.1 m either side of x = 0 under a kinematic base at z = 2, the route ``middle(base, pulley)``
    between their tops; with ``pulley`` (its mass and half extents) a box at z = 1.5 on a hinge about y."""
    builder = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, -G))
    base = builder.add_body(xform=wp.transform(p=wp.vec3(0.0, 0.0, 2.0)), mass=0.0, is_kinematic=True)
    p = None
    if pulley is not None:
        mass, half = pulley
        inertia = mass * np.diag(
            [half[1] ** 2 + half[2] ** 2, half[0] ** 2 + half[2] ** 2, half[0] ** 2 + half[1] ** 2]
        )
        p = builder.add_link(xform=wp.transform(p=wp.vec3(0.0, 0.0, 1.5)), mass=mass, inertia=wp.mat33(inertia / 3.0))
        builder.add_shape_box(p, hx=half[0], hy=half[1], hz=half[2], cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
        hinge = builder.add_joint_revolute(-1, p, axis=Axis.Y, parent_xform=wp.transform(p=wp.vec3(0.0, 0.0, 1.5)))
        builder.add_articulation([hinge])
    w1 = _weight(builder, -0.1, m1)
    w2 = _weight(builder, 0.1, m2)
    span = {"compliance": 1.0e-5, "damping": 20.0, "rest_length": -1.0}
    route = [TendonGuide(body=w1, offset=(0.0, 0.0, 0.05))]
    route += middle(base, p, span)
    route.append(TendonGuide(body=w2, offset=(0.0, 0.0, 0.05), **span))
    builder.add_tendon(route)
    return builder.finalize(device=device), w1, w2, p


def _run(model, frames, dt=0.01, **options):
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**{**_CLOSED_FORMS, **options}))
    a, b = model.state(), model.state()
    z = [a.body_q.numpy()[:, 2].copy()]
    q = [a.body_q.numpy().copy()]
    for _ in range(frames):
        solver.step(a, b, None, None, dt)
        a, b = b, a
        z.append(a.body_q.numpy()[:, 2].copy())
        q.append(a.body_q.numpy().copy())
    return solver, np.array(z), np.array(q), a


def test_atwood_through_pinholes(test, device):
    """1 kg and 3 kg through two frictionless pinholes of the base: the weights accelerate at ``(m2 - m1) g / (m1 +
    m2)`` and the three spans hold one tension ``2 m1 m2 g / (m1 + m2)``."""

    def pinholes(base, _p, span):
        kind = TendonGuideType.PINHOLE
        return [TendonGuide(body=base, guide_type=kind, offset=(-0.1, 0.0, -0.5), **span),
                TendonGuide(body=base, guide_type=kind, offset=(0.1, 0.0, -0.5), **span)]  # fmt: skip

    model, w1, w2, _ = _atwood(device, pinholes)
    solver, z, _, _ = _run(model, 25)
    a = np.diff(np.diff(z, axis=0), axis=0) / 0.01**2
    ref = 2.0 * G / 4.0
    test.assertAlmostEqual(a[-8:, w1].mean() / ref, 1.0, delta=1e-4)
    test.assertAlmostEqual(-a[-8:, w2].mean() / ref, 1.0, delta=1e-4)
    np.testing.assert_allclose(solver.tendon_segment_material_tension.numpy(), 2.0 * 3.0 * G / 4.0, rtol=1e-3)


def test_capstan_over_a_fixed_roller(test, device):
    """Over a roller of the base (radius 0.1 m, wrap pi): with mu = 0.2 the cable slides at ``T2 / T1 = exp(mu pi)``,
    the weights accelerating at ``g (m2 - m1 r) / (m2 + m1 r)``; with mu = 0.5 (``exp(mu pi) > 3``) it holds them, the
    tensions their weights, still to 1e-4 m/s (the float32 rounding of the positions) once the first step has loaded
    the cable and the spring has rung down (the capstan bound lags the tensions at the step's start, which the first
    step starts without)."""
    for mu in (0.2, 0.5):
        with test.subTest(mu=mu):

            def over(base, _p, span, mu=mu):
                return [TendonGuide(body=base, guide_type=TendonGuideType.ROLLER, offset=(0.0, 0.0, -0.5),
                                    axis=(0.0, 1.0, 0.0), radius=0.1, orientation=1, mu=mu, **span)]  # fmt: skip

            model, w1, _, _ = _atwood(device, over)
            solver, z, _, _ = _run(model, 25)
            T = solver.tendon_segment_material_tension.numpy()
            r = math.exp(mu * math.pi)
            if mu == 0.2:
                test.assertAlmostEqual(T[1] / T[0] / r, 1.0, delta=1e-4)
                a = (np.diff(np.diff(z[:, w1])) / 0.01**2)[-8:].mean()
                test.assertAlmostEqual(a / (G * (3.0 - r) / (3.0 + r)), 1.0, delta=1e-3)
            else:
                np.testing.assert_allclose(T, [G, 3.0 * G], rtol=1e-3)
                test.assertLess(np.abs(np.diff(z[10:, w1]) / 0.01).max(), 1e-4)


def test_pulley_without_slip(test, device):
    """Over a pulley of 2 kg (a box of half extents 0.1, 0.02, 0.1 m) turning on a hinge, mu = 10: the rim moves with the cable
    and the weights accelerate at ``(m2 - m1) g / (m1 + m2 + I / R^2)``; frictionless, the pulley does not turn and they
    accelerate as through a pinhole."""
    R, mass, half = 0.1, 2.0, (0.1, 0.02, 0.1)
    inertia = mass * (half[0] ** 2 + half[2] ** 2) / 3.0
    for mu in (10.0, 0.0):
        with test.subTest(mu=mu):

            def over(_base, p, span, mu=mu):
                return [TendonGuide(body=p, guide_type=TendonGuideType.ROLLER, axis=(0.0, 1.0, 0.0), radius=R,
                                    orientation=1, mu=mu, **span)]  # fmt: skip

            model, w1, _, p = _atwood(device, over, pulley=(mass, half))
            _, z, q, _ = _run(model, 25)
            a = (np.diff(np.diff(z[:, w1])) / 0.01**2)[-8:].mean()
            ref = 2.0 * G / (4.0 + (inertia / R**2 if mu else 0.0))
            test.assertAlmostEqual(a / ref, 1.0, delta=2e-3)
            angle = 2.0 * np.arctan2(q[-1, p, 4], q[-1, p, 6])
            if mu:
                test.assertAlmostEqual(abs(angle) * R / (z[-1, w1] - z[0, w1]), 1.0, delta=1e-2)
            else:
                test.assertLess(abs(angle), 1e-6)


def _straight(device, rest=0.9, compliance=0.01, world=False):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    a = -1 if world else builder.add_body(mass=0.0)
    b = builder.add_body(xform=wp.transform(p=(1.0, 0.0, 0.0)), mass=0.0)
    builder.add_tendon([TendonGuide(body=a), TendonGuide(body=b, compliance=compliance, rest_length=rest)])
    return builder.finalize(device=device)


def test_attributes_and_history(test, device):
    """Before the first step the solver holds the material and tangent points at the model's pose and the total cable;
    a step loads the history of a state that differs from what the solver wrote, and the tension follows; a reset
    writes the reset history into the state it is given; ``notify_model_changed`` takes a new compliance in place and a
    new rest length as the reset's, and refuses new geometry."""
    model = _straight(device)
    solver = newton.solvers.SolverUIPC(model)
    np.testing.assert_allclose(solver.tendon_segment_rest_length.numpy(), [0.9], atol=1e-7)
    np.testing.assert_allclose(solver.tendon_segment_attachment_r.numpy(), [[1.0, 0.0, 0.0]], atol=1e-7)
    np.testing.assert_allclose(solver.tendon_total_cable.numpy(), [0.9], atol=1e-7)
    a, b = model.state(), model.state()
    solver.step(a, b, None, None, 0.01)
    np.testing.assert_allclose(b.tendon_segment_rest_length.numpy(), [0.9], atol=1e-7)
    np.testing.assert_allclose(solver.tendon_segment_material_tension.numpy(), [10.0], atol=1e-4)
    test.assertTrue(b._tendon_initialized.numpy()[0])
    b.tendon_segment_rest_length.fill_(0.7)
    solver.step(b, a, None, None, 0.01)
    np.testing.assert_allclose(solver.tendon_segment_material_tension.numpy(), [30.0], atol=1e-4)
    solver.reset(a)
    np.testing.assert_allclose(a.tendon_segment_rest_length.numpy(), [0.9], atol=1e-7)
    model.tendon_segment_compliance.fill_(0.02)
    model.tendon_segment_rest_length.fill_(0.5)
    solver.notify_model_changed(newton.ModelFlags.TENDON_PROPERTIES)
    solver.step(a, b, None, None, 0.01)
    np.testing.assert_allclose(b.tendon_segment_rest_length.numpy(), [0.9], atol=1e-7)
    np.testing.assert_allclose(solver.tendon_segment_material_tension.numpy(), [5.0], atol=1e-4)
    solver.reset(b)
    np.testing.assert_allclose(b.tendon_segment_rest_length.numpy(), [0.5], atol=1e-7)
    model.tendon_guide_offset.fill_(0.1)
    with test.assertRaisesRegex(ValueError, "requires reconstructing"):
        solver.notify_model_changed(newton.ModelFlags.TENDON_PROPERTIES)


def test_capstan_friction_takes_a_second_newton_direction(test, device):
    """Capstan friction makes every step take a second Newton direction (``newton_min_iter`` 1, 2 under AL-IPC, whose
    loop counts the step it has taken): a step's friction acts on the cable's slide since the step's start, so its
    first direction holds the cable fast at every guide, and on a stiff cable it lies below the step tolerance even
    where the cable slides. The tolerances stay the defaults (the friction is smoothed far below them). A frictionless
    route takes libuipc's 0, and friction set in place builds the solve again with the second direction."""

    def solver(mu, **options):
        # a cable from a point of the world 1 m above a pinhole of a kinematic body, bent there by 90 degrees to a box
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        a = builder.add_body(mass=0.0)
        b = builder.add_body(xform=wp.transform(p=(1.0, 0.0, 0.0)), mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.add_tendon([TendonGuide(body=-1, offset=(0.0, 0.0, 1.0)), TendonGuide(body=a,
                            guide_type=TendonGuideType.PINHOLE, mu=mu, compliance=0.01),
                            TendonGuide(body=b, compliance=0.01)])  # fmt: skip
        config = newton.solvers.SolverUIPC.Config(**options) if options else None
        return newton.solvers.SolverUIPC(builder.finalize(device=device), config)

    from uipc_warp.ext.routed_tendons import min_newton_iter  # noqa: PLC0415

    gripping = solver(0.3)
    defaults = solver_uipc._default_tolerances(False, gripping._config.eps_velocity)
    test.assertEqual(gripping._config.newton_min_iter, min_newton_iter(gripping._config))
    test.assertEqual(solver(0.3, contact_constitution="ipc")._config.newton_min_iter, 1)
    test.assertEqual(gripping._config.newton_velocity_tol, defaults["newton_velocity_tol"])
    test.assertEqual(gripping._config.newton_transrate_tol, defaults["newton_transrate_tol"])
    state_0, state_1 = gripping.model.state(), gripping.model.state()
    for _ in range(3):
        gripping.step(state_0, state_1, None, None, 0.01)
        state_0, state_1 = state_1, state_0
        test.assertGreaterEqual(gripping.frame_stats()["newton_iterations"], 2)
    test.assertEqual(solver(0.3, contact_constitution="al-ipc")._config.newton_min_iter, 2)
    frictionless = solver(0.0)
    test.assertEqual(frictionless._config.newton_min_iter, 0)
    engine = frictionless._engine
    frictionless.model.tendon_guide_mu.assign(np.array([0.0, 0.3, 0.0], np.float32))
    frictionless.notify_model_changed(newton.ModelFlags.TENDON_PROPERTIES)
    test.assertIsNot(frictionless._engine, engine)
    test.assertEqual(frictionless._config.newton_min_iter, min_newton_iter(frictionless._config))


@requires("uipc_warp")
class TestSolverUIPCRoutedTendons(unittest.TestCase):
    """Newton's own tendons: closed forms, the solver's attributes, the history in the states, notifications."""


devices = get_cuda_test_devices()
for name, func in sorted((n, f) for n, f in list(globals().items()) if n.startswith("test_") and callable(f)):
    add_function_test(TestSolverUIPCRoutedTendons, name, func, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
