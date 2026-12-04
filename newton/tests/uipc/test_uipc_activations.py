# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Triangle and tetrahedron activations in SolverUIPC.

An activation ``a`` lowers the volume or area an element tends to by ``a``: in SolverXPBD's volume constraint
``J - 1 + a``, and in SolverSemiImplicit's volume and area terms ``k_lambda / 2 (J - alpha + a)^2``, so that a free
triangle of SolverSemiImplicit rests at ``1 - a`` times its rest area. SolverUIPC scales the element's rest shape to
that volume or area (libuipc-warp's rest scales: ``(1 - a)^(1/3)`` per length for a tetrahedron, ``(1 - a)^(1/2)``
for a triangle), from the step's control, at every step. These tests hold:

* a free cube of tetrahedra, every one activated, rests at ``1 - a`` times its volume, within 1e-6, for ``a > 0`` and
  ``a < 0``, and back at ``a = 0`` at its rest volume: the activation of every step is read;
* a free strip of cloth, every triangle activated, rests at ``1 - a`` times its area;
* activations written between the replays of a captured step take effect at the next replay;
* SolverSemiImplicit's free cube rests within 0.2% of SolverUIPC's volume (its neo-Hookean's rest term keeps it a
  little off ``1 - a``), its free strip of cloth at the same area, and a cantilever whose upper half is activated
  within 2.5% of SolverUIPC's deflection;
* what the solve cannot take is refused: an activation of a triangle on a tetrahedral body, which has no membrane in
  the solve, and an activation of 1 or more, which takes the element's volume or area to 0 or below; the model's when
  the solver is built, the control's in a step that is not captured.
"""

import unittest

import numpy as np
import warp as wp

import newton
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, requires

K_MU, K_LAMBDA = 2.0e4, 2.0e5


def _soft(device, dim, cell, fix_left=False, k_damp=0.0):
    """A soft grid without gravity, its particles of 1 mm radius (SolverSemiImplicit's particle contact is off)."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_soft_grid(
        pos=wp.vec3(0.0, 0.0, 0.0), rot=wp.quat_identity(), vel=wp.vec3(0.0, 0.0, 0.0),
        dim_x=dim[0], dim_y=dim[1], dim_z=dim[2], cell_x=cell, cell_y=cell, cell_z=cell, density=1000.0,
        k_mu=K_MU, k_lambda=K_LAMBDA, k_damp=k_damp, fix_left=fix_left, particle_radius=0.001,
    )  # fmt: skip
    return builder.finalize(device=device)


def _volume(q, tets):
    e = np.stack([q[tets[:, k]] - q[tets[:, 0]] for k in (1, 2, 3)], axis=2)
    return np.linalg.det(e).sum() / 6.0


def _area(q, tris):
    return 0.5 * np.linalg.norm(np.cross(q[tris[:, 1]] - q[tris[:, 0]], q[tris[:, 2]] - q[tris[:, 0]]), axis=1).sum()


def _run(solver, model, control, steps, dt, s0=None, s1=None):
    s0 = s0 or model.state()
    s1 = s1 or model.state()
    for _ in range(steps):
        solver.step(s0, s1, control, None, dt)
        s0, s1 = s1, s0
    return s0, s1


def test_tetrahedra_rest_at_their_activated_volume(test, device):
    """A free cube under a = 0.1 and a = -0.05 rests at 1 - a times its volume within 1e-6; set back to 0, the
    activation of the step is read and the cube returns to its rest volume."""
    model = _soft(device, (2, 2, 2), 0.05)
    tets = model.tet_indices.numpy().reshape(-1, 4)
    v0 = _volume(model.particle_q.numpy().astype(np.float64), tets)
    solver = newton.solvers.SolverUIPC(model)
    control = model.control()
    s0 = s1 = None
    for a in (0.1, -0.05, 0.0):
        with test.subTest(a=a):
            control.tet_activations.fill_(a)
            s0, s1 = _run(solver, model, control, 200, 0.01, s0, s1)
            ratio = _volume(s0.particle_q.numpy().astype(np.float64), tets) / v0
            test.assertAlmostEqual(ratio, 1.0 - a, delta=1e-6)


def test_cloth_rests_at_its_activated_area(test, device):
    """A free strip of cloth under a = 0.1 rests at 0.9 times its area within 1e-5 (the Newton tolerance's), as
    SolverSemiImplicit's does."""
    mu, lam, a = 100.0, 300.0, 0.1
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_cloth_grid(
        pos=wp.vec3(0.0, 0.0, 0.0), rot=wp.quat_identity(), vel=wp.vec3(0.0, 0.0, 0.0), dim_x=8, dim_y=2,
        cell_x=0.02, cell_y=0.02, mass=1e-3, tri_ke=mu, tri_ka=lam, tri_kd=0.0, particle_radius=0.001,
    )  # fmt: skip
    model = builder.finalize(device=device)
    tris = model.tri_indices.numpy().reshape(-1, 3)
    a0 = _area(model.particle_q.numpy().astype(np.float64), tris)
    control = model.control()
    control.tri_activations.fill_(a)
    s0, _ = _run(newton.solvers.SolverUIPC(model), model, control, 300, 0.01)
    test.assertAlmostEqual(_area(s0.particle_q.numpy().astype(np.float64), tris) / a0, 1.0 - a, delta=1e-5)


def test_activations_written_between_replays(test, device):
    """A captured step reads the control's activations at every replay: written between replays, the cube follows."""
    model = _soft(device, (2, 2, 2), 0.05)
    tets = model.tet_indices.numpy().reshape(-1, 4)
    v0 = _volume(model.particle_q.numpy().astype(np.float64), tets)
    solver = newton.solvers.SolverUIPC(model)
    control = model.control()
    s0, s1 = _run(solver, model, control, 1, 0.01)
    with wp.ScopedCapture(device=device) as capture:
        solver.step(s0, s1, control, None, 0.01)
        solver.step(s1, s0, control, None, 0.01)
    control.tet_activations.fill_(0.1)
    for _ in range(100):
        wp.capture_launch(capture.graph)
    test.assertAlmostEqual(_volume(s0.particle_q.numpy().astype(np.float64), tets) / v0, 0.9, delta=1e-6)


def test_free_elements_rest_as_semi_implicit_ones(test, device):
    """SolverSemiImplicit takes the same activations: a free cube under a = 0.1 rests at 0.8987 times its volume there
    (its neo-Hookean's rest term keeps it a little off 1 - a), within 0.2% of SolverUIPC's 0.9; a free strip of cloth
    rests at 0.9 times its area in both, within 1e-4."""
    a = 0.1
    model = _soft(device, (2, 2, 2), 0.05, k_damp=200.0)
    tets = model.tet_indices.numpy().reshape(-1, 4)
    v0 = _volume(model.particle_q.numpy().astype(np.float64), tets)
    control = model.control()
    control.tet_activations.fill_(a)
    ratio = {}
    for name, make, steps, dt in (
        ("uipc", newton.solvers.SolverUIPC, 200, 0.01),
        ("semi_implicit", newton.solvers.SolverSemiImplicit, 10000, 1e-4),
    ):
        s0, _ = _run(make(model), model, control, steps, dt)
        ratio[name] = _volume(s0.particle_q.numpy().astype(np.float64), tets) / v0
    test.assertAlmostEqual(ratio["uipc"], 1.0 - a, delta=1e-6)
    test.assertAlmostEqual(ratio["semi_implicit"] / ratio["uipc"], 1.0, delta=2e-3)

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_cloth_grid(
        pos=wp.vec3(0.0, 0.0, 0.0), rot=wp.quat_identity(), vel=wp.vec3(0.0, 0.0, 0.0), dim_x=8, dim_y=2,
        cell_x=0.02, cell_y=0.02, mass=1e-3, tri_ke=100.0, tri_ka=300.0, tri_kd=0.05, particle_radius=0.001,
    )  # fmt: skip
    model = builder.finalize(device=device)
    tris = model.tri_indices.numpy().reshape(-1, 3)
    a0 = _area(model.particle_q.numpy().astype(np.float64), tris)
    control = model.control()
    control.tri_activations.fill_(a)
    for name, make, steps, dt in (
        ("uipc", newton.solvers.SolverUIPC, 300, 0.01),
        ("semi_implicit", newton.solvers.SolverSemiImplicit, 20000, 1e-4),
    ):
        with test.subTest(name):
            s0, _ = _run(make(model), model, control, steps, dt)
            test.assertAlmostEqual(_area(s0.particle_q.numpy().astype(np.float64), tris) / a0, 1.0 - a, delta=1e-4)


def test_cantilever_rests_where_semi_implicit_does(test, device):
    """A cantilever of 10 x 2 x 2 cells of 2 cm, its left end held, its upper half activated by a = 0.05, bends up
    toward the contracted side, its tip about 10.9 mm. SolverSemiImplicit cannot be run to rest here: its float32 step
    stalls in the slow creep of the bending mode once a step moves a particle by less than half an ulp. Released
    without damping at SolverUIPC's state instead, it swings about its own equilibrium, its tip by twice the distance
    between the two: by under 5% of the deflection (3.1% when measured), where a start 10% short of SolverUIPC's
    deflection swings by 26%. The two solvers' equilibria are within 2.5%; their elasticities differ (SolverUIPC's
    stable Neo-Hookean against Newton's neo-Hookean with its rest-stability term)."""
    a = 0.05
    models = {k_damp: _soft(device, (10, 2, 2), 0.02, fix_left=True, k_damp=k_damp) for k_damp in (1000.0, 0.0)}
    q0 = models[0.0].particle_q.numpy().astype(np.float64)
    tets = models[0.0].tet_indices.numpy().reshape(-1, 4)
    upper = q0[tets].mean(axis=1)[:, 1] > 0.5 * (q0[:, 1].min() + q0[:, 1].max())
    tip = np.flatnonzero(q0[:, 0] > q0[:, 0].max() - 1e-9)
    activations = np.where(upper, a, 0.0).astype(np.float32)

    model = models[1000.0]  # damped, so that SolverUIPC comes to rest in 10 s
    control = model.control()
    control.tet_activations.assign(activations)
    s0, _ = _run(newton.solvers.SolverUIPC(model), model, control, 1000, 0.01)
    rest = s0.particle_q.numpy()
    rise = float((rest[tip, 1] - q0[tip, 1]).mean())
    test.assertGreater(rise, 0.009)

    model = models[0.0]
    control = model.control()
    control.tet_activations.assign(activations)
    solver = newton.solvers.SolverSemiImplicit(model)
    s0, s1 = model.state(), model.state()
    s0.particle_q.assign(rest)
    lo = hi = rise
    for k in range(12000):  # 0.6 s, three quarters of the first bending mode's period
        s0.clear_forces()
        solver.step(s0, s1, control, None, 5.0e-5)
        s0, s1 = s1, s0
        if k % 100 == 99:
            y = float((s0.particle_q.numpy()[tip, 1] - q0[tip, 1]).mean())
            lo, hi = min(lo, y), max(hi, y)
    test.assertLess((hi - lo) / rise, 0.05)


def test_refuses_what_the_solve_cannot_take(test, device):
    """An activation of a triangle on a tetrahedral body, which has no membrane in the solve, and an activation of 1 or
    more are refused: the model's when the solver is built, the control's in a step that is not captured."""

    def builder_of():
        builder = newton.ModelBuilder()
        builder.add_soft_grid(
            pos=wp.vec3(0.0, 0.0, 1.0), rot=wp.quat_identity(), vel=wp.vec3(0.0, 0.0, 0.0), dim_x=1, dim_y=1,
            dim_z=1, cell_x=0.1, cell_y=0.1, cell_z=0.1, density=1000.0, k_mu=1.0e4, k_lambda=1.0e4, k_damp=0.0,
        )  # fmt: skip
        return builder

    builder = builder_of()
    builder.tri_activations[0] = 0.5
    with test.assertRaisesRegex(NotImplementedError, "model.tri_activations\\[0\\] is 0.5, of a triangle on a tetra"):
        newton.solvers.SolverUIPC(builder.finalize(device=device))
    builder = builder_of()
    builder.tet_activations[2] = 1.0
    with test.assertRaisesRegex(NotImplementedError, "model.tet_activations\\[2\\] is 1.0; make it below 1"):
        newton.solvers.SolverUIPC(builder.finalize(device=device))

    model = builder_of().finalize(device=device)
    solver = newton.solvers.SolverUIPC(model)
    control = model.control()
    control.tet_activations.fill_(0.2)
    s0, s1 = model.state(), model.state()
    solver.step(s0, s1, control, None, 0.01)
    for name, row, value, pattern in (
        ("tri_activations", -1, 0.25, "of a triangle on a tetrahedral body"),
        ("tet_activations", 3, 1.5, "make it below 1"),
    ):
        with test.subTest(name):
            values = getattr(control, name).numpy()
            kept = values.copy()
            values[row] = value
            getattr(control, name).assign(values)
            with test.assertRaisesRegex(NotImplementedError, f"the step's control.{name}.*{pattern}"):
                solver.step(s1, s0, control, None, 0.01)
            getattr(control, name).assign(kept)
    solver.step(s1, s0, control, None, 0.01)


@requires("uipc_warp")
class TestSolverUIPCActivations(unittest.TestCase):
    """Triangle and tetrahedron activations."""


devices = get_cuda_test_devices()
for name, func in (
    ("test_tetrahedra_rest_at_their_activated_volume", test_tetrahedra_rest_at_their_activated_volume),
    ("test_cloth_rests_at_its_activated_area", test_cloth_rests_at_its_activated_area),
    ("test_activations_written_between_replays", test_activations_written_between_replays),
    ("test_free_elements_rest_as_semi_implicit_ones", test_free_elements_rest_as_semi_implicit_ones),
    ("test_cantilever_rests_where_semi_implicit_does", test_cantilever_rests_where_semi_implicit_does),
    ("test_refuses_what_the_solve_cannot_take", test_refuses_what_the_solve_cannot_take),
):
    add_function_test(TestSolverUIPCActivations, name, func, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
