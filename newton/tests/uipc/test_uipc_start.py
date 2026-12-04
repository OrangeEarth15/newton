# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""SolverUIPC's start: surfaces that start crossed, inside a solid or a height field, or at or inside their contact
thickness, moved apart once, before the first step, by the smallest translations of the parts that move as one.

* A stack of three boxes placed in touching contact on the ground starts 1, 2 and 3 mm higher (a tenth of the boxes'
  d_hat each), takes 0.9 mm as d_hat, and falls freely in the first step: the barrier holds no energy. It settles
  without rising. A reset to the model's start takes the moves again.
* Boxes turned about z on the ground, whose float32 quaternions are off unit length, are moved as the model's start,
  also when the first state is the one forward kinematics writes.
* With a ``d_hat`` given, which the solver keeps, the stack starts 1.01 d_hat apart per contact, outside the barrier.
* What no translation of the model's parts separates is refused, naming the pair and why: two links of one
  articulation, two particles joined by a spring, a pinned cloth on a static box, and a box deep in a static box.
* A particle inside a static box moves out through the nearest face; one under a height field moves up out of it; a
  particle inside a closed cloth, a shell, stays.
* A cloth folded onto itself, its layers 1 mm apart, bounds its own d_hat to 0.9 mm, as two cloths do.
* A body held by a joint to the world moves only where nothing free can: a free box on a pendulum's bob moves, the bob
  does not.
"""

import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton.tests.uipc._fixtures import _box_body, _cloth
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, requires

_MOVED = "moved parts of the model's start apart"


def _moved(model, **kwargs):
    """SolverUIPC on ``model``, and the text of its warning that it moved parts of the start apart (None: none)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**kwargs))
    texts = [str(w.message) for w in caught if _MOVED in str(w.message)]
    return solver, texts[0] if texts else None


def test_stack_in_touching_contact_starts_apart(test, device):
    """Three 0.25 m boxes stacked on the ground in touching contact start 1, 2 and 3 mm higher and fall freely.

    Every box takes d_hat 0.9 mm (0.9 of its start gap), so the barrier holds no energy at the start: in a first step of
    1/600 s, whose fall (g dt^2 = 0.03 mm) ends outside the barrier, every box falls at g dt, and over 1 s of steps of
    1/240 s the stack's kinetic energy never exceeds the potential energy its fall released, as it settles into the
    barrier. A reset to the model's start takes the moves again: the next step starts where the first did. (A first step
    of 1/240 s falls 0.17 mm, into the barrier of the lowest box, which then pushes back on it within the step.)
    """
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    for k in range(3):
        _box_body(builder, (0.0, 0.0, 0.125 + 0.25 * k), (0.125, 0.125, 0.125))
    model = builder.finalize(device=device)
    solver, text = _moved(model)
    test.assertRegex(text, r"body 2 by 0\.003 m along \(0, 0, 1\); body 1 by 0\.002 m .*; body 0 by 0\.001 m")
    np.testing.assert_allclose(solver._start_shift[0][:, 2], (0.001, 0.002, 0.003), atol=2e-6)
    np.testing.assert_allclose(solver._start_shift[0][:, :2], 0.0, atol=1e-12)
    test.assertAlmostEqual(solver._config.d_hat, 0.0009, delta=2e-6)
    dt, first = 1.0 / 240.0, 1.0 / 600.0
    s0, s1 = model.state(), model.state()
    start = model.body_q.numpy()[:, 2] + (0.001, 0.002, 0.003)
    solver.step(s0, s1, None, None, first)
    np.testing.assert_allclose(s1.body_qd.numpy()[:, 2], -9.81 * first, rtol=1e-3)
    np.testing.assert_allclose(s1.body_q.numpy()[:, 2], start - 9.81 * first * first, atol=1e-6)
    s0, s1 = s1, s0
    mass = model.body_mass.numpy().astype(np.float64)
    inertia = model.body_inertia.numpy().astype(np.float64)
    excess = -np.inf
    for _ in range(239):
        solver.step(s0, s1, None, None, dt)
        s0, s1 = s1, s0
        qd = s0.body_qd.numpy().astype(np.float64)
        kinetic = 0.5 * float(np.sum(mass * np.sum(qd[:, :3] ** 2, axis=1)))
        kinetic += 0.5 * float(np.einsum("bi,bij,bj->", qd[:, 3:], inertia, qd[:, 3:]))
        released = 9.81 * float(np.sum(mass * (start - s0.body_q.numpy()[:, 2])))
        excess = max(excess, kinetic - released)
    test.assertLess(excess, 1e-6)
    test.assertLess(float(np.abs(s0.body_qd.numpy()).max()), 1e-2)  # settling in the barrier
    z = s0.body_q.numpy()[:, 2]
    test.assertTrue(np.all(z > model.body_q.numpy()[:, 2]))  # resting in the barrier, above the start placement
    test.assertTrue(np.all(z < start))
    # a reset to the model's start
    state = model.state()
    solver.step(state, s1, None, None, first)
    np.testing.assert_allclose(s1.body_q.numpy()[:, 2], start - 9.81 * first * first, atol=1e-6)


def test_turned_free_bodies_on_the_ground_are_moved(test, device):
    """Boxes turned about z, standing on the ground, as Newton's domino_spiral places its dominoes: their float32
    quaternions are off unit length by their rounding, which forward kinematics reproduces, so the solver takes their
    start as the model's (not as one the caller writes) and moves them up by a tenth of their d_hat (0.5 mm); a first
    step from a state that forward kinematics wrote takes the move too and runs: in 1/600 s each box falls freely, by
    g dt^2 = 0.03 mm, outside the 0.45 mm d_hat its gap of 0.5 mm then gives it."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    for k in range(5):
        turn = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.37 * k + 0.1)
        b = builder.add_body(xform=wp.transform(wp.vec3(0.5 * k, 0.0, 0.1), turn))
        builder.add_shape_box(b, hx=0.02, hy=0.1, hz=0.1)
    model = builder.finalize(device=device)
    solver, text = _moved(model)
    test.assertFalse(solver._parts.posed_body.any())
    test.assertIsNotNone(text)
    # the boxes' d_hat is a quarter of their smallest half extent, 5 mm: a tenth of it apart
    np.testing.assert_allclose(solver._start_shift[0][:, 2], 0.0005, atol=2e-6)
    s0, s1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    solver.step(s0, s1, None, None, 1.0 / 600.0)
    np.testing.assert_allclose(s1.body_q.numpy()[:, 2], 0.1 + 0.0005 - 9.81 / 600.0**2, atol=1e-6)


def test_given_d_hat_moves_pairs_just_outside_it(test, device):
    """With ``contact_d_hat=0.01`` given, which the solver keeps, the stack in touching contact starts 1.01 cm apart per contact,
    outside the barrier: no warning of a start inside the given d_hat, and the first step is a free fall."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    for k in range(3):
        _box_body(builder, (0.0, 0.0, 0.125 + 0.25 * k), (0.125, 0.125, 0.125))
    model = builder.finalize(device=device)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(contact_d_hat=0.01))
    texts = [str(w.message) for w in caught]
    test.assertTrue(any(_MOVED in t for t in texts))
    test.assertFalse(any("inside the d_hat" in t for t in texts))
    np.testing.assert_allclose(solver._start_shift[0][:, 2], (0.0101, 0.0202, 0.0303), atol=2e-5)
    dt = 1.0 / 240.0
    s0, s1 = model.state(), model.state()
    solver.step(s0, s1, None, None, dt)
    np.testing.assert_allclose(s1.body_qd.numpy()[:, 2], -9.81 * dt, rtol=1e-3)


def test_what_cannot_be_moved_apart_is_refused(test, device):
    """Refuse, naming the pair and why, a start that no translation of the model's parts separates.

    Two links of one articulation crossing (not parent and child, which do not collide) and two particles joined by a
    spring inside their radii are one part each;
    a cloth pinned by a fixed particle on a static box moves no more than the box; a 0.1 m box 0.15 m deep in a static
    box would move more than half its size.
    """
    # a chain of three links, the third's box through the first's (parent and child do not collide)
    builder = newton.ModelBuilder()
    links = []
    for x in (0.0, 0.5, 0.15):
        links.append(builder.add_link(xform=wp.transform(wp.vec3(x, 0.0, 1.0), wp.quat_identity())))
        builder.add_shape_box(links[-1], hx=0.1, hy=0.1, hz=0.1)
    joints = [builder.add_joint_free(links[0])]
    for parent, child, offset in ((0, 1, 0.5), (1, 2, -0.35)):
        joints.append(
            builder.add_joint_revolute(
                links[parent], links[child], parent_xform=wp.transform(wp.vec3(offset, 0.0, 0.0), wp.quat_identity())
            )
        )
    builder.add_articulation(joints)
    with test.assertRaisesRegex(ValueError, r"body [02] and body [02] intersect.* one assembly"):
        newton.solvers.SolverUIPC(builder.finalize(device=device))

    builder = newton.ModelBuilder()
    builder.add_particle(wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0, 0.0, 0.0), 1.0e-3, radius=0.1)
    builder.add_particle(wp.vec3(0.15, 0.0, 1.0), wp.vec3(0.0, 0.0, 0.0), 1.0e-3, radius=0.1)
    builder.add_spring(0, 1, 10.0, 0.0, 0.0)
    with test.assertRaisesRegex(ValueError, r"particle \d and particle \d start at or inside .* one assembly"):
        newton.solvers.SolverUIPC(builder.finalize(device=device))

    builder = newton.ModelBuilder()
    builder.add_shape_box(
        -1, xform=wp.transform(wp.vec3(0.0, 0.0, 0.125), wp.quat_identity()), hx=0.125, hy=0.125, hz=0.125
    )
    _cloth(builder, 4, 0.05, 0.251)
    model = builder.finalize(device=device)
    mass = model.particle_mass.numpy()
    mass[0] = 0.0  # pinned
    model.particle_mass.assign(mass)
    with test.assertRaisesRegex(ValueError, r"neither of them moves"):
        newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(contact_mesh_thickness=0.002))

    builder = newton.ModelBuilder()
    builder.add_shape_box(-1, xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()), hx=0.5, hy=0.5, hz=0.5)
    _box_body(builder, (0.0, 0.0, 0.85), (0.05, 0.05, 0.05))  # its top 0.1 m below the static box's top
    with test.assertRaisesRegex(ValueError, r"more than half its size"):
        newton.solvers.SolverUIPC(builder.finalize(device=device))


def test_points_inside_solids_and_height_fields(test, device):
    """Move out a particle that starts inside a static box, which no pair near the particle shows, and one under a
    height field; leave one inside a closed cloth, which is a shell.

    The particle 0.1 m under the box's top face and further from the others moves up through it, by 0.1 m, its radius
    (1 cm) and the gap. The one 5 cm under a height field moves up out of it along the field's normal there. Both then
    fall onto the surface without crossing it.
    """
    builder = newton.ModelBuilder()
    builder.add_shape_box(-1, xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()), hx=0.5, hy=0.5, hz=0.5)
    builder.add_particle(wp.vec3(0.1, 0.0, 0.9), wp.vec3(0.0, 0.0, 0.0), 1.0e-3, radius=0.01)
    model = builder.finalize(device=device)
    solver, text = _moved(model)
    test.assertRegex(text, r"particle 0 started inside static shape 0\): particle 0 by 0\.11\d* m along \(0, 0, 1\)")
    test.assertAlmostEqual(solver._start_shift[1][0, 2], 0.1 + 0.01 + 0.1 * 0.0025, delta=1e-6)
    s0, s1 = model.state(), model.state()
    for _ in range(60):
        solver.step(s0, s1, None, None, 1.0 / 240.0)
        s0, s1 = s1, s0
    test.assertGreater(float(s0.particle_q.numpy()[0, 2]), 1.0 + 0.01)

    builder = newton.ModelBuilder()
    data = np.tile(np.linspace(0.4, 0.6, 8, dtype=np.float32), (8, 1))
    field = newton.Heightfield(data=data, nrow=8, ncol=8, hx=1.0, hy=1.0, min_z=0.0, max_z=1.0)
    builder.add_shape_heightfield(heightfield=field)
    builder.add_particle(wp.vec3(0.1, 0.0, 0.45), wp.vec3(0.0, 0.0, 0.0), 1.0e-3, radius=0.01)
    model = builder.finalize(device=device)
    solver, text = _moved(model)
    test.assertRegex(text, r"particle 0 started under height field shape 0")
    lifted = model.particle_q.numpy()[0] + solver._start_shift[1][0]
    test.assertGreater(lifted[2], 0.5 + 0.01)

    builder = newton.ModelBuilder()
    mesh = newton.Mesh.create_box(0.5, 0.5, 0.5, duplicate_vertices=False, compute_normals=False, compute_uvs=False)
    builder.add_cloth_mesh(
        pos=wp.vec3(0.0, 0.0, 1.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vertices=[wp.vec3(*v) for v in mesh.vertices],
        indices=mesh.indices.reshape(-1).tolist(),
        vel=wp.vec3(0.0, 0.0, 0.0),
        density=0.1,
        tri_ke=1.0e4,
        tri_ka=1.0e4,
        tri_kd=0.0,
    )
    builder.add_particle(wp.vec3(0.1, 0.0, 1.05), wp.vec3(0.0, 0.0, 0.0), 1.0e-3, radius=0.01)
    _, text = _moved(builder.finalize(device=device))
    test.assertIsNone(text)


def test_folded_cloth_bounds_its_own_d_hat(test, device):
    """A cloth folded onto itself, its two layers 1 mm apart, takes d_hat 0.9 mm by its own gap, as two cloths laid
    1 mm apart do: the barrier of a cloth's self-contact would start compressed at a larger value."""
    k, cell = 9, 0.025
    t = np.arange(k) * cell
    layer = np.stack(np.meshgrid(t, t, indexing="ij"), axis=-1).reshape(-1, 2)
    lower = np.concatenate([layer, np.full((k * k, 1), 0.5)], axis=1)
    upper = lower + np.array([0.0, 0.0, 0.001])
    quads = [(k * i + j, k * i + j + k, k * i + j + k + 1, k * i + j + 1) for i in range(k - 1) for j in range(k - 1)]
    tris = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
    tris += [(a + k * k, c + k * k, b + k * k) for a, b, c in tris]
    # the fold: the last row of the lower layer joined to the last row of the upper one
    for j in range(k - 1):
        p, q = k * (k - 1) + j, k * (k - 1) + j + 1
        tris += [(p, q, q + k * k), (p, q + k * k, p + k * k)]
    builder = newton.ModelBuilder()
    builder.add_cloth_mesh(
        pos=wp.vec3(0.0, 0.0, 0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vertices=[wp.vec3(*v) for v in np.concatenate([lower, upper])],
        indices=[i for tri in tris for i in tri],
        vel=wp.vec3(0.0, 0.0, 0.0),
        density=0.1,
        tri_ke=1.0e3,
        tri_ka=1.0e3,
        tri_kd=0.0,
    )
    solver, text = _moved(builder.finalize(device=device))
    test.assertIsNone(text)
    test.assertAlmostEqual(solver._config.d_hat, 0.0009, delta=2e-5)


def test_a_part_held_by_a_joint_moves_last(test, device):
    """A free box placed in touching contact on a pendulum's bob moves; the bob, held by its revolute joint to the
    world, does not."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    bob = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()))
    builder.add_shape_box(bob, hx=0.1, hy=0.1, hz=0.1)
    joint = builder.add_joint_revolute(
        -1, bob, parent_xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()), axis=newton.Axis.Y,
    )  # fmt: skip
    builder.add_articulation([joint])
    _box_body(builder, (0.0, 0.0, 1.2), (0.1, 0.1, 0.1))
    solver, text = _moved(builder.finalize(device=device))
    test.assertRegex(text, r"body 1 by 0\.001 m along \(0, 0, 1\)")
    test.assertLess(abs(solver._start_shift[0][0, 2]), 1e-8)


devices = get_cuda_test_devices()


@requires("uipc_warp")
class TestSolverUIPCStart(unittest.TestCase):
    pass


for name, func in (
    ("test_stack_in_touching_contact_starts_apart", test_stack_in_touching_contact_starts_apart),
    ("test_turned_free_bodies_on_the_ground_are_moved", test_turned_free_bodies_on_the_ground_are_moved),
    ("test_given_d_hat_moves_pairs_just_outside_it", test_given_d_hat_moves_pairs_just_outside_it),
    ("test_what_cannot_be_moved_apart_is_refused", test_what_cannot_be_moved_apart_is_refused),
    ("test_points_inside_solids_and_height_fields", test_points_inside_solids_and_height_fields),
    ("test_folded_cloth_bounds_its_own_d_hat", test_folded_cloth_bounds_its_own_d_hat),
    ("test_a_part_held_by_a_joint_moves_last", test_a_part_held_by_a_joint_moves_last),
):
    add_function_test(TestSolverUIPCStart, name, func, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
