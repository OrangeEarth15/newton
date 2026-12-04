# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""MuJoCo's CONNECT and WELD equality rows that no loop joint holds, in SolverUIPC.

A CONNECT row holds a point of ``body1`` on the point of ``body2`` that coincides with it at the reference pose, and a
WELD row holds ``body2`` at ``relpose`` in ``body1``'s frame (taken from the reference pose when its quaternion is
zero); a body of -1 is the world. SolverUIPC holds them with libuipc's spherical and fixed joints, the penalties of its
loop joints, and reads ``equality_constraint_enabled`` at every step. These tests hold:

* a connect of a box to the world: the box hangs from the anchor under gravity, the anchor within the penalty's sag;
* a weld between two free boxes, the first hung from the world by a connect: the pair swings down and the second keeps
  its pose in the first's frame, its inferred ``relpose``; a given ``relpose`` is held as given; a weld of
  ``torquescale`` 0 holds the point only;
* a row disabled and enabled by writing ``equality_constraint_enabled`` between steps, without a notification, also
  inside a captured graph: the box falls free while it is off and is pulled back once it is on;
* a new anchor reported with ``CONSTRAINT_PROPERTIES`` builds the solve again with it;
* the MJCF equalities imported without the conversion to loop joints are held as the converted ones are;
* the rows SolverUIPC does not hold are refused: a TENDON row, a JOINT row that is no mimic relation, a row linked to a
  joint that does not hold it.
"""

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import mujoco
from newton.tests.uipc._fixtures import _box_body
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, requires

DT = 0.01


def _rotation(q):
    """The rotation matrix of the xyzw quaternion ``q``."""
    x, y, z, w = (float(v) for v in q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _point(q, local):
    """The world position of ``local`` on a body at the pose ``q`` (p, xyzw)."""
    return _rotation(q[3:]) @ np.asarray(local, np.float64) + q[:3]


def _builder():
    builder = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    return builder


def _steps(solver, model, n, s0=None, s1=None, control=None):
    s0 = s0 or model.state()
    s1 = s1 or model.state()
    for _ in range(n):
        solver.step(s0, s1, control, None, DT)
        s0, s1 = s1, s0
    return s0, s1


def test_connect_to_the_world(test, device):
    """A box connected to the world at a point 0.2 m beside its centre hangs from it: after 1 s the point is where it
    started, within 1e-4 m (the penalty's sag under the box's weight is g dt^2 / ratio = 1e-5 m), and the centre
    has swung below it."""
    builder = _builder()
    box = _box_body(builder, (0.0, 0.0, 1.0), (0.05, 0.05, 0.05))
    mujoco.add_equality_connect(builder, box, -1, anchor=(0.2, 0.0, 0.0))
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model)
    s0, _ = _steps(solver, model, 100)
    q = s0.body_q.numpy()[box].astype(np.float64)
    np.testing.assert_allclose(_point(q, (0.2, 0.0, 0.0)), (0.2, 0.0, 1.0), rtol=0.0, atol=1e-4)
    test.assertLess(q[2], 0.9)  # the centre swung down from the anchor's height


def _welded_pair(device, relpose=None, torquescale=1.0):
    """Box a connected to the world at its centre, box b 0.3 m beside it welded to a (``relpose`` None: the
    reference pose's)."""
    builder = _builder()
    a = _box_body(builder, (0.0, 0.0, 1.0), (0.05, 0.05, 0.05))
    b = _box_body(
        builder, (0.3, 0.0, 1.0), (0.05, 0.05, 0.05), rot=wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.5)
    )
    mujoco.add_equality_connect(builder, a, -1)
    mujoco.add_equality_weld(builder, a, b, relpose=relpose, torquescale=torquescale)
    return builder.finalize(device=device), a, b


def test_weld_keeps_the_pose(test, device):
    """A weld from the reference pose: over 0.5 s box b keeps its position and rotation in box a's frame within 1e-3
    while the pair swings down about a's centre; a given relpose is held as given; a weld of torquescale 0 holds b's
    origin on a's point and leaves the rotation free."""
    model, a, b = _welded_pair(device)
    s0, _ = _steps(newton.solvers.SolverUIPC(model), model, 50)
    q = s0.body_q.numpy().astype(np.float64)
    R_a, R_b = _rotation(q[a, 3:]), _rotation(q[b, 3:])
    turn = _rotation(wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.5))
    np.testing.assert_allclose(R_a.T @ (q[b, :3] - q[a, :3]), (0.3, 0.0, 0.0), rtol=0.0, atol=1e-3)
    np.testing.assert_allclose(R_a.T @ R_b, turn, rtol=0.0, atol=1e-3)
    test.assertGreater(1.0 - q[b, 2], 0.05)  # the pair swings down

    # a relpose given: b's origin 0.25 m beside a's centre, b turned by 0.3 rad about x from a
    given = wp.transform(wp.vec3(0.25, 0.0, 0.0), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.3))
    model, a, b = _welded_pair(device, relpose=given)
    s0, _ = _steps(newton.solvers.SolverUIPC(model), model, 50)
    q = s0.body_q.numpy().astype(np.float64)
    R_a, R_b = _rotation(q[a, 3:]), _rotation(q[b, 3:])
    np.testing.assert_allclose(R_a.T @ (q[b, :3] - q[a, :3]), (0.25, 0.0, 0.0), rtol=0.0, atol=1e-3)
    np.testing.assert_allclose(R_a.T @ R_b, _rotation(given[3:]), rtol=0.0, atol=1e-3)

    # torquescale 0: the point is held, the rotation is free, and b swings about it
    model, a, b = _welded_pair(device, torquescale=0.0)
    s0, _ = _steps(newton.solvers.SolverUIPC(model), model, 50)
    q = s0.body_q.numpy().astype(np.float64)
    np.testing.assert_allclose(q[b, :3], _point(q[a], (0.3, 0.0, 0.0)), rtol=0.0, atol=1e-3)
    R_rel = _rotation(q[a, 3:]).T @ _rotation(q[b, 3:])
    test.assertGreater(np.abs(R_rel - turn).max(), 0.05)


def test_enabled_read_at_every_step(test, device):
    """``equality_constraint_enabled`` written between steps, without a notification: the box falls free while its
    connect is off (its centre drops as under gravity alone) and is pulled back to the anchor once it is on; the same
    inside a captured graph, whose replays read the flag."""
    builder = _builder()
    box = _box_body(builder, (0.0, 0.0, 1.0), (0.05, 0.05, 0.05))
    mujoco.add_equality_connect(builder, box, -1)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model)
    s0, s1 = _steps(solver, model, 10)
    np.testing.assert_allclose(s0.body_q.numpy()[box, :3], (0.0, 0.0, 1.0), rtol=0.0, atol=1e-4)
    enabled = model.mujoco.equality_constraint_enabled
    enabled.assign(np.array([False]))
    s0, s1 = _steps(solver, model, 10, s0, s1)
    drop = 1.0 - float(s0.body_q.numpy()[box, 2])
    test.assertAlmostEqual(drop, 0.5 * 9.81 * (10 * DT) ** 2, delta=0.1 * drop)  # implicit Euler falls a bit more
    enabled.assign(np.array([True]))
    s0, s1 = _steps(solver, model, 50, s0, s1)
    np.testing.assert_allclose(s0.body_q.numpy()[box, :3], (0.0, 0.0, 1.0), rtol=0.0, atol=1e-3)

    # captured: the graph reads the flag at every replay
    with wp.ScopedCapture(device=device) as capture:
        solver.step(s0, s1, None, None, DT)
        solver.step(s1, s0, None, None, DT)
    enabled.assign(np.array([False]))
    for _ in range(5):
        wp.capture_launch(capture.graph)
    test.assertGreater(1.0 - float(s0.body_q.numpy()[box, 2]), 0.04)  # 10 steps of free fall: 4.9 cm
    enabled.assign(np.array([True]))
    for _ in range(25):
        wp.capture_launch(capture.graph)
    np.testing.assert_allclose(s0.body_q.numpy()[box, :3], (0.0, 0.0, 1.0), rtol=0.0, atol=1e-3)


def test_new_anchor_rebuilds_the_solve(test, device):
    """A new anchor reported with ``CONSTRAINT_PROPERTIES`` builds the solve again: the box then hangs from the new
    point of the world, the one it has at the reference pose."""
    builder = _builder()
    box = _box_body(builder, (0.0, 0.0, 1.0), (0.05, 0.05, 0.05))
    mujoco.add_equality_connect(builder, box, -1)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model)
    s0, s1 = _steps(solver, model, 10)
    model.mujoco.equality_constraint_anchor.assign(np.array([[0.0, 0.0, 0.1]], np.float32))
    solver.notify_model_changed(newton.ModelFlags.CONSTRAINT_PROPERTIES)
    s0, s1 = _steps(solver, model, 100, s0, s1)
    np.testing.assert_allclose(_point(s0.body_q.numpy()[box].astype(np.float64), (0.0, 0.0, 0.1)), (0.0, 0.0, 1.1),
                               rtol=0.0, atol=1e-3)  # fmt: skip


_LOOP_MJCF = """
<mujoco>
  <worldbody>
    <body name="a" pos="0 0 1.0">
      <freejoint/>
      <geom type="box" size="0.05 0.05 0.05" density="1000"/>
    </body>
    <body name="b" pos="0.3 0 1.0">
      <freejoint/>
      <geom type="box" size="0.05 0.05 0.05" density="1000"/>
    </body>
  </worldbody>
  <equality>
    <weld body1="a" body2="b"/>
    <connect body1="a" anchor="0 0 0"/>
  </equality>
</mujoco>
"""


def test_mjcf_rows_without_loop_joints(test, device):
    """The MJCF weld and connect imported without the conversion to loop joints are held by joints of their own: the
    pair swings as the converted model's does, to within the penalties' difference (1e-3 m over 0.3 s)."""
    poses = []
    for convert in (True, False):
        builder = newton.ModelBuilder()
        if convert:
            with test.assertWarnsRegex(newton.NewtonWarning, "another joint already connects these bodies"):
                builder.add_mjcf(_LOOP_MJCF)
        else:
            builder.add_mjcf(_LOOP_MJCF, convert_mjc_equality_constraints=False)
        model = builder.finalize(device=device)
        targets = model.mujoco.equality_constraint_target_kind.numpy()
        test.assertEqual(bool(np.any(targets == 1)), convert)  # linked to loop joints only when converted
        s0, _ = _steps(newton.solvers.SolverUIPC(model), model, 30)
        poses.append(s0.body_q.numpy().astype(np.float64))
    converted, own = poses
    np.testing.assert_allclose(own[:, :3], converted[:, :3], rtol=0.0, atol=1e-3)
    q = own
    np.testing.assert_allclose(q[0, :3], (0.0, 0.0, 1.0), rtol=0.0, atol=1e-4)  # the connect
    R_a, R_b = _rotation(q[0, 3:]), _rotation(q[1, 3:])
    np.testing.assert_allclose(R_a.T @ (q[1, :3] - q[0, :3]), (0.3, 0.0, 0.0), rtol=0.0, atol=1e-3)  # the weld
    np.testing.assert_allclose(R_a.T @ R_b, np.eye(3), rtol=0.0, atol=1e-3)


def test_refuses_the_rows_it_does_not_hold(test, device):
    """A TENDON row, a JOINT row that repeats no mimic relation, and a CONNECT row linked to a joint that does not hold
    it raise ``NotImplementedError`` naming the row; disabled, they are not refused."""

    def model_with(values, enabled=True):
        builder = _builder()
        a = _box_body(builder, (0.0, 0.0, 1.0), (0.05, 0.05, 0.05))
        b = _box_body(builder, (0.3, 0.0, 1.0), (0.05, 0.05, 0.05))
        builder.add_custom_values(
            **{
                "mujoco:equality_constraint_body1": a,
                "mujoco:equality_constraint_body2": b,
                "mujoco:equality_constraint_enabled": enabled,
                **values,
            }
        )
        return builder.finalize(device=device)

    prefix = "mujoco:equality_constraint_"
    cases = (
        ("tendon", {"type": 3}),
        ("joint", {"type": 2, "joint1": 0, "joint2": 1}),
        ("linked", {"type": 0, "target_kind": 1, "target": 0}),
    )
    for name, fields in cases:
        values = {prefix + key: value for key, value in fields.items()}
        with test.subTest(name):
            with test.assertRaisesRegex(NotImplementedError, "1 enabled equality rows that SolverUIPC does not hold"):
                newton.solvers.SolverUIPC(model_with(values))
            newton.solvers.SolverUIPC(model_with(values, enabled=False))


@requires("uipc_warp")
class TestSolverUIPCEquality(unittest.TestCase):
    """MuJoCo's CONNECT and WELD rows that no loop joint holds."""


devices = get_cuda_test_devices()
for name, func in (
    ("test_connect_to_the_world", test_connect_to_the_world),
    ("test_weld_keeps_the_pose", test_weld_keeps_the_pose),
    ("test_enabled_read_at_every_step", test_enabled_read_at_every_step),
    ("test_new_anchor_rebuilds_the_solve", test_new_anchor_rebuilds_the_solve),
    ("test_mjcf_rows_without_loop_joints", test_mjcf_rows_without_loop_joints),
    ("test_refuses_the_rows_it_does_not_hold", test_refuses_the_rows_it_does_not_hold),
):
    add_function_test(TestSolverUIPCEquality, name, func, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
