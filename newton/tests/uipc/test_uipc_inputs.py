# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""What SolverUIPC takes from a model, a state and a control, and what it rejects."""

import unittest
import warnings
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton.tests.uipc._fixtures import (
    _box_body,
    _cloth,
    _model_of,
    _with_attachment,
    _with_axisless_mimic,
    _with_d6,
    _with_distance,
    _with_equality,
    _with_muscle,
    _with_revolute,
    _with_rod,
    _with_spring,
    _with_tendon,
)
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, requires


def _rejects(test, builder, pattern, device):
    """``SolverUIPC`` raises ``NotImplementedError`` matching ``pattern`` for the model of ``builder``."""
    model = builder.finalize(device=device)
    with test.assertRaisesRegex(NotImplementedError, pattern):
        newton.solvers.SolverUIPC(model)


def _two_particles():
    builder = newton.ModelBuilder()
    builder.add_particle(wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0, 0.0, 0.0), 1.0)
    builder.add_particle(wp.vec3(0.1, 0.0, 1.0), wp.vec3(0.0, 0.0, 0.0), 1.0)
    return builder


def test_rejects_springs_without_a_libuipc_form(test, device):
    """Reject a spring of negative damping, rest length or stiffness, and one that joins a particle to itself."""
    for case, pattern in (
        ("damped", "spring 0 has spring_damping -0.5; make it 0 or positive"),
        ("negative rest length", "spring_rest_length -0.1[0-9]*; make it 0 or positive"),
        ("negative", "spring_stiffness -1000.0; make it 0 or positive"),
        ("itself", "joins particle 0 to itself"),
    ):
        with test.subTest(case=case):
            builder = _two_particles()
            builder.add_spring(0, 0 if case == "itself" else 1, -1.0e3 if case == "negative" else 1.0e3,
                               -0.5 if case == "damped" else 0.0, 0.0)  # fmt: skip
            if case == "negative rest length":
                builder.spring_rest_length[0] = -0.1
            _rejects(test, builder, pattern, device)


def test_rejects_attachment_damping(test, device):
    """Reject a particle-body attachment with a negative damping, naming it.

    Newton's builder refuses such an attachment, but a model may hold one.
    """
    builder = _two_particles()
    b = _box_body(builder, (0.0, 0.0, 2.0), (0.1, 0.1, 0.1))
    builder.add_attachment_particle_body(0, b, body_point=(0.0, 0.0, -0.5))
    builder.add_attachment_particle_body(1, b, body_point=(0.1, 0.0, -0.5), damping=2.0)
    builder.attachment_particle_body_damping[1] = -2.0
    _rejects(test, builder, "particle-body attachment 1 has damping -2.0; make it 0 or positive", device)


def _hinged_pair(builder):
    """Two boxes hinged to the world, in one articulation: the joints of a mimic relation."""
    joints = []
    for i in range(2):
        b = builder.add_link(xform=wp.transform(wp.vec3(0.5 * i, 0.0, 1.0), wp.quat_identity()))
        builder.add_shape_box(b, hx=0.1, hy=0.1, hz=0.1)
        joints.append(builder.add_joint_revolute(-1, b, axis=newton.Axis.Y))
    builder.add_articulation(joints)
    return joints


def test_rejects_mimic_constraints(test, device):
    """Reject a mimic relation of joints without coordinates before the joints' own checks.

    The joints are two D6 joints of no axis. A relation of revolute, prismatic or D6 joints of axes is a joint
    coordinate term per coordinate (test_uipc_joint_terms.py).
    """
    builder = newton.ModelBuilder()
    joints = []
    for i in range(2):
        b = builder.add_link(xform=wp.transform(wp.vec3(0.5 * i, 0.0, 1.0), wp.quat_identity()))
        builder.add_shape_box(b, hx=0.1, hy=0.1, hz=0.1)
        joints.append(builder.add_joint_d6(-1, b))
    builder.add_articulation(joints)
    builder.set_joint_mimic(joints[1], joints[0])
    _rejects(test, builder, "the follower of the mimic joint 1 is the D6 joint 1, which has no coordinates", device)


def test_equality_rows_checked_again_and_mimic_set_later(test, device):
    """A MuJoCo row that SolverUIPC does not hold (a TENDON row), disabled when the solver is built and enabled later, is
    refused when notify_model_changed reports CONSTRAINT_PROPERTIES; a mimic relation of two hinges set later builds
    the solve again with its term. The CONNECT and WELD rows linked to no joint are held (test_uipc_equality)."""
    builder = newton.ModelBuilder()
    _box_body(builder, (0.0, 0.0, 1.0), (0.1, 0.1, 0.1))
    builder.add_custom_values(**{"mujoco:equality_constraint_type": 3, "mujoco:equality_constraint_enabled": False})
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model)
    model.mujoco.equality_constraint_enabled.assign(np.array([True]))
    with test.assertRaisesRegex(NotImplementedError, "1 enabled equality rows that SolverUIPC does not hold"):
        solver.notify_model_changed(newton.ModelFlags.CONSTRAINT_PROPERTIES)

    builder = newton.ModelBuilder()
    _hinged_pair(builder)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model)
    test.assertIsNone(solver._features.joint_terms.plan)
    model.joint_mimic_joint.assign(np.array([-1, 0], np.int32))
    solver.notify_model_changed(newton.ModelFlags.CONSTRAINT_PROPERTIES)
    test.assertEqual(len(solver._features.joint_terms.plan.items), 1)


# Newton's importers turn the weld into a FIXED joint between the boxes and the connect into a BALL joint from the world
# to box a, both loop joints, and keep the two rows linked to them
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


def test_equality_rows_held_by_loop_joints(test, device):
    """Take the MJCF equalities that Newton's importers turn into loop joints, by SolverSteel's rule.

    A connect of a free box to the world at its centre and a weld of a second free box to it become a BALL and a FIXED
    joint in no articulation, their rows stay enabled and linked to them, and over 30 steps of 0.01 s the first box
    stays at its anchor and the second keeps its pose in the first's frame, within the joints' penalties, while the pair
    swings down under gravity. The model imported without the conversion keeps rows linked to no joint, which SolverUIPC
    holds with joints of their own (test_uipc_equality); a row linked to a joint of another kind is refused.
    """

    def imported(convert):
        builder = newton.ModelBuilder()
        if convert:
            with test.assertWarnsRegex(newton.NewtonWarning, "another joint already connects these bodies"):
                builder.add_mjcf(_LOOP_MJCF)
        else:
            builder.add_mjcf(_LOOP_MJCF, convert_mjc_equality_constraints=False)
        return builder.finalize(device=device)

    model = imported(True)
    rows = model.mujoco
    kinds = [newton.JointType(int(t)) for t in model.joint_type.numpy()]
    targets = rows.equality_constraint_target.numpy()
    test.assertEqual(rows.equality_constraint_enabled.numpy().tolist(), [True, True])
    test.assertEqual(sorted(kinds[t] for t in targets), [newton.JointType.BALL, newton.JointType.FIXED])
    test.assertTrue(np.all(model.joint_articulation.numpy()[targets] < 0))
    solver = newton.solvers.SolverUIPC(model)
    s0, s1 = model.state(), model.state()
    for _ in range(30):
        solver.step(s0, s1, None, None, 0.01)
        s0, s1 = s1, s0
    q = s0.body_q.numpy().astype(np.float64)
    a, b = q[0], q[1]
    np.testing.assert_allclose(a[:3], (0.0, 0.0, 1.0), rtol=0.0, atol=1e-4)  # the connect
    R_a, R_b = _rotation(a[3:]), _rotation(b[3:])
    np.testing.assert_allclose(R_a.T @ (b[:3] - a[:3]), (0.3, 0.0, 0.0), rtol=0.0, atol=1e-3)  # the weld
    np.testing.assert_allclose(R_a.T @ R_b, np.eye(3), rtol=0.0, atol=1e-3)
    test.assertGreater(1.0 - b[2], 0.05)  # the pair swings down about a's centre

    swapped = imported(True)
    swapped.mujoco.equality_constraint_target.assign(targets[::-1].copy())  # each row on the other's joint
    with test.assertRaisesRegex(
        NotImplementedError, "2 enabled equality rows that SolverUIPC does not hold \\(rows \\[0, 1\\]\\)"
    ):
        newton.solvers.SolverUIPC(swapped)


def test_takes_tendons(test, device):
    """Take a tendon between two bodies: a routed tendon of one span (``features/routed_tendons.py``)."""
    builder = newton.ModelBuilder()
    a = _box_body(builder, (0.0, 0.0, 1.0), (0.1, 0.1, 0.1))
    b = _box_body(builder, (0.5, 0.0, 1.0), (0.1, 0.1, 0.1))
    builder.add_tendon([newton.TendonGuide(body=a), newton.TendonGuide(body=b)])
    solver = newton.solvers.SolverUIPC(builder.finalize(device=device))
    test.assertEqual(solver._features.routed_tendons.tendons.n_spans, 1)


def test_rejects_muscles(test, device):
    """Reject a legacy muscle between two bodies."""
    builder = newton.ModelBuilder()
    a = _box_body(builder, (0.0, 0.0, 1.0), (0.1, 0.1, 0.1))
    b = _box_body(builder, (0.5, 0.0, 1.0), (0.1, 0.1, 0.1))
    with test.assertWarns(newton.NewtonDeprecationWarning):
        builder.add_muscle([a, b], [wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 0.0)], 1.0, 0.5, 0.1, 1.0, 0.0)
    _rejects(test, builder, "muscles", device)


def test_rejects_unsupported_joints(test, device):
    """Reject the joints SolverUIPC does not simulate, naming what libuipc lacks.

    These are the friction of a rod joint, drives and the friction of a distance joint, a negative effort limit on a
    driven joint, and a velocity limit that is not positive.
    """

    def hinged(add, **dof):
        builder = newton.ModelBuilder()
        link = builder.add_link(xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()))
        builder.add_shape_box(link, hx=0.1, hy=0.1, hz=0.1)
        builder.add_articulation([add(builder, link)])
        for name, value in dof.items():  # on the first degree of freedom
            getattr(builder, f"joint_{name}")[0] = value
        return builder

    def revolute(builder, link):
        return builder.add_joint_revolute(-1, link, axis=newton.Axis.Y)

    def ball(builder, link):
        return builder.add_joint_ball(-1, link, parent_xform=wp.transform((0.0, 0.0, 1.2), wp.quat_identity()))

    def rod(builder, link):
        return builder.add_joint_rod(-1, link)

    def d6_ball(builder, link):
        D = newton.ModelBuilder.JointDofConfig
        return builder.add_joint_d6(-1, link, angular_axes=[D(axis=a) for a in "XYZ"])

    def distance(builder, link):
        return builder.add_joint_distance(
            -1, link, parent_xform=wp.transform((0.0, 0.0, 1.5), wp.quat_identity()), min_distance=0.5,
            max_distance=0.5,
        )  # fmt: skip

    for name, builder, pattern in (
        ("rod friction", hinged(rod, friction=0.5), "DOF 0 of the ROD joint 0 has joint_friction 0.5; set it to 0."),
        ("distance drive", hinged(distance, target_ke=10.0), "DISTANCE joint 0 has target_ke 10.0.*; set the gains"),
        ("distance friction", hinged(distance, friction=0.5), "DOF 0 of the DISTANCE joint 0 has joint_friction 0.5"),
        ("effort limit", hinged(revolute, target_ke=100.0, effort_limit=-5.0), "joint_effort_limit -5.0"),
        ("velocity limit", hinged(revolute, velocity_limit=0.0), "joint_velocity_limit 0.0; make it positive"),
    ):
        with test.subTest(name):
            _rejects(test, builder, pattern, device)


# (name, contents, options, the start of the message): models with two refused inputs, the one named first
_REFUSAL_ORDER = (
    ("muscles, beside a tendon SolverUIPC takes", (_with_muscle(), _with_tendon()), {}, "the model has 1 muscles;"),
    ("muscles before mimic constraints", (_with_axisless_mimic(), _with_muscle()), {}, "the model has 1 muscles;"),
    (
        "mimic constraints before equality rows",
        (_with_equality(), _with_axisless_mimic()),
        {},
        "the follower of the mimic joint 2",
    ),
    (
        "the lowest DOF of a category, a distance joint's",
        (_with_distance(0.5, 0.5, 1, friction=0.25), _with_rod(False, 0, friction=0.5)),
        {},
        "DOF 1 of the DISTANCE joint 0 has joint_friction 0.25;",
    ),
    (
        "the lowest DOF of a category, a rod joint's",
        (_with_rod(False, 0, friction=0.5), _with_distance(0.5, 0.5, 1, friction=0.25)),
        {},
        "DOF 0 of the ROD joint 0 has joint_friction 0.5;",
    ),
    (
        "friction before armature",
        (_with_distance(0.5, 0.5, 0, armature=0.5), _with_rod(False, 3, friction=0.5)),
        {},
        "DOF 9 of the ROD joint 1 has joint_friction 0.5;",
    ),
    (
        "a negative armature before the drives of distance joints",
        (_with_distance(0.5, 0.5, 0, target_ke=10.0), _with_revolute(armature=-0.5)),
        {},
        "DOF 6 of the REVOLUTE joint 1 has joint_armature -0.5; make it 0 or positive.",
    ),
    (
        "armature before limits",
        (
            _with_distance(0.5, 0.5, 1, limit_lower=-0.5, limit_upper=0.5, limit_ke=100.0),
            _with_distance(0.5, 0.5, 0, armature=0.5),
        ),
        {},
        "DOF 6 of the DISTANCE joint 1 has joint_armature 0.5; set it to 0.",
    ),
    (
        "the drives of distance joints before the effort limit",
        (_with_revolute(target_ke=100.0, effort_limit=-5.0), _with_distance(0.5, 0.5, 2, target_ke=10.0)),
        {},
        "DOF 3 of the DISTANCE joint 1 has target_ke 10.0,",
    ),
    (
        "the axes of a D6 joint before a later distance joint",
        (_with_d6("", ("X", (1.0, 1.0, 0.0), "Z")), _with_distance(0.6, 0.4)),
        {},
        "the middle of the three angular axes of the D6 joint 0 is not perpendicular",
    ),
    (
        "the axes of a D6 joint before those of a later one",
        (_with_d6("", ("X", "X")), _with_d6("", ("X", (1.0, 1.0, 0.0), "Z"))),
        {},
        "the two angular axes of the D6 joint 0 are parallel;",
    ),
    (
        "D6 joints before distance joints",
        (_with_distance(0.6, 0.4), _with_d6("", ("X", "X"))),
        {},
        "the two angular axes of the D6 joint 1 are parallel;",
    ),
    (
        "rod joints before D6 joints",
        (_with_d6("", ("X", "X")), _with_rod()),
        {},
        "the ROD joint 1 does not have three linear",
    ),
    (
        "joints before springs",
        (_with_spring(damping=0.5), _with_distance(0.5, 0.5, 3, friction=0.5)),
        {},
        "DOF 3 of the DISTANCE joint 0 has joint_friction 0.5;",
    ),
    (
        "the damping of springs before their rest lengths",
        (_with_spring(rest=-0.1), _with_spring(damping=-0.5)),
        {},
        "spring 1 has spring_damping -0.5;",
    ),
    (
        "springs before attachments",
        (_with_attachment(damping=2.0), _with_spring(rest=-0.1)),
        {},
        "spring 0 has spring_rest_length -0.10000000149011612;",
    ),
    (
        "the damping of attachments before their stiffness",
        (_with_attachment(stiffness=-1.0), _with_attachment(damping=-2.0)),
        {},
        "particle-body attachment 1 has damping -2.0;",
    ),
    ("the model before contact_damping", (_with_rod(),), {"contact_damping": -1.0}, "the ROD joint 0 does not have"),
)


def test_refuses_the_input_checked_first(test, device):
    """Refuse a model with two unsupported inputs by the one checked first.

    The checks run in a fixed order: MuJoCo's tendons, muscles, mimic constraints, MuJoCo's equality rows, the joints,
    springs, attachments, then the contact_damping option. Among the joints a rod joint comes before D6 joints and D6
    joints before distance joints; the refusals of degrees of freedom go by category (friction, a negative armature,
    the armature, drives, limits and velocity limits that only some joints take, the effort limit), each naming the
    lowest degree of
    freedom whichever kind of joint it belongs to. A refused contact_damping comes after the choices of the other
    options, such as an unknown integrator."""
    for name, contents, options, start in _REFUSAL_ORDER:
        with test.subTest(name):
            with test.assertRaises(NotImplementedError) as caught:
                newton.solvers.SolverUIPC(_model_of(device, *contents), newton.solvers.SolverUIPC.Config(**options))
            test.assertTrue(str(caught.exception).startswith(f"SolverUIPC: {start}"), str(caught.exception))
    with test.assertRaisesRegex(ValueError, "integrator must be one of"):
        newton.solvers.SolverUIPC(
            _model_of(device, _with_revolute()),
            newton.solvers.SolverUIPC.Config(integrator="bdf3", contact_damping=-1.0),
        )


def test_rejects_body_variants(test, device):
    """Refuse a model with body variants by name, as Newton's other solvers that find their own contacts do.

    The scenes are those of Newton's body-variant tests: a body replicated in two worlds above the ground with the
    variants a cube and two spheres (whose second collider row is empty while the cube is selected) or a cube and the
    same cube as a mesh (every row full).
    """

    def variant(kind):
        builder = newton.ModelBuilder()
        body = builder.add_body(label=kind)
        if kind == "cube":
            builder.add_shape_box(body, hx=0.25, hy=0.25, hz=0.25)
        elif kind == "mesh":
            builder.add_shape_mesh(body, mesh=newton.Mesh.create_box(0.25))
        else:
            for z in (-0.05, 0.05):
                builder.add_shape_sphere(body, xform=wp.transform((0.0, 0.0, z), wp.quat_identity()), radius=0.05)
        return builder

    for kinds in (("cube", "spheres"), ("cube", "mesh")):
        with test.subTest(kinds=kinds):
            env = newton.ModelBuilder()
            body = env.add_body(xform=wp.transform((0.0, 0.0, 0.5), wp.quat_identity()), label="object")
            env.add_body_variants(body, [variant(kind) for kind in kinds])
            scene = newton.ModelBuilder()
            scene.replicate(env, 2)
            scene.add_ground_plane()
            _rejects(
                test,
                scene,
                "2 bodies have shape variants \\(ModelBuilder.add_body_variants; bodies \\[0, 1\\]\\)",
                device,
            )


def test_rejects_invalid_arguments(test, device):
    """Refuse the constructor's arguments that no simulation takes, naming each.

    These are a thickness, a cloth strain rate or a strength ratio of joints or kinematic aims that is negative or not
    finite (a negative strain rate makes the membrane's energy unbounded below), and fewer than 3 segments around a
    round shape, or a fraction of one. Their smallest valid values are taken.
    """
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()))
    builder.add_shape_sphere(body, radius=0.1)
    _cloth(builder, 4, 0.05, 1.0)
    model = builder.finalize(device=device)
    for name, values in (
        ("contact_mesh_thickness", (-0.01, float("nan"))),
        ("cloth_strain_rate", (-5.0, float("inf"))),
        ("joint_strength_ratio", (-1.0, float("nan"))),
        ("kinematic_strength_ratio", (-1.0, float("inf"))),
    ):
        for value in values:
            with test.subTest(name=name, value=value):
                with test.assertRaisesRegex(ValueError, f"{name} must be finite and not negative, got {value}"):
                    newton.solvers.SolverUIPC.Config(**{name: value})
    for value in (2, 0, 7.5):
        with test.subTest(body_shape_segments=value):
            with test.assertRaisesRegex(
                ValueError, f"body_shape_segments must be a whole number of at least 3, got {value}"
            ):
                newton.solvers.SolverUIPC.Config(body_shape_segments=value)
    newton.solvers.SolverUIPC(
        model,
        newton.solvers.SolverUIPC.Config(
            contact_mesh_thickness=0.0, cloth_strain_rate=0.0, joint_strength_ratio=0.0, body_shape_segments=3
        ),
    )


def test_rejects_arguments_the_options_do_not_read(test, device):
    """Refuse a value other than the default of an argument that the other options leave unread.

    contact_kappa (also None) is refused under contact_constitution="al-ipc", which has no barrier, and
    kinematic_strength_ratio under kinematic_motion="jump", which has no aims. Their defaults are taken, and so are
    the values where they are read.
    """
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    _box_body(builder, (0.0, 0.0, 0.5), (0.1, 0.1, 0.1))
    model = builder.finalize(device=device)
    al = {"contact_constitution": "al-ipc"}
    for kwargs, pattern in (
        (
            {**al, "contact_kappa": 1.0e8},
            "contact_kappa sets the stiffness of the barrier, which contact_constitution='al-ipc' does not",
        ),
        ({**al, "contact_kappa": None}, "kappa sets the stiffness of the barrier"),
        (
            {"kinematic_motion": "jump", "kinematic_strength_ratio": 50.0},
            "kinematic_strength_ratio sets the strength of the aims of",
        ),
    ):
        with test.subTest(**{k: str(v) for k, v in kwargs.items()}):
            with test.assertRaisesRegex(ValueError, pattern):
                newton.solvers.SolverUIPC.Config(**kwargs)
    newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**al))
    newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(contact_kappa=1.0e8))
    newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(kinematic_strength_ratio=50.0))


def test_rejects_gradients(test, device):
    """Reject a model finalized with gradients, as SolverSteel does."""
    builder = _two_particles()
    model = builder.finalize(device=device, requires_grad=True)
    with test.assertRaisesRegex(NotImplementedError, "gradients"):
        newton.solvers.SolverUIPC(model)


def test_velocity_limits_draw_no_warning(test, device):
    """Take joint velocity limits without a warning, with or without ``joint_velocity_limits``.

    SolverUIPC bounds every degree of freedom's speed by its ``joint_velocity_limit`` (test_uipc_d6); with
    ``joint_velocity_limits=False`` it does not read them. Either way it builds and is notified without a warning.
    """
    builder = newton.ModelBuilder()
    for x, add in ((0.0, builder.add_joint_revolute), (1.0, builder.add_joint_ball)):  # DOF 0; DOFs 1 to 3
        link = builder.add_link(xform=wp.transform((x, 0.0, 1.0), wp.quat_identity()))
        builder.add_shape_box(link, hx=0.1, hy=0.1, hz=0.1)
        builder.add_articulation([add(-1, link, parent_xform=wp.transform((x, 0.0, 1.0), wp.quat_identity()))])
    model = builder.finalize(device=device)
    limits = model.joint_velocity_limit.numpy()
    limits[:] = 3.0
    model.joint_velocity_limit.assign(limits)
    for enabled in (True, False):
        with test.subTest(enabled=enabled), warnings.catch_warnings():
            warnings.simplefilter("error")
            solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(joint_velocity_limits=enabled))
            solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)


def _open_plane(builder, z=0.0):
    """A static square of two triangles, 2 m wide, at height ``z``: an open mesh."""
    vertices = np.array([[-1.0, -1.0, z], [1.0, -1.0, z], [1.0, 1.0, z], [-1.0, 1.0, z]], np.float32)
    plane = newton.Mesh(vertices, np.array([0, 1, 2, 0, 2, 3], np.int32), compute_inertia=False)
    builder.add_shape_mesh(body=-1, mesh=plane)


def _moved(model, **kwargs):
    """SolverUIPC on ``model``, and the text of its warning that it moved parts of the start apart (None: none)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**kwargs))
    texts = [str(w.message) for w in caught if "moved parts of the model's start apart" in str(w.message)]
    return solver, texts[0] if texts else None


def test_crossing_start_is_moved_apart(test, device):
    """Move apart the surfaces of different bodies that cross at the start, along the shortest way out.

    A step would not notice such a crossing, and the barrier would hold it. A box 1 cm through an open plane moves up
    by 1 cm and the gap of a separated pair (a tenth of its d_hat), not sideways, though the plane's diagonal crosses the
    box's sides too; a cloth pierced by a static box's vertical edges moves off the box's top or bottom, the shorter
    way. The crossings that contact ignores, and flat sheets, are left as they are.
    """
    from uipc_warp.validation import SurfaceChecker  # noqa: PLC0415

    with test.subTest(case="box through an open plane"):
        builder = newton.ModelBuilder()
        _open_plane(builder)
        _box_body(builder, (0.0, 0.0, 0.19), (0.2, 0.2, 0.2))  # 1 cm through the plane
        solver, text = _moved(builder.finalize(device=device))
        test.assertRegex(text, r"body 0 crossed static shape 0\): body 0 by 0\.01\d* m along \(0, 0, 1\)")
        shift = solver._start_shift[0][0]
        test.assertGreater(shift[2], 0.01)
        test.assertLess(shift[2], 0.0111)  # and a tenth of the box's d_hat, at most 1 mm
        test.assertLess(np.abs(shift[:2]).max(), 1e-9)
        test.assertEqual(SurfaceChecker.from_engine(solver._engine).intersections(solver._engine.vm.x), 0)
    with test.subTest(case="cloth through a static box"):
        builder = newton.ModelBuilder()
        builder.add_shape_box(
            -1, xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()), hx=0.1, hy=0.1, hz=0.1
        )
        _cloth(builder, 4, 0.1, 0.5, center=(0.033, 0.021))  # the box's vertical edges pierce its triangles
        solver, text = _moved(builder.finalize(device=device))
        test.assertRegex(text, r"particles 0 to 24 crossed static shape 0")
        shift = solver._start_shift[1]
        test.assertTrue(np.all(shift == shift[0]))  # the cloth moves as a whole
        test.assertGreater(abs(shift[0, 2]), 0.1)
        test.assertLess(abs(shift[0, 2]), 0.102)
        test.assertEqual(SurfaceChecker.from_engine(solver._engine).intersections(solver._engine.vm.x), 0)
    with test.subTest(case="crossings that contact ignores"):
        builder = newton.ModelBuilder()
        _open_plane(builder)
        # two overlapping shapes of one body, above the plane
        body = _box_body(builder, (0.0, 0.0, 0.5), (0.2, 0.2, 0.2))
        builder.add_shape_box(
            body, xform=wp.transform(wp.vec3(0.1, 0.0, 0.0), wp.quat_identity()), hx=0.2, hy=0.05, hz=0.05
        )
        # a kinematic body through the static plane
        kinematic = builder.add_body(xform=wp.transform(wp.vec3(0.6, 0.6, 0.0), wp.quat_identity()), is_kinematic=True)
        builder.add_shape_box(kinematic, hx=0.1, hy=0.1, hz=0.1)
        solver, text = _moved(builder.finalize(device=device))
        test.assertIsNone(text)
        # the surfaces do cross: the measurement let these crossings through
        test.assertGreater(SurfaceChecker.from_engine(solver._engine).intersections(solver._engine.vm.x), 0)
    with test.subTest(case="a flat sheet off the axes"):
        # a 10 x 10 cloth in the plane y = x + 50, 100 m wide: its float32 vertices are not exactly coplanar, and
        # the brute-force checker counts crossings between its nearly coplanar triangles, which are not there
        t = np.linspace(-50.0, 50.0, 10)
        x, z = np.meshgrid(t, t, indexing="ij")
        vertices = np.stack([x, x + 50.0, z], axis=-1).reshape(-1, 3)
        quads = [(10 * i + j, 10 * i + j + 10, 10 * i + j + 11, 10 * i + j + 1) for i in range(9) for j in range(9)]
        builder = newton.ModelBuilder()
        builder.add_cloth_mesh(
            pos=wp.vec3(0.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vertices=[wp.vec3(*v) for v in vertices],
            indices=[i for a, b, c, d in quads for i in (a, b, c, a, c, d)],
            vel=wp.vec3(0.0, 0.0, 0.0),
            density=0.1,
            tri_ke=1.0e4,
            tri_ka=1.0e4,
            tri_kd=0.0,
        )
        solver, text = _moved(builder.finalize(device=device))
        test.assertIsNone(text)
        test.assertGreater(SurfaceChecker.from_engine(solver._engine).intersections(solver._engine.vm.x), 0)


def test_start_in_contact_is_moved_apart(test, device):
    """Move apart surfaces of different bodies that start at or inside their contact thickness, naming what moved.

    Every step would fail on such a start. Each pair in contact starts a tenth of its d_hat apart (1 mm for the 0.25 m
    boxes, whose d_hat is 1 cm), the part that moves taking the whole move where the other does not move, and two free
    parts of equal mass half each. A gap above the thickness, also inside d_hat, is left as it is, and so is contact that
    the solve skips (surfaces that never move, the inside of a body).
    """

    def build(*parts, **kwargs):
        builder = newton.ModelBuilder()
        for part in parts:
            part(builder)
        return _moved(builder.finalize(device=device), **kwargs)

    def ground(builder):
        builder.add_ground_plane()

    def static_box(builder):
        # all coordinates of these boxes are exact in float32, so that touching faces are 0 m apart
        builder.add_shape_box(
            -1, xform=wp.transform(wp.vec3(0.0, 0.0, 0.125), wp.quat_identity()), hx=0.125, hy=0.125, hz=0.125
        )

    def box(z, kinematic=False, half=0.125):
        def add(builder):
            b = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity()), is_kinematic=kinematic)
            builder.add_shape_box(b, hx=half, hy=half, hz=half)

        return add

    def cloth(z, center=(0.0, 0.0)):
        return lambda builder: _cloth(builder, 4, 0.05, z, center=center)

    def particle(z, radius, x=0.0):
        return lambda builder: builder.add_particle(wp.vec3(x, 0.0, z), wp.vec3(0.0, 0.0, 0.0), 1.0e-3, radius=radius)

    def margin_box(z, margin):
        def add(builder):
            b = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity()))
            builder.add_shape_box(b, hx=0.125, hy=0.125, hz=0.125, cfg=newton.ModelBuilder.ShapeConfig(margin=margin))

        return add

    def thick_ground(builder):
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(margin=0.01))

    # (case, parts, kwargs, the warning, the move of body 0 or particle 0 along z or x)
    for case, parts, kwargs, pattern, move in (
        ("on the ground", (ground, box(0.125)), {}, r"body 0 started 0 m from plane shape 0.*body 0 by 0\.001 m "
         r"along \(0, 0, 1\)", ("body", 2, 0.001)),
        ("into the ground", (ground, box(0.12)), {}, r"started -0\.005 m from plane shape 0.*by 0\.006 m",
         ("body", 2, 0.006)),
        ("on a static box", (static_box, box(0.375)), {}, r"body 0 started 0 m from static shape 0", ("body", 2, 0.001)),
        ("on another body", (box(0.125), box(0.375)), {}, r"by 0\.0005 m along \(0, 0, -?1\)", ("body", 2, -0.0005)),
        # 1 cm cubes stacked in touching contact: in float32 these faces are 9.3e-10 m apart; d_hat 1.25 mm
        ("apart by rounding", (box(0.015, half=0.005), box(0.025, half=0.005)), {}, r"by 6\.2\d*e-05 m",
         ("body", 2, -6.25e-5)),
        ("cloth inside its thickness", (static_box, cloth(0.251)), {"contact_mesh_thickness": 0.002},
         r"thickness of 0\.002 m\): particles 0 to 24 by 0\.002 m along \(0, 0, 1\)", ("particle", 2, 0.002)),
        # a free particle's thickness is its radius, a shape's its margin; a pair's is the sum of its two sides'
        ("particle inside its radius", (ground, particle(0.099, 0.1)), {},
         r"particle 0 started 0\.099 m from plane shape 0, at or inside their contact thickness of 0\.1 m",
         ("particle", 2, 0.002)),
        ("two particles inside their radii", (particle(1.0, 0.1), particle(1.0, 0.1, x=0.15)), {},
         r"particle 0 by 0\.0255 m along \(-1, 0, 0\)", ("particle", 0, -0.0255)),
        ("box inside its margin", (ground, margin_box(0.13, 0.01)), {}, r"started 0\.005 m from plane shape 0",
         ("body", 2, 0.006)),
        ("box inside the ground's margin", (thick_ground, margin_box(0.13, 0.0)), {}, r"thickness of 0\.01 m",
         ("body", 2, 0.006)),
        ("both margins", (thick_ground, margin_box(0.14, 0.01)), {}, r"started 0\.015 m from plane shape 0, at or "
         r"inside their contact thickness of 0\.02 m", ("body", 2, 0.006)),
    ):  # fmt: skip
        with test.subTest(case=case):
            solver, text = build(*parts, **kwargs)
            test.assertIsNotNone(text)
            test.assertRegex(text, pattern)
            kind, axis, value = move
            shift = solver._start_shift[0 if kind == "body" else 1][0]
            test.assertAlmostEqual(shift[axis], value, delta=max(2e-3 * abs(value), 1e-7))
    # a gap above the thickness, here inside d_hat (1 mm, 1 um); a kinematic body on a static box; touching shapes of
    # one body
    test.assertIsNone(
        build(ground, static_box, box(0.376), cloth(0.003, center=(1.0, 0.0)), contact_mesh_thickness=0.002)[1]
    )
    test.assertIsNone(build(box(0.125), box(0.375 + 1.0e-6))[1])
    test.assertIsNone(build(static_box, box(0.375, kinematic=True))[1])
    # each pair's own thickness: a small particle 1 cm above a static box beside a large particle far away; a free
    # particle and a box above their radius and margins; a cloth 3 mm above the ground whatever its radius (0.1)
    test.assertIsNone(build(static_box, particle(0.26, 0.001), particle(0.5, 0.1, x=3.0))[1])
    test.assertIsNone(build(ground, particle(0.101, 0.1, x=1.0), margin_box(0.136, 0.01))[1])
    test.assertIsNone(build(thick_ground, margin_box(0.146, 0.01))[1])

    def two_shapes(builder):
        b = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.2), wp.quat_identity()))
        builder.add_shape_box(b, hx=0.125, hy=0.125, hz=0.125)
        builder.add_shape_box(
            b, xform=wp.transform(wp.vec3(0.0, 0.0, 0.25), wp.quat_identity()), hx=0.125, hy=0.125, hz=0.125
        )

    test.assertIsNone(build(ground, two_shapes)[1])


def _kinematic_root_pendulum(device):
    """Newton's test_kinematic_links scene of a kinematic revolute root, without gravity: a kinematic link that turns
    about y with a box 0.6 m out along x, a pendulum link hinged to it 0.45 m out with a sphere, and a free probe sphere
    at x = 0.72 m. The links are added without a pose: the model holds them at the identity, where the probe crosses
    the root's box (and, built where forward kinematics puts it, the pendulum's sphere)."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    root = builder.add_link(mass=1.0, is_kinematic=True, label="kinematic_root")
    pendulum = builder.add_link(mass=1.0, label="pendulum")
    joints = [
        builder.add_joint_revolute(parent=-1, child=root, axis=newton.Axis.Y),
        builder.add_joint_revolute(
            parent=root,
            child=pendulum,
            axis=newton.Axis.Y,
            parent_xform=wp.transform(wp.vec3(0.45, 0.0, 0.0), wp.quat_identity()),
        ),
    ]
    builder.add_articulation(joints)
    builder.add_shape_box(
        root, xform=wp.transform(wp.vec3(0.6, 0.0, 0.0), wp.quat_identity()), hx=0.15, hy=0.08, hz=0.08
    )
    builder.add_shape_sphere(pendulum, xform=wp.transform(wp.vec3(0.3, 0.0, 0.0), wp.quat_identity()), radius=0.1)
    probe = builder.add_body(xform=wp.transform(wp.vec3(0.72, 0.0, 0.0), wp.quat_identity()), mass=0.6, label="probe")
    builder.add_shape_sphere(probe, radius=0.1)
    return builder.finalize(device=device), root, probe


def test_start_of_posed_bodies_is_checked_on_the_first_step(test, device):
    """Check the start of a pair with a kinematic body on the first step's state_in, not on the model's state.

    The caller writes a kinematic body's pose. Newton's kinematic-root pendulum, whose probe sphere crosses the root's
    box in the model and is 0.43 m clear of it once the caller turns the root to -1 rad for the first step, runs, and
    the probe is pushed without being crossed: by the turning box, or by the pendulum's sphere, which the hinge pulls
    0.43 m onto the turned root in the first step and which then spins (it reaches the probe first when the pendulum
    takes libuipc's body stiffness in that step, as it does by default at rest). A kinematic box that the first step's state_in puts through a
    body fails that step before it runs, by name, and the first step again from a clear state runs. One that crosses the
    body in the model is not refused when the solver is built: the first step from the model's state fails, and a first
    step from a clear state then runs, and the steps captured after it.
    """

    def clearance(q):
        """The probe sphere's distance from the root's box less its radius, from the bodies' poses ``q``."""
        root_pose = wp.transform(wp.vec3(*q[root, :3]), wp.quat(*q[root, 3:]))
        local = np.array(wp.transform_point(wp.transform_inverse(root_pose), wp.vec3(*q[probe, :3])))
        d = np.abs(local - (0.6, 0.0, 0.0)) - (0.15, 0.08, 0.08)
        return float(np.linalg.norm(np.maximum(d, 0.0)) + min(d.max(), 0.0)) - 0.1

    def sphere_clearance(q):
        """The probe sphere's distance from the pendulum's sphere less both radii."""
        pose = wp.transform(wp.vec3(*q[pendulum, :3]), wp.quat(*q[pendulum, 3:]))
        centre = np.array(wp.transform_point(pose, wp.vec3(0.3, 0.0, 0.0)))
        return float(np.linalg.norm(q[probe, :3] - centre)) - 0.2

    model, root, probe = _kinematic_root_pendulum(device)
    pendulum = model.body_label.index("pendulum")
    test.assertLess(clearance(model.body_q.numpy()), -0.1)
    solver = newton.solvers.SolverUIPC(model)  # refused before: the probe crosses the root's box in the model
    dt, omega = 1.0 / 240.0, 2.0
    s0, s1 = model.state(), model.state()
    start = s0.body_q.numpy()[probe, :3].copy()
    speed, closest, closest_sphere = 0.0, np.inf, np.inf
    for k in range(120):  # the test's prescribed motion: the root turns from -1 rad at 2 rad/s
        q, qd = s0.body_q.numpy(), s0.body_qd.numpy()
        q[root] = [0.0, 0.0, 0.0, *wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), -1.0 + omega * k * dt)]
        qd[root] = [0.0, 0.0, 0.0, 0.0, omega, 0.0]
        s0.body_q.assign(q)
        s0.body_qd.assign(qd)
        if k == 0:
            test.assertGreater(clearance(q), 0.4)
        solver.step(s0, s1, None, None, dt)
        s0, s1 = s1, s0
        speed = max(speed, float(np.linalg.norm(s0.body_qd.numpy()[probe, :3])))
        closest = min(closest, clearance(s0.body_q.numpy()))
        closest_sphere = min(closest_sphere, sphere_clearance(s0.body_q.numpy()))
    test.assertGreater(speed, 2e-2)
    test.assertGreater(float(np.linalg.norm(s0.body_q.numpy()[probe, :3] - start)), 1e-2)
    # the box or the pendulum's sphere reaches the probe, and both stay out of it up to the sagitta of a triangulated
    # sphere (8.6e-4 m), twice that between the spheres
    test.assertLess(min(closest, closest_sphere), 0.01)
    test.assertGreater(closest, -1e-3)
    test.assertGreater(closest_sphere, -2e-3)

    def boxes(x):
        """A box body at the origin and a kinematic box ('pusher') of its size at ``x`` along x."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        _box_body(builder, (0.0, 0.0, 1.0), (0.1, 0.1, 0.1))
        kinematic = builder.add_body(
            xform=wp.transform(wp.vec3(x, 0.0, 1.0), wp.quat_identity()), is_kinematic=True, label="pusher"
        )
        builder.add_shape_box(kinematic, hx=0.1, hy=0.1, hz=0.1)
        return builder.finalize(device=device), kinematic

    def placed(model, kinematic, x):
        state = model.state()
        q = state.body_q.numpy()
        q[kinematic, 0] = x
        state.body_q.assign(q)
        return state

    # clear in the model, through the body in the first step's state_in
    model, kinematic = boxes(1.0)
    solver = newton.solvers.SolverUIPC(model)
    through = r"failed on THICKNESS_VIOLATED before it ran: .* puts the surfaces of body [01]{} and body [01]{} through"
    pusher = r"( \('pusher'\))?"
    with test.assertRaisesRegex(RuntimeError, through.format(pusher, pusher)):
        solver.step(placed(model, kinematic, 0.05), model.state(), None, None, 0.01)
    s1 = model.state()
    solver.step(model.state(), s1, None, None, 0.01)  # the first step again, from the model's clear state
    np.testing.assert_allclose(s1.body_q.numpy()[kinematic, :3], [1.0, 0.0, 1.0], rtol=0.0, atol=1e-6)
    # through the body in the model: not refused at construction, since the caller writes the pusher's pose
    model, kinematic = boxes(0.05)
    solver = newton.solvers.SolverUIPC(model)
    s0, s1 = placed(model, kinematic, 1.0), model.state()
    with test.assertRaisesRegex(RuntimeError, through.format(pusher, pusher)):
        solver.step(model.state(), s1, None, None, 0.01)
    frames = solver._engine.frames
    solver.step(s0, s1, None, None, 0.01)
    with wp.ScopedCapture(device=device) as capture:
        solver.step(s1, s0, None, None, 0.01)
    wp.capture_launch(capture.graph)
    test.assertEqual(solver._engine.frames, frames + 2)


def test_captured_first_step_checks_posed_bodies_on_the_device(test, device):
    """Check a kinematic body's start in a captured first step on the pose the step takes from state_in.

    A kinematic box crosses a body in model.body_q. Written clear of it into state_0, the captured first step takes it
    there and reports no failure, the box at its written pose. Written through the body, the replayed step fails before
    it runs, and check_status raises, naming the two bodies. A check of the model's state, the one state of the first
    step that the host can read while it captures, would refuse both.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    _box_body(builder, (0.0, 0.0, 1.0), (0.1, 0.1, 0.1))
    pusher = builder.add_body(
        xform=wp.transform(wp.vec3(0.05, 0.0, 1.0), wp.quat_identity()), is_kinematic=True, label="pusher"
    )
    builder.add_shape_box(pusher, hx=0.1, hy=0.1, hz=0.1)
    model = builder.finalize(device=device)
    for x in (1.0, 0.05):
        solver = newton.solvers.SolverUIPC(model)
        observables = solver.observables({solver.ObservableKind.STATUS})
        s0, s1 = model.state(), model.state()
        q = s0.body_q.numpy()
        q[pusher, 0] = x
        s0.body_q.assign(q)
        with wp.ScopedCapture(device=device) as capture:
            solver.step(s0, s1, None, None, 0.01, observables=observables)
        wp.capture_launch(capture.graph)
        with test.subTest(x=x):
            if x == 1.0:
                test.assertFalse(solver.check_status(observables))
                np.testing.assert_allclose(s1.body_q.numpy()[pusher, :3], [1.0, 0.0, 1.0], rtol=0.0, atol=1.0e-5)
            else:
                with test.assertRaisesRegex(
                    RuntimeError,
                    r"The last step failed before it ran: the state the step took from state_in puts the surfaces of "
                    r"body [01]\b.* and body [01]\b.* through each other",
                ):
                    solver.check_status(observables)


def _pendulum(worlds=1, gravity=-9.81):
    """A box of 0.2 m hanging 1 m below a revolute joint 2 m above the ground plane, in ``worlds`` worlds (a builder)."""
    world = newton.ModelBuilder(gravity=(0.0, 0.0, gravity), up_axis=newton.Axis.Z)
    link = world.add_link()
    world.add_shape_box(link, hx=0.1, hy=0.1, hz=0.1)
    joint = world.add_joint_revolute(
        -1,
        link,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        axis=wp.vec3(0.0, 1.0, 0.0),
    )
    world.add_articulation([joint])
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, gravity), up_axis=newton.Axis.Z)
    builder.add_ground_plane()
    builder.replicate(world, worlds)
    return builder


def _write_z(state, body, z):
    q = state.body_q.numpy()
    q[body, 2] = z
    state.body_q.assign(q)


def test_state_written_between_steps_is_checked(test, device):
    """Fail a step before it runs when the state written before it puts surfaces at or inside contact thickness.

    The case is the pendulum whose box is written 1 cm through the ground, which the joint used to pull out of it in the
    step with no status bit. An eager step raises, naming the box, the ground plane and their distance, and a step from
    a valid state then runs; a captured step sets THICKNESS_VIOLATED, leaves the box where it was written, and
    check_status raises with the pair; and so under AL-IPC. A free particle written below the ground fails the same way.
    """
    named = r"( \('[^']*'\))?"  # a body's label, where it has one of its own
    # the box's lowest vertex 1 cm under the ground, to the turn of the swinging box and float32 (-0.0100003 m)
    expected = (
        rf"puts body 0{named} and plane shape 0 -0\.01(?:00\d*)? m apart, at or inside their contact thickness \(0 m\)"
    )
    for constitution in ("ipc", "al-ipc"):
        with test.subTest(contact_constitution=constitution):
            model = _pendulum().finalize(device=device)
            solver = newton.solvers.SolverUIPC(
                model, newton.solvers.SolverUIPC.Config(contact_constitution=constitution)
            )
            s0, s1 = model.state(), model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
            for _ in range(4):
                solver.step(s0, s1, None, None, 5e-3)
                s0, s1 = s1, s0
            z = float(s0.body_q.numpy()[0, 2])
            _write_z(s0, 0, 0.09)
            with test.assertRaisesRegex(RuntimeError, r"failed on THICKNESS_VIOLATED before it ran: .*" + expected):
                solver.step(s0, s1, None, None, 5e-3)
            _write_z(s0, 0, z)
            solver.step(s0, s1, None, None, 5e-3)
    model = _pendulum().finalize(device=device)
    solver = newton.solvers.SolverUIPC(model)
    observables = solver.observables({solver.ObservableKind.STATUS})
    s0, s1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    solver.step(s0, s1, None, None, 5e-3, observables=observables)
    with wp.ScopedCapture(device=device) as capture:
        solver.step(s1, s0, None, None, 5e-3, observables=observables)
    for z, fails in ((0.5, False), (0.09, True)):
        _write_z(s1, 0, z)
        wp.capture_launch(capture.graph)
        word = int(observables.status.numpy()[0])
        test.assertEqual(bool(word & solver.StatusBits.THICKNESS_VIOLATED), fails, z)
        if fails:
            test.assertEqual(float(s0.body_q.numpy()[0, 2]), np.float32(0.09))
            with test.assertRaisesRegex(RuntimeError, r"The last step failed before it ran: .*" + expected):
                solver.check_status(observables)
        else:
            test.assertFalse(solver.check_status(observables))
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    builder.add_particle(wp.vec3(0.0, 0.0, 0.5), wp.vec3(0.0, 0.0, 0.0), mass=0.01, radius=0.01)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model)
    s0, s1 = model.state(), model.state()
    solver.step(s0, s1, None, None, 5e-3)
    s1.particle_q.assign(np.array([[0.0, 0.0, 0.005]], np.float32))
    with test.assertRaisesRegex(RuntimeError, r"puts particle 0 and plane shape 0 0\.005 m apart"):
        solver.step(s1, s0, None, None, 5e-3)


def test_written_state_is_checked_without_a_sweep(test, device):
    """Check a written state as it is, with no sweep from where the last step left it.

    Of two free boxes without gravity, one written to the other side of the other, through the space it fills, is a
    valid reset and the step runs; written into it, the step fails, naming the two boxes' surfaces through each other. A
    step that writes only a velocity, or nothing, asks for no check; one that writes a position asks for it.
    """
    named = r"( \('[^']*'\))?"  # a body's label, where it has one of its own
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    a = _box_body(builder, (0.0, 0.0, 1.0), (0.1, 0.1, 0.1))
    b = _box_body(builder, (1.0, 0.0, 1.0), (0.1, 0.1, 0.1))
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model)
    s0, s1 = model.state(), model.state()
    solver.step(s0, s1, None, None, 0.01)
    s0.assign(s1)
    solver.step(s0, s1, None, None, 0.01)
    test.assertEqual(int(solver._start_request.numpy()[0]), 0)  # nothing written
    s0.assign(s1)
    qd = s0.body_qd.numpy()
    qd[b, 0] = -0.5
    s0.body_qd.assign(qd)
    solver.step(s0, s1, None, None, 0.01)
    test.assertEqual(int(solver._start_request.numpy()[0]), 0)  # a velocity alone
    s0.assign(s1)
    q = s0.body_q.numpy()
    q[b, 0] = -1.0  # past box a
    s0.body_q.assign(q)
    solver.step(s0, s1, None, None, 0.01)
    test.assertEqual(int(solver._start_request.numpy()[0]), 1)
    s0.assign(s1)
    q = s0.body_q.numpy()
    q[b, :3] = (0.05, 0.01, 1.013)  # through box a
    s0.body_q.assign(q)
    with test.assertRaisesRegex(
        RuntimeError, rf"puts the surfaces of body [{a}{b}]{named} and body [{a}{b}]{named} through each other"
    ):
        solver.step(s0, s1, None, None, 0.01)


def test_written_state_fails_its_world_alone(test, device):
    """Fail only world 1 of independent worlds when a state written in world 1 goes through the ground.

    An eager step raises, naming world 1 and its pair, and world 0 takes its step, as the same world takes it alone.
    """
    named = r"( \('[^']*'\))?"  # a body's label, where it has one of its own
    model = _pendulum(worlds=2).finalize(device=device)
    alone = _pendulum().finalize(device=device)
    solver, solo = newton.solvers.SolverUIPC(model), newton.solvers.SolverUIPC(alone)
    test.assertTrue(solver._independent)
    s0, s1 = model.state(), model.state()
    a0, a1 = alone.state(), alone.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    newton.eval_fk(alone, alone.joint_q, alone.joint_qd, a0)
    solver.step(s0, s1, None, None, 5e-3)
    solo.step(a0, a1, None, None, 5e-3)
    _write_z(s1, 1, 0.09)
    with test.assertRaisesRegex(
        RuntimeError,
        r"failed in 1 of its 2 worlds, world 1 on THICKNESS_VIOLATED.*Before the step ran, the state the "
        rf"step took from state_in in world 1 puts body 1{named} and plane shape 0 -0\.01(?:00\d*)? m apart",
    ):
        solver.step(s1, s0, None, None, 5e-3)
    solo.step(a1, a0, None, None, 5e-3)
    np.testing.assert_allclose(s0.body_q.numpy()[0], a0.body_q.numpy()[0], rtol=0.0, atol=1e-6)
    test.assertEqual(float(s0.body_q.numpy()[1, 2]), np.float32(0.09))


def test_kinematic_placements_are_checked(test, device):
    """Sweep a kinematic body's move between steps, and check its placement on the step after a reset.

    A kinematic body's move between steps is swept, not checked as written: a step after the kinematic box moves asks
    for no check. A step that places it without a sweep, the step after a reset, checks it: the kinematic box placed
    through a free box fails that step.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    _box_body(builder, (0.0, 0.0, 1.0), (0.1, 0.1, 0.1))
    pusher = builder.add_body(
        xform=wp.transform(wp.vec3(1.0, 0.0, 1.0), wp.quat_identity()), is_kinematic=True, label="pusher"
    )
    builder.add_shape_box(pusher, hx=0.1, hy=0.1, hz=0.1)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(kinematic_motion="jump"))
    s0, s1 = model.state(), model.state()
    solver.step(s0, s1, None, None, 0.01)
    s0.assign(s1)
    q = s0.body_q.numpy()
    q[pusher, 0] = 0.8
    s0.body_q.assign(q)
    solver.step(s0, s1, None, None, 0.01)
    test.assertEqual(int(solver._start_request.numpy()[0]), 0)  # swept
    s0.assign(s1)
    solver.reset(s0, flags=0)
    q = s0.body_q.numpy()
    q[pusher, :3] = (0.05, 0.01, 1.013)
    s0.body_q.assign(q)
    with test.assertRaisesRegex(RuntimeError, r"failed on THICKNESS_VIOLATED before it ran: .*through each other"):
        solver.step(s0, s1, None, None, 0.01)


def test_external_forces_match_closed_form(test, device):
    """Accelerate a particle with particle_f and two free boxes with body_f and with a free joint's joint_f.

    Without gravity, a constant force F and torque tau give implicit Euler's x_k = x_0 + a dt^2 k (k + 1) / 2 for
    the centre of mass (a = F / m) and the same law for the angle about a principal axis (alpha = tau / I_zz), from
    rest. The boxes' shapes sit off their body origins, so the force also exercises the centre-of-mass offset.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    particle = builder.add_particle(wp.vec3(0.0, 1.0, 1.0), wp.vec3(0.0, 0.0, 0.0), 0.5)
    bodies = []
    for y in (0.0, -1.0):
        b = builder.add_body(xform=wp.transform(wp.vec3(0.0, y, 1.0), wp.quat_identity()))
        builder.add_shape_box(
            b, xform=wp.transform(wp.vec3(0.1, 0.0, 0.0), wp.quat_identity()), hx=0.1, hy=0.05, hz=0.08
        )
        bodies.append(b)
    model = builder.finalize(device=device)
    # libuipc's body stiffness: the closed forms are rigid ones, and with the default stiffness a box of unequal sides
    # that a torque starts turning runs 7e-4 of its turn ahead of a rigid one after a step (docs/solvers/uipc.rst > "Rigid # bodies")
    solver = newton.solvers.SolverUIPC(
        model,
        newton.solvers.SolverUIPC.Config(
            newton_velocity_tolerance=1e-6, pcg_tolerance=1e-12, newton_semi_implicit=False, body_stiffness=1.0e8
        ),
    )
    m = model.body_mass.numpy()[bodies[0]]
    I_zz = model.body_inertia.numpy()[bodies[0]][2, 2]
    com = model.body_com.numpy()[bodies[0]].astype(np.float64)
    force, torque = np.array([m, 0.5 * m, 0.0]), np.array([0.0, 0.0, I_zz])  # 1 and 0.5 m/s^2, 1 rad/s^2
    f_particle = np.array([0.0, 0.0, 1.0])  # 2 m/s^2
    s0, s1 = model.state(), model.state()
    control = model.control()
    wrench = np.concatenate([force, torque]).astype(np.float32)
    joint_f = control.joint_f.numpy()
    joint_f[model.joint_qd_start.numpy()[1] : model.joint_qd_start.numpy()[1] + 6] = wrench
    control.joint_f.assign(joint_f)
    observables = solver.observables({solver.ObservableKind.STATUS, solver.ObservableKind.SOLVER_RESIDUAL})
    x0 = model.particle_q.numpy()[particle].astype(np.float64)
    q0 = model.body_q.numpy().astype(np.float64)
    dt = 0.01
    for k in range(1, 11):
        for s in (s0, s1):
            body_f = np.zeros((model.body_count, 6), np.float32)
            body_f[bodies[0]] = wrench
            s.body_f.assign(body_f)
            s.particle_f.assign(np.array([f_particle], np.float32))
        solver.step(s0, s1, control, None, dt, observables=observables)
        s0, s1 = s1, s0
        test.assertEqual(observables.status.numpy().tolist(), [0, 0])  # the global entry, and world 0 unused
        residual = float(observables.solver_residual.numpy()[-1])
        test.assertGreater(residual, 0.0)
        test.assertLessEqual(residual, 1.0)
        ramp = dt * dt * k * (k + 1) / 2.0
        np.testing.assert_allclose(s0.particle_q.numpy()[particle], x0 + 2.0 * f_particle * ramp, atol=1e-6)
        np.testing.assert_allclose(s0.particle_qd.numpy()[particle], 2.0 * f_particle * k * dt, atol=1e-6)
        q, qd = s0.body_q.numpy(), s0.body_qd.numpy()
        for b in bodies:
            angle = 2.0 * np.arctan2(q[b, 5], q[b, 6])
            R = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
            x_com = q[b, :3] + R @ com
            np.testing.assert_allclose(x_com, q0[b, :3] + com + force / m * ramp, atol=1e-6)
            np.testing.assert_allclose(qd[b, :3], force / m * k * dt, atol=1e-6)
            # the affine body is near-rigid: its rotation is within 1e-5 of the rigid one (measured)
            test.assertAlmostEqual(angle, ramp, delta=1e-4 * ramp)
            np.testing.assert_allclose(qd[b, 3:], [0.0, 0.0, k * dt], atol=1e-4 * k * dt)


def test_free_joint_force_pushes_the_parent(test, device):
    """Push the child by joint_f on its free joint and the parent body by the reaction.

    Without gravity, joint_f acts on the free joint of a body whose parent is another body: the child is pushed by the
    force, as implicit Euler from rest gives it, and the parent by the reaction, so that the pair's momentum stays 0 (as
    SolverXPBD applies it).
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
    parent = builder.add_link(xform=wp.transform((1.0, 0.0, 0.0), wp.quat_identity()))
    builder.add_shape_box(parent, hx=0.1, hy=0.1, hz=0.1)
    child = builder.add_link(xform=wp.transform((1.5, 0.0, 0.0), wp.quat_identity()))
    builder.add_shape_box(child, hx=0.1, hy=0.1, hz=0.1)
    builder.add_articulation([builder.add_joint_free(parent), builder.add_joint_free(child, parent=parent)])
    model = builder.finalize(device=device)
    control = model.control()
    f = np.zeros(model.joint_dof_count, np.float32)
    f[6:9] = (0.0, 2.0, 0.0)  # the force of the child's free joint, at its centre of mass
    control.joint_f.assign(f)
    h, steps = 0.01, 20
    qd = []
    s0, s1 = model.state(), model.state()
    solver = newton.solvers.SolverUIPC(
        model,
        newton.solvers.SolverUIPC.Config(
            newton_velocity_tolerance=1e-6, pcg_tolerance=1e-12, newton_semi_implicit=False
        ),
    )
    for _ in range(steps):
        solver.step(s0, s1, control, None, h)
        s0, s1 = s1, s0
        qd.append(s0.body_qd.numpy().copy())
    qd = np.array(qd)
    mass = model.body_mass.numpy()
    momentum = mass[parent] * qd[:, parent, 0:3] + mass[child] * qd[:, child, 0:3]
    np.testing.assert_allclose(momentum, 0.0, atol=1e-6)
    n = np.arange(1, steps + 1)
    np.testing.assert_allclose(qd[:, child, 1], 2.0 * n * h / mass[child], rtol=1e-5)


@requires("uipc_warp")
class TestSolverUIPCInputs(unittest.TestCase):
    """What the solver takes from a model, a state and a control, and what it rejects."""

    def test_cpu_device(self):
        """Reject a model on the CPU: the engine runs on CUDA devices only."""
        model = _two_particles().finalize(device="cpu")
        with self.assertRaisesRegex(NotImplementedError, "CUDA"):
            newton.solvers.SolverUIPC(model)

    def test_velocity_limit_bound_is_newtons_default(self):
        """Use Newton's default as the velocity limit below which SolverUIPC bounds a degree of freedom's speed."""
        from newton._src.solvers.uipc.joints import _VELOCITY_LIMIT  # noqa: PLC0415

        self.assertEqual(_VELOCITY_LIMIT, newton.ModelBuilder.JointDofConfig().velocity_limit)

    def test_import_checks_the_version(self):
        """Refuse a libuipc-warp of the wrong release, naming the reason, in PEP 440 order.

        A libuipc-warp older than the release SolverUIPC is written for, a development build of that release among them,
        is refused, naming it; one of the next minor release or later, its development builds among them, is refused,
        saying why. The release and later 0.5 versions are taken, their development builds among them. Every refusal
        gives the one install command, pinned to the release SolverUIPC is tested with.
        """
        import uipc_warp  # noqa: PLC0415

        imported = newton.solvers.SolverUIPC._uipc_warp

        def refused(pattern):
            newton.solvers.SolverUIPC._uipc_warp = None
            with self.assertRaisesRegex(
                ImportError, pattern + r".*pip install git\+https://github\.com/OrangeEarth15/libuipc-warp@v0\.6\.0$"
            ):
                newton.solvers.SolverUIPC._import_uipc_warp()

        taken = "0\\.6\\.0 or a later 0\\.6 release"
        try:
            for version in ("0.6.0", "0.6.1.dev0", "0.6.12"):
                with mock.patch.object(uipc_warp, "__version__", version):
                    newton.solvers.SolverUIPC._uipc_warp = None
                    self.assertIs(newton.solvers.SolverUIPC._import_uipc_warp(), uipc_warp)
            for version in ("0.6.0.dev0", "0.5.2.dev0", "0.5.1", "0.5.0"):
                with mock.patch.object(uipc_warp, "__version__", version):
                    refused(f"requires libuipc-warp {taken}, and the installed one is {version}:")
            for version in ("0.7.0.dev0", "0.7.0", "0.8.1", "1.0"):
                with mock.patch.object(uipc_warp, "__version__", version):
                    refused(
                        f"requires libuipc-warp {taken}, and the installed one is {version}\\. A 0\\.x minor release "
                        "of libuipc-warp may change the interface SolverUIPC calls, so SolverUIPC takes 0\\.6 releases "
                        "only, the ones it is tested with\\. Install one: "
                    )
        finally:
            newton.solvers.SolverUIPC._uipc_warp = imported

    def test_contact_elements_match_shape_contact_pairs(self):
        """Enable exactly Model.shape_contact_pairs between shapes on different bodies through the contact elements.

        On random models (collision groups -2 to 3, worlds -1 and 0, collide flags, friction coefficients, filter pairs,
        shapes on one body), the shape pairs that SolverUIPC's contact elements enable on different bodies, less the
        excluded pairs (the filter pairs), are exactly Model.shape_contact_pairs, with the mean of the two coefficients;
        particles meet the shapes with COLLIDE_PARTICLES.
        """
        from newton._src.solvers.uipc.contacts import _contact_elements  # noqa: PLC0415
        from newton._src.solvers.uipc.scene import _colliding_shapes  # noqa: PLC0415

        rng = np.random.default_rng(7)
        for trial in range(40):
            builder = newton.ModelBuilder()

            def shape(body, builder=builder):
                cfg = newton.ModelBuilder.ShapeConfig(
                    collision_group=int(rng.choice([-2, -1, 0, 1, 2, 3])),
                    has_shape_collision=bool(rng.random() < 0.8),
                    has_particle_collision=bool(rng.random() < 0.8),
                    mu=float(rng.choice([0.2, 0.5])),
                )
                xform = wp.transform(wp.vec3(*rng.uniform(-1.0, 1.0, 3)), wp.quat_identity())
                return builder.add_shape_box(body, xform=xform, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)

            for local in (False, True):
                if local:
                    builder.begin_world()
                for _ in range(int(rng.integers(0, 3))):
                    shape(-1)
                for _ in range(int(rng.integers(1, 4))):
                    body = builder.add_body(xform=wp.transform(wp.vec3(*rng.uniform(-1.0, 1.0, 3)), wp.quat_identity()))
                    for _ in range(int(rng.integers(1, 3))):
                        shape(body)
                if local:
                    builder.end_world()
            for _ in range(int(rng.integers(0, 4))):
                a, b = rng.choice(builder.shape_count, 2, replace=False)
                builder.add_shape_collision_filter_pair(int(a), int(b))
            if trial % 2:
                builder.add_particle(wp.vec3(0.0, 0.0, 3.0), wp.vec3(0.0, 0.0, 0.0), 1.0)
            model = builder.finalize(device="cpu")
            elements = _contact_elements(model)
            body = model.shape_body.numpy()
            mu = model.shape_material_mu.numpy().astype(np.float64)
            shapes = np.flatnonzero(_colliding_shapes(model))
            enabled = set()
            for i in shapes:
                for j in shapes[shapes > i]:
                    e, f = elements.shape[i], elements.shape[j]
                    if body[i] != body[j] and elements.enabled[e, f]:
                        enabled.add((int(i), int(j)))
                        self.assertAlmostEqual(elements.mu[e, f], 0.5 * (mu[i] + mu[j]), places=7)
            enabled -= {tuple(map(int, p)) for p in elements.excluded}  # the pairs of parts that do not collide
            listed = model.shape_contact_pairs
            listed = set() if listed is None else {tuple(sorted(map(int, p))) for p in listed.numpy()}
            self.assertEqual(enabled, listed, f"trial {trial}")
            if model.particle_count:
                flags = model.shape_flags.numpy()
                p = elements.particle[0]
                for i in shapes:
                    self.assertEqual(
                        bool(elements.enabled[p, elements.shape[i]]),
                        bool(flags[i] & int(newton.ShapeFlags.COLLIDE_PARTICLES)),
                    )

    def test_contact_elements_take_any_pair_array(self):
        """Collide exactly the pairs of a pair array assigned to the model.

        On random models of static shapes and bodies (collision groups -2 to 3, collide flags, filter pairs), with
        Model.shape_contact_pairs replaced by a random half of the pairs of laid-out shapes on different bodies (pairs
        that Newton's rules keep apart among them, pairs that they let collide left out), the shape pairs that the
        contact elements enable on different bodies less the excluded pairs are that half. A listed pair of two shapes
        of one body is refused, naming the shapes.
        """
        from newton._src.solvers.uipc.contacts import _contact_elements  # noqa: PLC0415
        from newton._src.solvers.uipc.scene import _colliding_shapes  # noqa: PLC0415

        rng = np.random.default_rng(17)
        for trial in range(40):
            builder = newton.ModelBuilder()

            def shape(body, builder=builder):
                cfg = newton.ModelBuilder.ShapeConfig(
                    collision_group=int(rng.choice([-2, -1, 0, 1, 2, 3])),
                    has_shape_collision=bool(rng.random() < 0.8),
                )
                xform = wp.transform(wp.vec3(*rng.uniform(-1.0, 1.0, 3)), wp.quat_identity())
                return builder.add_shape_box(body, xform=xform, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)

            for _ in range(int(rng.integers(0, 3))):
                shape(-1)
            for _ in range(int(rng.integers(2, 5))):
                body = builder.add_body(xform=wp.transform(wp.vec3(*rng.uniform(-1.0, 1.0, 3)), wp.quat_identity()))
                for _ in range(int(rng.integers(1, 3))):
                    shape(body)
            for _ in range(int(rng.integers(0, 3))):
                a, b = rng.choice(builder.shape_count, 2, replace=False)
                builder.add_shape_collision_filter_pair(int(a), int(b))
            model = builder.finalize(device="cpu")
            body = model.shape_body.numpy()
            shapes = np.flatnonzero(_colliding_shapes(model))
            every = [(int(i), int(j)) for i in shapes for j in shapes[shapes > i] if body[i] != body[j]]
            chosen = [p for p in every if rng.random() < 0.5]
            model.shape_contact_pairs = wp.array(
                np.asarray(chosen, np.int32).reshape(-1, 2), dtype=wp.vec2i, device="cpu"
            )
            elements = _contact_elements(model)
            enabled = set()
            for i, j in every:
                if elements.enabled[elements.shape[i], elements.shape[j]]:
                    enabled.add((i, j))
            enabled -= {tuple(map(int, p)) for p in elements.excluded}
            self.assertEqual(enabled, set(chosen), f"trial {trial}")
        builder = newton.ModelBuilder()
        body = builder.add_body()
        first = builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        second = builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize(device="cpu")
        model.shape_contact_pairs = wp.array([[first, second]], dtype=wp.vec2i, device="cpu")
        with self.assertRaisesRegex(NotImplementedError, f"shapes {first} and {second}, two shapes of one body"):
            _contact_elements(model)

    def test_filter_chains_take_one_element_per_group(self):
        """Take one contact element per collision group for chains whose neighbours do not collide.

        100 chains of 50 boxes, each on a body of its own, each chain in a collision group of its own, every box filtered
        against its neighbours: the shapes take one contact element per chain (the elements' tables hold about 100^2
        entries, where an element per filtered box took 5,002^2, 400 MB of tables on the device), and the 4,900 filter
        pairs are the excluded pairs.
        """
        from newton._src.solvers.uipc.contacts import _contact_elements  # noqa: PLC0415

        builder = newton.ModelBuilder()
        for chain in range(100):
            last = None
            cfg = newton.ModelBuilder.ShapeConfig(collision_group=chain + 1)
            for link in range(50):
                body = builder.add_body(xform=wp.transform(wp.vec3(float(chain), 0.25 * link, 0.0), wp.quat_identity()))
                box = builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
                if last is not None:
                    builder.add_shape_collision_filter_pair(last, box)
                last = box
        model = builder.finalize(device="cpu")
        elements = _contact_elements(model)
        self.assertEqual(elements.count, 101)
        self.assertEqual(len(elements.excluded), 4900)
        excluded = elements.excluded
        np.testing.assert_array_equal(excluded[:, 1] - excluded[:, 0], np.ones(4900))
        np.testing.assert_array_equal(np.unique(excluded[:, 0] // 50).size, 100)

    def test_contact_elements_with_kinematic_aims(self):
        """Drop pairs of two static or kinematic shapes from the contact elements under kinematic_motion="aim".

        With kinematic_motion="aim" (``aims``), on random models of static shapes, dynamic and kinematic bodies, the
        pairs the contact elements enable on different bodies are Model.shape_contact_pairs less the pairs of two shapes
        that are each static or kinematic.
        """
        from newton._src.solvers.uipc.contacts import _contact_elements  # noqa: PLC0415
        from newton._src.solvers.uipc.scene import _colliding_shapes  # noqa: PLC0415

        rng = np.random.default_rng(11)
        for trial in range(30):
            builder = newton.ModelBuilder()
            for _ in range(int(rng.integers(0, 3))):
                xform = wp.transform(wp.vec3(*rng.uniform(-1.0, 1.0, 3)), wp.quat_identity())
                builder.add_shape_box(-1, xform=xform, hx=0.1, hy=0.1, hz=0.1)
            for _ in range(int(rng.integers(1, 5))):
                kinematic = bool(rng.random() < 0.5)
                xform = wp.transform(wp.vec3(*rng.uniform(-1.0, 1.0, 3)), wp.quat_identity())
                body = builder.add_body(xform=xform, is_kinematic=kinematic)
                cfg = newton.ModelBuilder.ShapeConfig(collision_group=int(rng.choice([-1, 1, 2])))
                builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
            model = builder.finalize(device="cpu")
            elements = _contact_elements(model, aims=True)
            body = model.shape_body.numpy()
            immovable = (body < 0) | np.isin(
                body, np.flatnonzero(model.body_flags.numpy() & int(newton.BodyFlags.KINEMATIC))
            )
            shapes = np.flatnonzero(_colliding_shapes(model))
            enabled = set()
            for i in shapes:
                for j in shapes[shapes > i]:
                    if body[i] != body[j] and elements.enabled[elements.shape[i], elements.shape[j]]:
                        enabled.add((int(i), int(j)))
            enabled -= {tuple(map(int, p)) for p in elements.excluded}  # the pairs of parts that do not collide
            listed = model.shape_contact_pairs
            listed = set() if listed is None else {tuple(sorted(map(int, p))) for p in listed.numpy()}
            self.assertEqual(
                enabled, {p for p in listed if not (immovable[p[0]] and immovable[p[1]])}, f"trial {trial}"
            )

    def test_contact_elements_of_coupled_worlds(self):
        """Match the contact elements of models of global shapes and local worlds to Model.shape_contact_pairs.

        On random models of global shapes and two to four local worlds, some replicated with their filter pairs and some
        drawn on their own, the shape pairs that the contact elements enable on different bodies, in the same world or
        with a global shape (the subscenes), are exactly Model.shape_contact_pairs; replicated worlds add no contact
        element.
        """
        from newton._src.solvers.uipc.contacts import _contact_elements  # noqa: PLC0415
        from newton._src.solvers.uipc.scene import _colliding_shapes, _Worlds  # noqa: PLC0415

        rng = np.random.default_rng(11)

        def content(builder):
            """Bodies of random shapes and filter pairs among them."""
            first = builder.shape_count
            for _ in range(int(rng.integers(1, 4))):
                body = builder.add_body(xform=wp.transform(wp.vec3(*rng.uniform(-1.0, 1.0, 3)), wp.quat_identity()))
                for _ in range(int(rng.integers(1, 3))):
                    cfg = newton.ModelBuilder.ShapeConfig(
                        collision_group=int(rng.choice([-2, -1, 0, 1, 2])),
                        has_shape_collision=bool(rng.random() < 0.85),
                        mu=float(rng.choice([0.2, 0.5])),
                    )
                    xform = wp.transform(wp.vec3(*rng.uniform(-0.2, 0.2, 3)), wp.quat_identity())
                    builder.add_shape_box(body, xform=xform, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
            for _ in range(int(rng.integers(0, 3))):
                a, b = rng.choice(np.arange(first, builder.shape_count), 2)
                if a != b:
                    builder.add_shape_collision_filter_pair(int(a), int(b))

        for trial in range(30):
            builder = newton.ModelBuilder()
            for _ in range(int(rng.integers(1, 3))):
                cfg = newton.ModelBuilder.ShapeConfig(collision_group=int(rng.choice([-1, 1, 2])))
                g = builder.add_shape_box(
                    -1,
                    xform=wp.transform(wp.vec3(*rng.uniform(-1, 1, 3)), wp.quat_identity()),
                    hx=0.3,
                    hy=0.3,
                    hz=0.05,
                    cfg=cfg,
                )
            template = newton.ModelBuilder()
            content(template)
            copies = int(rng.integers(2, 4))
            builder.replicate(template, copies)
            for _ in range(int(rng.integers(0, 2))):
                builder.begin_world()
                content(builder)
                builder.end_world()
            if trial % 3 == 0:  # the last shape of every copy filtered against a global one
                shape_world = np.asarray(builder.shape_world)
                for k in range(copies):
                    builder.add_shape_collision_filter_pair(g, int(np.flatnonzero(shape_world == k)[-1]))
            model = builder.finalize(device="cpu")
            worlds = _Worlds.of(model)
            self.assertIsNotNone(worlds)
            elements = _contact_elements(model, worlds)
            body, world = model.shape_body.numpy(), model.shape_world.numpy()
            shapes = np.flatnonzero(_colliding_shapes(model))
            enabled = set()
            for i in shapes:
                for j in shapes[shapes > i]:
                    e, f = elements.shape[i], elements.shape[j]
                    together = world[i] == world[j] or world[i] == -1 or world[j] == -1
                    if body[i] != body[j] and together and elements.enabled[e, f]:
                        enabled.add((int(i), int(j)))
            enabled -= {tuple(map(int, p)) for p in elements.excluded}  # the pairs of parts that do not collide
            listed = model.shape_contact_pairs
            listed = set() if listed is None else {tuple(sorted(map(int, p))) for p in listed.numpy()}
            self.assertEqual(enabled, listed, f"trial {trial}")
            replicated = world[shapes] < copies  # the replicated worlds come first
            local = world[shapes] >= 0
            used = np.unique(elements.shape[shapes[local & replicated]])
            first = np.unique(elements.shape[shapes[world[shapes] == 0]])
            self.assertEqual(used.tolist(), first.tolist(), f"trial {trial}: the copies share the elements of world 0")

    def test_contact_elements_of_proxies(self):
        """Exclude a proxy's pairs with other proxies, static shapes and other entries' bodies from contact.

        In a view with proxies, as a coupled solver gives an entry, on random models of static shapes, dynamic and
        kinematic bodies, free particles and a cloth, the pairs the contact elements enable on different bodies are
        Model.shape_contact_pairs less those of a proxy shape with another proxy shape, a static shape or a shape on a
        body of inverse mass 0 (another entry's); a proxy particle meets the shapes a particle of its kind meets but
        those, the entry's own particles as a particle of its kind does, and no other proxy particle.
        """
        from newton._src.solvers.uipc.contacts import _contact_elements  # noqa: PLC0415
        from newton._src.solvers.uipc.scene import _colliding_shapes  # noqa: PLC0415
        from newton.solvers.experimental.coupled import ModelView  # noqa: PLC0415

        rng = np.random.default_rng(13)
        for trial in range(30):
            builder = newton.ModelBuilder()
            for _ in range(int(rng.integers(1, 3))):
                xform = wp.transform(wp.vec3(*rng.uniform(-1.0, 1.0, 3)), wp.quat_identity())
                builder.add_shape_box(-1, xform=xform, hx=0.1, hy=0.1, hz=0.1)
            bodies = []
            for _ in range(int(rng.integers(3, 7))):
                xform = wp.transform(wp.vec3(*rng.uniform(-1.0, 1.0, 3)), wp.quat_identity())
                body = builder.add_body(xform=xform, is_kinematic=bool(rng.random() < 0.2))
                cfg = newton.ModelBuilder.ShapeConfig(collision_group=int(rng.choice([-1, 1, 2])))
                builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
                bodies.append(body)
            for _ in range(3):
                builder.add_particle(wp.vec3(*rng.uniform(-1.0, 1.0, 3)), wp.vec3(0.0, 0.0, 0.0), 0.1, radius=0.02)
            _cloth(builder, 2, 0.1, 2.0)
            model = builder.finalize(device="cpu")
            view = ModelView(model, "entry")
            shuffled = rng.permutation(bodies)
            proxies, others = shuffled[: int(rng.integers(1, 3))], shuffled[3:4]
            view.mark_proxy_bodies(wp.array(proxies, dtype=int, device="cpu"))
            if len(others):
                view.disable_body_dynamics(wp.array(others, dtype=int, device="cpu"))
            proxy_particles = rng.choice(model.particle_count, 3, replace=False)
            view.mark_proxy_particles(wp.array(proxy_particles, dtype=int, device="cpu"))
            elements = _contact_elements(view)
            body = model.shape_body.numpy()
            role = np.where(body < 0, 2, 0)
            role[np.isin(body, others)] = 2
            role[np.isin(body, proxies)] = 1
            shapes = np.flatnonzero(_colliding_shapes(model))
            enabled = set()
            for i in shapes:
                for j in shapes[shapes > i]:
                    if body[i] != body[j] and elements.enabled[elements.shape[i], elements.shape[j]]:
                        enabled.add((int(i), int(j)))
            enabled -= {tuple(map(int, p)) for p in elements.excluded}  # the pairs of parts that do not collide
            listed = {tuple(sorted(map(int, p))) for p in model.shape_contact_pairs.numpy()}
            kept = {p for p in listed if not (1 in (role[p[0]], role[p[1]]) and min(role[p[0]], role[p[1]]) >= 1)}
            self.assertEqual(enabled, kept, f"trial {trial}")
            proxy = np.zeros(model.particle_count, bool)
            proxy[proxy_particles] = True
            own = elements.particle[~proxy]
            for p in proxy_particles:
                e = elements.particle[p]
                kind = 2 if elements.on_mesh[p] else 1  # the element of a particle of its kind: Q_surf or Q_free
                same = np.flatnonzero((elements.on_mesh == elements.on_mesh[p]) & ~proxy)
                self.assertEqual(e, elements.enabled.shape[0] - 3 + kind, f"trial {trial}")
                for i in shapes:
                    meets = (
                        bool(model.shape_flags.numpy()[i] & int(newton.ShapeFlags.COLLIDE_PARTICLES)) and role[i] == 0
                    )
                    self.assertEqual(bool(elements.enabled[e, elements.shape[i]]), meets, f"trial {trial}")
                for q in own:  # the entry's own particles as a particle of its kind meets them
                    if len(same):
                        self.assertEqual(elements.enabled[e, q], elements.enabled[elements.particle[same[0]], q])
                self.assertFalse(elements.enabled[e, elements.particle[proxy]].any(), f"trial {trial}")


devices = get_cuda_test_devices()
for name, func in (
    ("test_rejects_springs_without_a_libuipc_form", test_rejects_springs_without_a_libuipc_form),
    ("test_rejects_attachment_damping", test_rejects_attachment_damping),
    ("test_rejects_mimic_constraints", test_rejects_mimic_constraints),
    ("test_equality_rows_checked_again_and_mimic_set_later", test_equality_rows_checked_again_and_mimic_set_later),
    ("test_equality_rows_held_by_loop_joints", test_equality_rows_held_by_loop_joints),
    ("test_takes_tendons", test_takes_tendons),
    ("test_rejects_muscles", test_rejects_muscles),
    ("test_rejects_unsupported_joints", test_rejects_unsupported_joints),
    ("test_refuses_the_input_checked_first", test_refuses_the_input_checked_first),
    ("test_rejects_body_variants", test_rejects_body_variants),
    ("test_rejects_invalid_arguments", test_rejects_invalid_arguments),
    ("test_rejects_arguments_the_options_do_not_read", test_rejects_arguments_the_options_do_not_read),
    ("test_rejects_gradients", test_rejects_gradients),
    ("test_velocity_limits_draw_no_warning", test_velocity_limits_draw_no_warning),
    ("test_crossing_start_is_moved_apart", test_crossing_start_is_moved_apart),
    ("test_start_in_contact_is_moved_apart", test_start_in_contact_is_moved_apart),
    (
        "test_start_of_posed_bodies_is_checked_on_the_first_step",
        test_start_of_posed_bodies_is_checked_on_the_first_step,
    ),
    (
        "test_captured_first_step_checks_posed_bodies_on_the_device",
        test_captured_first_step_checks_posed_bodies_on_the_device,
    ),
    ("test_state_written_between_steps_is_checked", test_state_written_between_steps_is_checked),
    ("test_written_state_is_checked_without_a_sweep", test_written_state_is_checked_without_a_sweep),
    ("test_written_state_fails_its_world_alone", test_written_state_fails_its_world_alone),
    ("test_kinematic_placements_are_checked", test_kinematic_placements_are_checked),
    ("test_external_forces_match_closed_form", test_external_forces_match_closed_form),
    ("test_free_joint_force_pushes_the_parent", test_free_joint_force_pushes_the_parent),
):
    add_function_test(TestSolverUIPCInputs, name, func, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
