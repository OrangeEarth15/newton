# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The paths of SolverUIPC's ``notify_model_changed`` that build the solve again, and those that check the model
again: after the change the next steps equal those of a new solver on the changed model, from the same state, and
leave those of the unchanged one (or the refusal is raised)."""

import itertools
import re
import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton.tests.uipc._fixtures import _box_body, _model_of, _with_attachment, _with_revolute, _with_spring
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, requires

# converged steps, so that two solves of one step agree to rounding
_OPTIONS = {"newton_velocity_tolerance": 1.0e-5, "pcg_tolerance": 1.0e-12, "newton_semi_implicit": False}
_DT = 0.01


def _clone(model, state):
    """A new state of ``model`` holding the particles', bodies' and joints' state of ``state``."""
    out = model.state()
    for name in ("particle_q", "particle_qd", "body_q", "body_qd", "joint_q", "joint_qd"):
        a = getattr(state, name, None)
        if a is not None and a.shape[0]:
            getattr(out, name).assign(a)
    return out


def _run(model, solver, state, steps):
    """``steps`` steps from a copy of ``state``: the particles' and bodies' positions after each (one array per step,
    particles then bodies, positions and quaternions), and the last state."""
    s0, s1 = _clone(model, state), model.state()
    out = []
    for _ in range(steps):
        solver.step(s0, s1, None, None, _DT)
        s0, s1 = s1, s0
        out.append(np.concatenate([a.numpy().reshape(-1) for a in (s0.particle_q, s0.body_q) if a is not None]))
    return np.array(out, np.float64), s0


def _check_rebuilds(test, build, change, flags, before=2, after=13, atol=1.0e-6, moved=1.0e-4, options=_OPTIONS):
    """For each ``change`` (name: function of the model, changing it in place): a solver steps ``before`` steps, the
    model changes, ``notify_model_changed(flags[name])`` builds the solve again, and the solver's next ``after`` steps
    equal those of a new solver on the changed model from the same state, within ``atol``, where they leave the
    steps of the unchanged model by more than ``moved``."""
    model = build()
    unchanged, _ = _run(
        model,
        newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**options)),
        model.state(),
        before + after,
    )
    for name, apply in change.items():
        with test.subTest(change=name):
            model = build()
            solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**options))
            head, state = _run(model, solver, model.state(), before)
            np.testing.assert_allclose(head, unchanged[:before], rtol=0.0, atol=atol)
            engine = solver._engine
            apply(model)
            solver.notify_model_changed(flags[name])
            test.assertIsNot(solver._engine, engine)
            notified, _ = _run(model, solver, state, after)
            fresh, _ = _run(
                model, newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**options)), state, after
            )
            np.testing.assert_allclose(notified, fresh, rtol=0.0, atol=atol)
            test.assertGreater(np.abs(fresh - unchanged[before:]).max(), moved)


def _set(array_name, index, value, column=None):
    """A change of the model: ``getattr(model, array_name)[index] = value`` (of ``column``), in place."""

    def apply(model):
        array = getattr(model, array_name)
        values = array.numpy().copy()
        if column is None:
            values[index] = value
        else:
            values[index, column] = value
        array.assign(values)

    return apply


def _mu(shape, value):
    """A new friction coefficient of ``shape``, static and dynamic alike, as Newton's ShapeConfig sets them."""

    def apply(model):
        for name in ("shape_material_mu", "shape_material_mu_static"):
            _set(name, shape, value)(model)

    return apply


def _sliding_box(device):
    """A box (shape 1) 2 cm above a static box (shape 0, its top at z = 0.1), moving along x at 0.5 m/s: it lands
    after about six steps of 0.01 s and slides to rest by friction. It is off the static box's centre and turned by
    0.1 rad about z, so that none of its corners lies on the diagonal of the face it lands on, where rounding would
    decide between point-triangle and point-edge terms (see test_coupled_worlds_with_attachments)."""
    builder = newton.ModelBuilder()
    builder.add_shape_box(-1, xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()), hx=0.3, hy=0.3, hz=0.05)
    _box_body(
        builder, (0.013, 0.031, 0.17), (0.05, 0.05, 0.05), rot=wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.1)
    )
    model = builder.finalize(device=device)
    model.body_qd.assign(np.array([[0.5, 0.0, 0.0, 0.0, 0.0, 0.0]], np.float32))
    return model


def test_notify_rebuilds_for_new_shapes(test, device):
    """Rebuild the solve when SHAPE_PROPERTIES or SHAPE_TYPE_AND_SOURCE report changed shapes.

    SHAPE_PROPERTIES with a new shape transform (the static box 5 mm lower), scale (the sliding box 5 mm thinner),
    friction coefficient (the sliding box's 0.1, the pair's mean 0.55 instead of 1) or margin (the static box's 3 mm),
    and SHAPE_TYPE_AND_SOURCE with a new type (the sliding box a sphere of its half width), build the solve
    again after two steps: the box lands and slides as a new solver on the changed model has it. SHAPE_PROPERTIES with
    nothing changed keeps the solve.
    """
    model = _sliding_box(device)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**_OPTIONS))
    engine = solver._engine
    solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
    test.assertIs(solver._engine, engine)

    def sphere(model):
        _set("shape_type", 1, int(newton.GeoType.SPHERE))(model)

    shape, source = newton.ModelFlags.SHAPE_PROPERTIES, newton.ModelFlags.SHAPE_TYPE_AND_SOURCE
    _check_rebuilds(
        test,
        lambda: _sliding_box(device),
        {
            "shape_transform": _set("shape_transform", 0, 0.045, column=2),
            "shape_scale": _set("shape_scale", 1, 0.045, column=2),
            "shape_material_mu": _mu(1, 0.1),
            "shape_margin": _set("shape_margin", 0, 0.003),
            "shape_type": sphere,
        },
        {"shape_transform": shape, "shape_scale": shape, "shape_material_mu": shape, "shape_margin": shape,
         "shape_type": source},
    )  # fmt: skip


def test_notify_rebuilds_for_new_collision_settings(test, device):
    """Rebuild the solve when the shapes' collide flags or collision groups change, and warn of new unread coefficients.

    Newton has no notification flag for the shapes' collide flags and collision groups, so every notification compares
    them. The sliding box of _sliding_box with COLLIDE_SHAPES cleared, or put in collision group 0, after two steps
    falls through the static box instead of landing on it, as a new solver on the changed model has it. Newton lists
    the shape pairs when the model is finalized and not again (its explicit broad phase reads the list), so the change
    assigns the model the pairs it gives, none, as the solver requires. A restitution set since the solver was built
    draws one NewtonWarning at the SHAPE_PROPERTIES notification that reports it, and none at the next.
    """
    flags = int(newton.ShapeFlags.COLLIDE_SHAPES)
    model = _sliding_box(device)
    no_collision = model.shape_flags.numpy()[1] & ~flags

    def without_pairs(change):
        def apply(model):
            change(model)
            model.shape_contact_pairs = wp.zeros(0, dtype=wp.vec2i, device=model.device)

        return apply

    _check_rebuilds(
        test,
        lambda: _sliding_box(device),
        {
            "shape_flags": without_pairs(_set("shape_flags", 1, no_collision)),
            "shape_collision_group": without_pairs(_set("shape_collision_group", 1, 0)),
        },
        {
            "shape_flags": newton.ModelFlags.SHAPE_PROPERTIES,
            "shape_collision_group": newton.ModelFlags.MODEL_PROPERTIES,
        },
        moved=0.01,
    )
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**_OPTIONS))
    _set("shape_material_restitution", 1, 0.5)(model)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
    messages = [str(w.message) for w in caught if issubclass(w.category, newton.NewtonWarning)]
    test.assertEqual(len(messages), 1, messages)
    test.assertIn("SolverUIPC does not read shape_material_restitution 0.5 of shape 1", messages[0])


def test_notify_rebuilds_for_shape_material_mu_static(test, device):
    """Rebuild the solve when SHAPE_PROPERTIES reports a new shape_material_mu_static alone.

    A box with kinetic friction 0.4 and static friction 0.4 settles on a ground plane of the same friction, then
    gravity tilts to a slope of 0.5 (steeper than 0.4, below 0.6). Raising shape_material_mu_static to 0.6 in place
    (leaving shape_material_mu at 0.4) and notifying SHAPE_PROPERTIES builds the solve again: the box holds on the
    slope as a fresh solver on the changed model does, leaving the unchanged sliding box by more than 1 cm.
    """
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.4, mu_static=0.4)

    def build_slope():
        builder = newton.ModelBuilder()
        builder.add_ground_plane(cfg=cfg)
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1 + 0.0111), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
        return builder.finalize(device=device)

    options = {**_OPTIONS, "contact_friction_epsilon": 1.0e-3}
    th = np.arctan(0.5)
    tilted = (float(9.81 * np.sin(th)), 0.0, float(-9.81 * np.cos(th)))

    def settle(model):
        solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**options))
        _, state = _run(model, solver, model.state(), 20)
        model.set_gravity(tilted)
        solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)
        return solver, state

    unchanged_model = build_slope()
    unchanged_solver, settled_state = settle(unchanged_model)
    unchanged, _ = _run(unchanged_model, unchanged_solver, settled_state, 40)

    model = build_slope()
    solver, state = settle(model)
    engine = solver._engine
    _set("shape_material_mu_static", 0, 0.6)(model)
    _set("shape_material_mu_static", 1, 0.6)(model)
    solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
    test.assertIsNot(solver._engine, engine)
    notified, _ = _run(model, solver, state, 40)
    fresh, _ = _run(model, newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**options)), state, 40)
    np.testing.assert_allclose(notified, fresh, rtol=0.0, atol=1.0e-6)
    test.assertGreater(np.abs(fresh - unchanged).max(), 1.0e-2)


def test_notify_rebuilds_for_shape_contact_pairs(test, device):
    """Rebuild the solve when Model.shape_contact_pairs changes without changing shape flags or groups.

    Clearing model.shape_contact_pairs on _sliding_box after two steps (leaving shape_flags, shape_collision_group and
    shape_collision_filter_pairs untouched) and calling notify_model_changed(SHAPE_PROPERTIES) rebuilds the solve so
    the box falls through the static box, matching a fresh solver on the changed model.
    """

    def clear_pairs(model):
        model.shape_contact_pairs = wp.zeros(0, dtype=wp.vec2i, device=model.device)

    _check_rebuilds(
        test,
        lambda: _sliding_box(device),
        {"shape_contact_pairs": clear_pairs},
        {"shape_contact_pairs": newton.ModelFlags.SHAPE_PROPERTIES},
        moved=0.01,
    )


def _particle_scene(device):
    """Free particles of radius 1 cm, 2 cm above what they land on, moving along x at 0.5 m/s: one over the ground,
    one over a kinematic particle of radius 0.2 m (particle contact, friction particle_mu); and two particles 10 cm
    apart on a spring, closing at 0.2 m/s."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    builder.add_particle(wp.vec3(0.0, 0.0, 0.03), wp.vec3(0.5, 0.0, 0.0), 0.01, radius=0.01)
    builder.add_particle(wp.vec3(1.0, 0.0, 0.5), wp.vec3(0.0, 0.0, 0.0), 0.0, radius=0.2)
    builder.add_particle(wp.vec3(1.0, 0.0, 0.73), wp.vec3(0.5, 0.0, 0.0), 0.01, radius=0.01)
    a = builder.add_particle(wp.vec3(2.0, 0.0, 1.0), wp.vec3(0.1, 0.0, 0.0), 0.01, radius=0.01)
    b = builder.add_particle(wp.vec3(2.1, 0.0, 1.0), wp.vec3(-0.1, 0.0, 0.0), 0.01, radius=0.01)
    builder.add_spring(a, b, 1.0, 0.0, 0)
    model = builder.finalize(device=device)
    model.soft_contact_mu = 0.5
    model.particle_mu = 0.5
    return model


def test_notify_rebuilds_for_new_particles_and_springs(test, device):
    """Rebuild the solve when MODEL_PROPERTIES reports new contact, particle or spring coefficients.

    MODEL_PROPERTIES with a new soft_contact_mu (0.1), particle_mu (0.1), particle radius (1.5 cm), spring rest length
    (12 cm), spring stiffness (4 N/m) or spring damping (0.5 N s/m) builds the solve again after two steps: the
    particles land, slide and oscillate as a new solver on the changed model has them. A spring given a negative damping
    in place is refused at the notification, as at construction.
    """

    def setter(name, value):
        def apply(model):
            setattr(model, name, value)

        return apply

    flags = dict.fromkeys(
        (
            "soft_contact_mu",
            "particle_mu",
            "particle_radius",
            "spring_rest_length",
            "spring_stiffness",
            "spring_damping",
        ),
        newton.ModelFlags.MODEL_PROPERTIES,
    )
    _check_rebuilds(
        test,
        lambda: _particle_scene(device),
        {
            "soft_contact_mu": setter("soft_contact_mu", 0.1),
            "particle_mu": setter("particle_mu", 0.1),
            "particle_radius": _set("particle_radius", 0, 0.015),
            "spring_rest_length": _set("spring_rest_length", 0, 0.12),
            "spring_stiffness": _set("spring_stiffness", 0, 4.0),
            "spring_damping": _set("spring_damping", 0, 0.5),
        },
        flags,
    )
    model = _particle_scene(device)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**_OPTIONS))
    _set("spring_damping", 0, -0.5)(model)
    with test.assertRaisesRegex(NotImplementedError, "spring 0 has spring_damping -0.5; make it 0 or positive"):
        solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)


def _pendulum(device):
    """A sphere of radius 5 cm hanging 0.3 m from a revolute joint about y at (0, 0, 1), released level, and a
    sphere on a distance joint 0.3 m from the world at (1, 0, 1) whose distance is not bounded (bounds -1): it falls."""
    builder = newton.ModelBuilder()
    link = builder.add_link(xform=wp.transform(wp.vec3(0.3, 0.0, 1.0), wp.quat_identity()))
    builder.add_shape_sphere(link, radius=0.05)
    hinge = builder.add_joint_revolute(
        -1, link, axis=wp.vec3(0.0, 1.0, 0.0), parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.3, 0.0, 0.0), wp.quat_identity()),
    )  # fmt: skip
    builder.add_articulation([hinge])
    bob = builder.add_link(xform=wp.transform(wp.vec3(1.3, 0.0, 1.0), wp.quat_identity()))
    builder.add_shape_sphere(bob, radius=0.05)
    rope = builder.add_joint_distance(
        -1, bob, parent_xform=wp.transform(wp.vec3(1.0, 0.0, 1.0), wp.quat_identity()), min_distance=-1.0,
        max_distance=-1.0,
    )  # fmt: skip
    builder.add_articulation([rope])
    return builder.finalize(device=device)


def test_notify_rebuilds_for_new_joints(test, device):
    """Rebuild the solve when a joint's frame or a distance joint's bounds change.

    JOINT_PROPERTIES with a new joint frame (the hinge's pivot 2 mm higher) builds the solve again after two steps, and
    so does a JOINT_DOF_PROPERTIES that gives the free-falling distance joint one length, 0.3 m (its two bounds equal):
    from then on it holds its sphere as a pendulum. In both the next steps equal those of a new solver on the changed
    model. JOINT_PROPERTIES with nothing changed keeps the solve.
    """
    model = _pendulum(device)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**_OPTIONS))
    engine = solver._engine
    solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES | newton.ModelFlags.JOINT_DOF_PROPERTIES)
    test.assertIs(solver._engine, engine)

    def pivot(model):
        X_p = model.joint_X_p.numpy().copy()
        X_p[0, 2] += 0.002
        model.joint_X_p.assign(X_p)

    def length(model):
        dof = int(model.joint_qd_start.numpy()[1])
        for name in ("joint_limit_lower", "joint_limit_upper"):
            _set(name, dof, 0.3)(model)

    _check_rebuilds(
        test,
        lambda: _pendulum(device),
        {"joint_X_p": pivot, "distance": length},
        {"joint_X_p": newton.ModelFlags.JOINT_PROPERTIES, "distance": newton.ModelFlags.JOINT_DOF_PROPERTIES},
    )


def test_notify_checks_the_joints_again(test, device):
    """Check the joints again against SolverUIPC's refusals at each notification of their degrees of freedom.

    Each of the four flags of the joints' degrees of freedom (JOINT_DOF_PROPERTIES, JOINT_DOF_FORCE_PROPERTIES,
    JOINT_DOF_INERTIAL_PROPERTIES, JOINT_REFERENCE_POSE_PROPERTIES) checks the joints again against what SolverUIPC
    rejects: a negative armature given to the hinge in place is refused by name, and once it is 0 again the same
    notification is taken and keeps the solve. The other flags do not check the joints.
    """
    model = _pendulum(device)
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**_OPTIONS))
    engine = solver._engine
    armature = _set("joint_armature", 0, -0.5)
    for flag in (
        newton.ModelFlags.JOINT_DOF_PROPERTIES,
        newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES,
        newton.ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES,
        newton.ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES,
    ):
        with test.subTest(flag=flag.name):
            armature(model)
            with test.assertRaisesRegex(NotImplementedError, "DOF 0 of the REVOLUTE joint 0 has joint_armature -0.5"):
                solver.notify_model_changed(flag)
            _set("joint_armature", 0, 0.0)(model)
            solver.notify_model_changed(flag)
            test.assertIs(solver._engine, engine)
    armature(model)
    solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES | newton.ModelFlags.SHAPE_PROPERTIES)


def test_notify_checks_constraints_attachments_and_springs_again(test, device):
    """Refuse at notify_model_changed the constraint, attachment and spring values that SolverUIPC refuses when built.

    CONSTRAINT_PROPERTIES checks the mimic constraints, then the attachments' damping before their stiffness;
    JOINT_DOF_PROPERTIES checks the joints' degrees of freedom; MODEL_PROPERTIES with a new spring damping builds the
    solve again, which refuses a negative one. Each refusal names the item, and a notification after the values are
    valid again is taken."""
    flags = newton.ModelFlags
    model = _model_of(
        device, _with_revolute(), _with_revolute(), _with_attachment(), _with_attachment(), _with_spring()
    )
    solver = newton.solvers.SolverUIPC(model)

    def refused(flag, message):
        with test.assertRaisesRegex(NotImplementedError, f"^{re.escape(message)}$"):
            solver.notify_model_changed(flag)

    mimic = model.joint_mimic_joint.numpy()  # the two hinges, and the free joints of the attachments' bodies
    mimic[2] = 0
    model.joint_mimic_joint.assign(mimic)
    refused(
        flags.CONSTRAINT_PROPERTIES,
        "SolverUIPC: the follower of the mimic joint 2 is the FREE joint 2, which has no coordinates SolverUIPC holds; "
        "mimic revolute, prismatic and D6 joints of an axis.",
    )
    mimic[2] = -1
    model.joint_mimic_joint.assign(mimic)
    model.attachment_particle_body_stiffness.assign(np.array([-1.0, 1.0e4], np.float32))
    model.attachment_particle_body_damping.assign(np.array([0.0, -2.0], np.float32))
    refused(
        flags.CONSTRAINT_PROPERTIES, "SolverUIPC: particle-body attachment 1 has damping -2.0; make it 0 or positive."
    )
    model.attachment_particle_body_damping.assign(np.array([0.0, 0.0], np.float32))
    refused(
        flags.CONSTRAINT_PROPERTIES,
        "SolverUIPC: particle-body attachment 0 has stiffness -1.0; make it 0 or positive, or infinite for a hard "
        "attachment.",
    )
    model.attachment_particle_body_stiffness.assign(np.array([1.0e4, 1.0e4], np.float32))
    solver.notify_model_changed(flags.CONSTRAINT_PROPERTIES)
    velocity = model.joint_velocity_limit.numpy()
    velocity[5] = -1.0  # the fourth degree of freedom of the free joint 2
    model.joint_velocity_limit.assign(velocity)
    refused(
        flags.JOINT_DOF_PROPERTIES,
        "SolverUIPC: DOF 5 of the FREE joint 2 has joint_velocity_limit -1.0; make it positive, or 1e+06, Newton's "
        "default, for none. It bounds the speed of the degree of freedom.",
    )
    velocity[5] = 1.0e6
    model.joint_velocity_limit.assign(velocity)
    solver.notify_model_changed(flags.JOINT_DOF_PROPERTIES)
    model.spring_damping.assign(np.array([-0.5], np.float32))
    engine = solver._engine
    refused(flags.MODEL_PROPERTIES, "SolverUIPC: spring 0 has spring_damping -0.5; make it 0 or positive.")
    test.assertIs(solver._engine, engine)  # the refused build keeps the solve


def _falling_box(device):
    """A free box 0.3 m above the ground, falling."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    _box_body(builder, (0.0, 0.0, 0.35), (0.05, 0.05, 0.05))
    return builder.finalize(device=device)


def test_notify_rebuilds_for_another_kinematic_set(test, device):
    """Rebuild the solve when BODY_PROPERTIES makes a body kinematic or dynamic in place.

    BODY_PROPERTIES with new body flags builds the solve again: a falling box made KINEMATIC in place after three steps
    keeps the pose that state_in gives it (kinematic_motion="jump"), and made DYNAMIC again three steps later falls on.
    Each time the next steps equal those of a new solver on the changed model from the same state.
    """
    model = _falling_box(device)
    options = {**_OPTIONS, "kinematic_motion": "jump"}
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**options))
    state = model.state()
    path, state = _run(model, solver, state, 3)
    for flags, steps in ((newton.BodyFlags.KINEMATIC, 3), (newton.BodyFlags.DYNAMIC, 4)):
        with test.subTest(flags=flags.name):
            engine = solver._engine
            model.body_flags.assign(np.array([int(flags)], np.int32))
            solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
            test.assertIsNot(solver._engine, engine)
            notified, after = _run(model, solver, state, steps)
            fresh, _ = _run(
                model, newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**options)), state, steps
            )
            np.testing.assert_allclose(notified, fresh, rtol=0.0, atol=1.0e-6)
            z = notified[:, 2]
            if flags == newton.BodyFlags.KINEMATIC:  # held where state_in puts it
                np.testing.assert_allclose(z, np.full(steps, path[-1][2]), rtol=0.0, atol=1.0e-7)
            else:  # falling on, faster at every step
                test.assertTrue(np.all(np.diff(np.concatenate([[path[-1][2]], z]), 2) < 0.0))
            path, state = notified, after


def _lift(device):
    """A kinematic sphere of 1 kg rising at 0.2 m/s, and a free sphere of 1 kg hanging 0.3 m under it on a ball joint,
    whose weight loads the kinematic one."""
    builder = newton.ModelBuilder()
    lift = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()), is_kinematic=True, mass=1.0,
        inertia=wp.mat33(np.eye(3) * 1.0e-2),
    )  # fmt: skip
    builder.add_shape_sphere(lift, radius=0.05, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
    load = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.7), wp.quat_identity()), mass=1.0,
                            inertia=wp.mat33(np.eye(3) * 1.0e-3))  # fmt: skip
    builder.add_shape_sphere(load, radius=0.05, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
    joints = [
        builder.add_joint_free(lift),
        builder.add_joint_ball(lift, load, parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.3), wp.quat_identity())),
    ]
    builder.add_articulation(joints)
    model = builder.finalize(device=device)
    model.body_qd.assign(np.array([[0.0, 0.0, 0.2, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], np.float32))
    return model


def test_notify_takes_new_masses_of_aims_in_place(test, device):
    """Take new masses of an aimed kinematic body and of the body that loads it in place.

    With kinematic_motion="aim" a kinematic body is pulled toward its aim with the mass m_a of its aim: the larger of its
    own mass and the mass of the unknowns that can load it, here the sphere hanging from it. The rising sphere made ten
    times heavier, or the hanging sphere made ten times heavier, in place (BODY_INERTIAL_PROPERTIES), gives the aim
    10 kg without building the solve again; the rising sphere made ten times lighter keeps the aim's 1 kg, the hanging
    sphere's mass. In each case the rising sphere then lags its aim by the weight W of the hanging sphere as the new aim
    mass predicts, W dt^2 / ((1 + eta) m_a), to 10%: 9.7e-7 m, 9.7e-6 m and 9.7e-6 m; also after the engine is built
    again with longer contact lists, as an overflowing step builds it.
    """
    options = {**_OPTIONS, "kinematic_motion": "aim"}

    def scaled(body, factor):
        def apply(model):
            for name, f in (("body_mass", factor), ("body_inertia", factor), ("body_inv_mass", 1.0 / factor),
                            ("body_inv_inertia", 1.0 / factor)):  # fmt: skip
                values = getattr(model, name).numpy().copy()
                values[body] *= f
                getattr(model, name).assign(values)

        return apply

    for (label, apply, aim_mass), regrown in itertools.product(
        (
            ("heavier lift", scaled(0, 10.0), 10.0),
            ("heavier load", scaled(1, 10.0), 10.0),
            ("lighter lift", scaled(0, 0.1), 1.0),
        ),
        (False, True),
    ):
        with test.subTest(change=label, regrown=regrown):
            model = _lift(device)
            solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**options))
            np.testing.assert_array_equal(solver._parts.aim_bodies, [0])
            test.assertAlmostEqual(float(solver._dyadic[0][0]), 1.0, places=6)  # the aim's mass, as the solve holds it
            _, state = _run(model, solver, model.state(), 2)
            engine = solver._engine
            apply(model)
            solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
            test.assertIs(solver._engine, engine)
            test.assertAlmostEqual(float(solver._dyadic[0][0]), aim_mass, places=5)
            if regrown:  # growing the contact lists in place keeps them
                solver._regrow()
                test.assertIs(solver._engine, engine)
            s0, s1 = state, model.state()
            for _ in range(30):
                solver.step(s0, s1, None, None, _DT)
                s0, s1 = s1, s0
            base = solver._scene.layout().body_base[0]
            lag = float(solver._aim_group.q_aim.numpy()[0, 2] - solver._engine.positions()[base, 2])
            weight = float(model.body_mass.numpy()[1]) * 9.81
            test.assertAlmostEqual(lag / (weight * _DT * _DT / (101.0 * aim_mass)), 1.0, delta=0.1)


def test_failed_notification_keeps_the_solve(test, device):
    """Keep the solve, and step on with it, when a notification raises while it builds the solve again.

    With kinematic_motion="aim" the rising sphere of the lift moves toward its aims with its mass and inertia. Given an
    inertia of 0 in place, BODY_INERTIAL_PROPERTIES, which takes new masses of the aims in place, refuses an aimed body
    without a positive-definite inertia (ValueError), as building the solve does. The solver keeps the solve it had:
    its next steps write state_out and equal those of a solver on the unchanged model, to 1e-6, and once the inertia
    is back the same notification is taken in place, without building the solve again.
    """
    options = {**_OPTIONS, "kinematic_motion": "aim"}
    model = _lift(device)
    unchanged, _ = _run(
        model, newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**options)), model.state(), 8
    )
    solver = newton.solvers.SolverUIPC(model, newton.solvers.SolverUIPC.Config(**options))
    head, state = _run(model, solver, model.state(), 3)
    engine = solver._engine
    inertia = model.body_inertia.numpy().copy()
    singular = inertia.copy()
    singular[0] = 0.0
    model.body_inertia.assign(singular)
    with test.assertRaisesRegex(ValueError, "positive-definite inertia for the kinematic body 0"):
        solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
    test.assertIs(solver._engine, engine)
    tail, _ = _run(model, solver, state, 5)
    np.testing.assert_allclose(np.concatenate([head, tail]), unchanged, rtol=0.0, atol=1.0e-6)
    model.body_inertia.assign(inertia)
    solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
    test.assertIs(solver._engine, engine)


devices = get_cuda_test_devices()


@requires("uipc_warp")
class TestSolverUIPCNotify(unittest.TestCase):
    pass


for name, func in (
    ("test_notify_rebuilds_for_new_shapes", test_notify_rebuilds_for_new_shapes),
    ("test_notify_rebuilds_for_new_collision_settings", test_notify_rebuilds_for_new_collision_settings),
    ("test_notify_rebuilds_for_shape_material_mu_static", test_notify_rebuilds_for_shape_material_mu_static),
    ("test_notify_rebuilds_for_shape_contact_pairs", test_notify_rebuilds_for_shape_contact_pairs),
    ("test_notify_rebuilds_for_new_particles_and_springs", test_notify_rebuilds_for_new_particles_and_springs),
    ("test_notify_rebuilds_for_new_joints", test_notify_rebuilds_for_new_joints),
    ("test_notify_checks_the_joints_again", test_notify_checks_the_joints_again),
    (
        "test_notify_checks_constraints_attachments_and_springs_again",
        test_notify_checks_constraints_attachments_and_springs_again,
    ),
    ("test_notify_rebuilds_for_another_kinematic_set", test_notify_rebuilds_for_another_kinematic_set),
    ("test_notify_takes_new_masses_of_aims_in_place", test_notify_takes_new_masses_of_aims_in_place),
    ("test_failed_notification_keeps_the_solve", test_failed_notification_keeps_the_solve),
):
    add_function_test(TestSolverUIPCNotify, name, func, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
