# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Model validation and transactional ``notify_model_changed`` dispatch for :class:`SolverUIPC`."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import numpy as np

from newton import JointType, Model, ModelFlags

from ..mujoco.enums import EqType
from ..mujoco.equality import MjcEqualityTargetKind
from . import features
from .joints import (
    _armature_refusal,
    _check_joints,
    _distance_penalties,
    _joint_inputs_now,
    _JointOptions,
    _map_joints,
    _masses_changed,
    _refuse,
)
from .scene import (
    _aim_reference_masses,
    _aiming_bodies,
    _attachment_penalties,
    _body_mass_moments,
    _check_aim_inertias,
    _check_attachments,
    _check_springs,
    _default_kinematic_motion,
    _element_inputs_now,
    _engine_dyadic,
    _scene_inputs_now,
    _update_turn_stiffness_masses,
    _vertex_gravity,
    _with_aim_masses,
    _world_gravity,
)

if TYPE_CHECKING:
    from .solver_uipc import SolverUIPC


def _unprojected_equality_rows(model: Model) -> np.ndarray:
    """The enabled rows of ``model.mujoco``'s equality constraints that SolverUIPC does not hold. Newton's importers
    turn a CONNECT row into a BALL joint and a WELD row into a FIXED joint (a BALL joint when its torquescale is 0),
    outside every articulation and between the row's two bodies (or its body and the world), keep the row and link it to
    the joint (``equality_constraint_target_kind`` JOINT and ``equality_constraint_target``); SolverUIPC simulates the
    joint as every other and takes the row as held by it, by SolverSteel's rule. A CONNECT or WELD row linked to no
    joint is held by its own joint (``features.equality.held_rows``), and a JOINT row that repeats the mimic row the
    importers made of it by that mimic relation (``features.joint_terms.held_equality_rows``). A row linked to a joint
    that does not hold it, another JOINT row (a polynomial of higher order, other coefficients), a TENDON row and a row
    of another kind are not held."""
    mujoco = getattr(model, "mujoco", None)
    count = int(getattr(mujoco, "equality_constraint_count", 0) or 0) if mujoco is not None else 0
    if count == 0:
        return np.zeros(0, np.int64)

    def field(name: str, missing) -> np.ndarray:
        values = getattr(mujoco, f"equality_constraint_{name}", None)
        return np.full(count, missing) if values is None else values.numpy()

    enabled = field("enabled", True).astype(bool)
    target_kind, target = field("target_kind", 0), field("target", -1)
    linked = np.flatnonzero(
        enabled & (target_kind == int(MjcEqualityTargetKind.JOINT)) & (target >= 0) & (target < model.joint_count)
    )
    projected = np.zeros(count, bool)
    if len(linked):
        eq_type, torquescale = field("type", -1), field("torquescale", 1.0)
        body1, body2 = field("body1", -2), field("body2", -2)
        joint_type, parent, child = (a.numpy() for a in (model.joint_type, model.joint_parent, model.joint_child))
        articulation = model.joint_articulation.numpy()
        for row in linked:
            j = int(target[row])
            expected = {int(EqType.CONNECT): JointType.BALL, int(EqType.WELD): JointType.FIXED}.get(int(eq_type[row]))
            if expected == JointType.FIXED and float(torquescale[row]) == 0.0:
                expected = JointType.BALL  # a weld without its rotation, as the importers turn it
            projected[row] = (
                expected is not None
                and int(joint_type[j]) == int(expected)
                and articulation[j] < 0
                and child[j] >= 0
                and {int(parent[j]), int(child[j])} == {int(body1[row]), int(body2[row])}
            )
    projected |= features.joint_terms.held_equality_rows(model)  # JOINT rows that repeat a mimic relation
    projected |= features.equality.held_rows(model)  # CONNECT and WELD rows linked to no joint
    return np.flatnonzero(enabled & ~projected)


def _check_constraints(model: Model, options: features.FeatureOptions) -> None:
    """What the feature modules refuse of the constraints (``features.check`` at ``"constraints"``: mimic
    constraints), and ``NotImplementedError`` for an enabled equality row that SolverUIPC does not hold
    (``_unprojected_equality_rows``)."""
    features.check(model, options, "constraints")
    rows = _unprojected_equality_rows(model)
    if len(rows):
        shown = rows[:8].tolist()
        raise NotImplementedError(
            f"SolverUIPC: model.mujoco has {len(rows)} enabled equality rows that SolverUIPC does not hold (rows "
            f"{shown}{' and more' if len(rows) > 8 else ''}); model the constraints with Newton's joints, or disable "
            "the rows (equality_constraint_enabled). SolverUIPC holds CONNECT and WELD rows between bodies, by their "
            "loop joints or by joints of their own, and the JOINT rows that repeat a linear mimic relation it holds; "
            "not a row linked to a joint that does not hold it, another JOINT row, or a TENDON row."
        )


def _check_supported(model: Model, joints: _JointOptions, options: features.FeatureOptions) -> None:
    """Reject model content the solver would otherwise accept and ignore; joints as ``joints`` maps them
    (``_JointOptions``), and with the feature modules' refusals (``features.check``, with ``options``) at their points
    among these checks. What independent worlds refuse is checked when the solve is laid out
    (``_check_independent_content``)."""
    if model.requires_grad:
        raise NotImplementedError(
            "SolverUIPC: the model requires gradients (requires_grad=True); finalize it without them. SolverUIPC "
            "computes no gradients."
        )
    variant = model.body_variant.numpy() if model.body_count and model.body_variant is not None else np.zeros(0)
    if np.any(variant >= 0):
        bodies = np.flatnonzero(variant >= 0)
        raise NotImplementedError(
            f"SolverUIPC: {len(bodies)} bodies have shape variants (ModelBuilder.add_body_variants; bodies "
            f"{bodies[:8].tolist()}{' and more' if len(bodies) > 8 else ''}); build each body with one set of shapes. "
            "SolverUIPC lays out the shapes when it builds the solve and finds its own contacts, so it cannot "
            "follow a variant row's shape."
        )
    features.check(model, options, "tendons")
    if model.muscle_count:
        raise NotImplementedError(
            f"SolverUIPC: the model has {model.muscle_count} muscles; remove them. SolverUIPC does not simulate muscles."
        )
    _check_constraints(model, options)
    features.activations.check_model(model)
    _check_joints(model, joints)
    features.check(model, options, "joints")
    features.check(model, options, "springs")
    _check_springs(model)
    features.check(model, options, "attachments")
    _check_attachments(model)
    features.check(model, options, "shapes")


@contextlib.contextmanager
def transaction(solver: SolverUIPC, note: str):
    """Undo what the block changed of the solver's records when it raises, then raise its error with ``note``: the
    solver's attributes, and the fields of the records that a notification and a solve built again change in
    place (the scene's parts, the joints, the feature modules' and the body observables' records). A solve built
    again is made of new records, its engine and its config among them (``_lay_out``), so that the solve the solver
    had is its solve again. Arrays on the device are not undone: a notification writes into the solve's arrays only once it needs
    no new solve, but a feature module that writes its coefficients in place may precede another that asks for a
    new solve (``features.notify``)."""
    records = [solver._parts, solver._joints, solver._features, solver._body_observables]
    kept = dict(vars(solver)), [(record, dict(vars(record))) for record in records if record is not None]
    try:
        yield
    except BaseException as error:
        for record, fields in kept[1]:
            vars(record).clear()
            vars(record).update(fields)
        vars(solver).clear()
        vars(solver).update(kept[0])
        error.add_note(note)
        raise


def _arrays_differ(now: tuple, prev: tuple) -> bool:
    """Whether two tuples of optional NumPy arrays differ in length, presence, or element values."""
    return len(now) != len(prev) or any(
        (a is None) != (b is None) or (a is not None and not np.array_equal(a, b))
        for a, b in zip(now, prev, strict=True)
    )


def _drop_residual_twists(solver: SolverUIPC, became: np.ndarray, written: np.ndarray | None) -> None:
    """Make the aims of the bodies ``became``, which a notification made kinematic, ignore the twist the solver
    wrote for them while they were dynamic (``written``, the ``_body_qd_written`` of the old solve).

    ``state_in`` holds that twist until the caller writes another; until then the aims take a zero twist
    (``_aim_kinematic_bodies``), and the body stays where it is, as in Newton's other solvers. Only with
    ``kinematic_motion="aim"``, after the solve was built again."""
    if written is None or not len(solver._parts.aim_bodies):
        return
    rows = np.flatnonzero(became[solver._parts.aim_bodies])
    if not len(rows):
        return
    residual = solver._aim_residual.numpy()
    residual[rows] = written[solver._parts.aim_bodies[rows]]
    solver._aim_residual.assign(residual)


def take_notification(solver: SolverUIPC, flags: ModelFlags | int) -> None:
    """What ``notify_model_changed(flags)`` takes of the model (its docstring), in place or by building the solve
    again; inside the transaction that keeps the solve when it raises."""
    model = solver.model
    # a solver that lost its solve (_regrow) builds it again
    rebuild = bool(flags & ModelFlags.SHAPE_TYPE_AND_SOURCE) or solver._engine is None
    # the elements' materials and rest shapes and the particles' flags, which no flag names, at every notification
    rebuild |= _arrays_differ(_element_inputs_now(solver), solver._element_inputs)
    properties = ModelFlags.SHAPE_PROPERTIES | ModelFlags.MODEL_PROPERTIES
    # coefficients the solver does not read, set since: warned of once each, as when the solver is built
    solver._warn_of_unread(bool(flags & properties), bool(flags & ModelFlags.TENDON_PROPERTIES), stacklevel=4)
    if flags & properties:
        rebuild |= _arrays_differ(_scene_inputs_now(solver), solver._scene_inputs)
    if flags & ModelFlags.JOINT_PROPERTIES:
        rebuild |= _arrays_differ(_joint_inputs_now(solver), solver._joint_inputs)
    dof_flags = (
        ModelFlags.JOINT_DOF_PROPERTIES
        | ModelFlags.JOINT_DOF_FORCE_PROPERTIES
        | ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES
        | ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES
    )
    if flags & dof_flags:
        _check_joints(model, solver._joint_options)  # the other joint data are read at every step
        if model.joint_count:  # a distance joint gains or loses its length
            rebuild |= not np.array_equal(_map_joints(model).distance, solver._joints.distance)
    elif flags & ModelFlags.BODY_INERTIAL_PROPERTIES:  # the armature against the bodies' new inertia
        _refuse(_armature_refusal(model))
    if flags & ModelFlags.CONSTRAINT_PROPERTIES:
        # an equality row enabled since, a mimic relation set since
        _check_constraints(model, solver._feature_options)
    if flags & ModelFlags.CONSTRAINT_PROPERTIES and model.attachment_particle_body_count:
        # their stiffness and enabled flags are read at every step
        features.check(model, solver._feature_options, "attachments")
        _check_attachments(model)
        prev_attachments = solver._parts.attachment_inputs or (None, None, None)
        now_attachments = (
            model.attachment_particle_body_body.numpy(),
            model.attachment_particle_body_particle.numpy(),
            model.attachment_particle_body_body_point.numpy(),
        )
        rebuild |= _arrays_differ(now_attachments, prev_attachments)
    kinematic = solver._parts.kinematic_body
    if flags & (ModelFlags.BODY_PROPERTIES | ModelFlags.BODY_INERTIAL_PROPERTIES) and model.body_count:
        dyadic = _body_mass_moments(solver, stacklevel=4)
        rebuild |= not np.array_equal(solver._parts.kinematic_body, kinematic)
        # kinematic_motion="aim": a kinematic body that gains or loses its mass may start or stop moving toward its
        # aims, and the masses of the aims follow the masses of the unknowns
        aiming = _aiming_bodies(solver, dyadic[0])
        rebuild |= not np.array_equal(aiming, solver._parts.aim_bodies)
        _check_aim_inertias(solver, dyadic[0], aiming)  # as the solve built again would
        dyadic = _with_aim_masses(solver, dyadic)
        aim = solver._parts.aim_particle
        if aim is not None and aim.any():  # and so do the masses of the kinematic particles' aims
            rebuild |= not np.array_equal(_aim_reference_masses(solver)[1][aim], solver._parts.aim_particle_mass)
        # kinematic_motion=None: the mode it picks follows the kinematic bodies, their masses and inertias
        if solver._kinematic_motion_given is None:
            rebuild |= _default_kinematic_motion(solver)[0] != solver._kinematic_motion
        changed = _arrays_differ(dyadic, solver._dyadic)
        if solver._config.contact_constitution == "al-ipc":
            # the AL-IPC contact penalty follows the masses the engine was built with
            rebuild |= changed
        if changed and len(solver._parts.aim_bodies) and not flags & ModelFlags.BODY_INERTIAL_PROPERTIES:
            # kinematic_motion="aim": the soft transform constraint takes new masses of the aims in place below,
            # with BODY_INERTIAL_PROPERTIES; without it the solve is built again with them
            aims = solver._parts.aim_bodies
            rebuild |= _arrays_differ(tuple(a[aims] for a in dyadic), tuple(b[aims] for b in solver._dyadic))
    if not rebuild:  # every feature module, which may need the solve built again or writes in place what it can
        rebuild = features.notify(solver, flags)
    if rebuild:
        # what the solver wrote for the bodies, whose twists a body that becomes kinematic does not take
        written = solver._body_qd_written.numpy() if model.body_count else None
        _check_supported(model, solver._joint_options, solver._feature_options)
        solver._build_engine(stacklevel=4)
        if written is not None:
            _drop_residual_twists(solver, solver._parts.kinematic_body & ~kinematic, written)
        return
    if flags & ModelFlags.MODEL_PROPERTIES:
        solver._gravity = _world_gravity(solver)
        solver._config.gravity = tuple(solver._gravity[-1])
        solver._engine.set_gravity(_vertex_gravity(solver))
        if solver._gravity_now is not None:  # BDF2: the next step compares it with the gravity of the step before
            solver._gravity_now.assign(solver._gravity)
    if flags & ModelFlags.BODY_INERTIAL_PROPERTIES and model.body_count:
        solver._dyadic = dyadic
        engine_dyadic = _engine_dyadic(solver, dyadic)
        solver._engine.set_dyadic_mass(*engine_dyadic)
        solver._body_poses.set_body_masses(*engine_dyadic)
        if solver._body_wrench is not None:
            solver._body_wrench.set_body_masses(*engine_dyadic)
        _masses_changed(solver, dyadic[0])  # the joints' penalties follow the masses
        solver._attachment_hard.assign(_attachment_penalties(solver, dyadic[0]))  # and so do the hard attachments'
        solver._distance_hard.assign(_distance_penalties(solver, dyadic[0]))  # and the distance joints'
        if solver._aim_group is not None:  # and the soft transform constraint, with the masses of the aims
            aims = solver._parts.aim_bodies
            solver._aim_group.set_masses(*(np.asarray(values[aims], np.float64) for values in dyadic))
        _update_turn_stiffness_masses(solver, dyadic)
