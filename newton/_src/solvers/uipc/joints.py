# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Newton's joints on libuipc-warp's affine-body joints.

Which joint every Newton joint becomes, and the joints SolverUIPC refuses (``_map_joints``, ``_check_joints``, with the
feature modules' refusals: ``features``): revolute, prismatic and D6 joints are libuipc-warp's D6 joints, the d6
module's (``features.d6``), which holds the terms of their degrees of freedom; fixed and ball joints (and a D6 joint
of no axis) libuipc's fixed and spherical joints, laid out here with their penalties (``_add_joints``); the rod
joints the rods module's (``features.rods``), the distance joints' anchors here. At every step the fixed and
spherical joints take ``joint_enabled`` (``_write_joint_controls``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import warp as wp

from newton import MAXVAL, Control, JointType, Model

from . import features
from .kernels_forces import _enable_anchor_joints
from .rotations import _quat_to_matrix_np

if TYPE_CHECKING:
    from .solver_uipc import SolverUIPC


# Newton's default joint_velocity_limit (ModelBuilder.JointDofConfig's), which bounds nothing
_VELOCITY_LIMIT = 1.0e6

# the largest armature, over the inertia of the joint's child about the degree of freedom's axis (over its mass for a
# linear one), that the step's linear system takes: the armature is an inertia of the step's energy, and far beyond the
# bodies' own the system is too ill-conditioned for its solver (MuJoCo's 1e12 kg m^2, which freezes a joint there,
# makes the step diverge beside bodies of 1 kg)
_ARMATURE_RATIO = 1.0e6


@dataclass
class _Joints:
    """What this module lays out of a model's joints and keeps for the steps, the notifications and the other modules
    (``SolverUIPC._joints``): a new record for every solve that ``SolverUIPC._build_engine`` builds, the distance joints'
    fields set by ``_plan_distance_joints``, the others by ``_add_joints``; a model without joints keeps the
    defaults."""

    # the distance joints of one length, and the body and anchor of their two sides: (joint, side, (body, anchor))
    distance: np.ndarray | None = None
    distance_anchor: np.ndarray | None = None
    # the fixed body that stands for the world, -1 without one
    world_body: int = -1
    # per kind of libuipc joint (fixed, spherical): the joint of every group row (on the device) and the rows' bodies
    # (parent or world, child)
    rows: dict = field(default_factory=dict)
    bodies: dict = field(default_factory=dict)
    # (joint_count,): the type _store_joints and _joint_wrenches take every joint for (_JointMap.store)
    store_type: wp.array | None = None
    # the free and ball joints, whose joint_f acts through the bodies' wrenches
    wrenched: wp.array | None = None
    # (joint_coord_count,): the joint_q the solver wrote last, NaN for none (the next step takes state_in's)
    q_written: wp.array | None = None


@dataclass(frozen=True)
class _JointOptions:
    """The terms SolverUIPC adds to libuipc's joints that a caller may switch off (:ref:`uipc-joints`), on by default:
    ``velocity_limit``, ``joint_velocity_limit`` as a bound of a coordinate's rate at the step's end
    (``SolverUIPC.Config.joint_velocity_limits``)."""

    velocity_limit: bool = True


@dataclass(frozen=True)
class _JointMap:
    """How every joint of a model maps onto libuipc (``_map_joints``).

    ``kind``: the joint type whose libuipc joint the joint becomes, FIXED or BALL, or FREE for none; D6 for a revolute,
    prismatic or D6 joint, the d6 module's (``features.d6``), and ROD for a rod joint (``features.rods.take_rods``), of
    which this module builds and drives nothing. ``store``: the type ``_store_joints`` and ``_joint_wrenches`` take the
    joint for, its own but for FIXED (skipped) for a joint of the d6 module, which stores it, and for a D6 joint of no
    axis, a fixed joint; and FREE for a rod joint, whose ``joint_q``, ``joint_qd`` and ``joint_f`` are a free joint's. ``distance``: the distance joints of one length, libuipc's stitch of that rest length
    between their joint frames' origins; the other distance joints, of no length or taken by the distance module
    (``features.distance.take_distance``), are no joint here, and every distance joint is stored as a free joint."""

    kind: np.ndarray
    store: np.ndarray
    relabeled: bool  # whether a joint is stored as another type than its own
    distance: np.ndarray


def _map_joints(model: Model) -> _JointMap:
    """How every joint maps onto libuipc (``_JointMap``), or ``NotImplementedError`` for the first joint that does
    not: a joint of a type SolverUIPC does not know. Rod joints are offered to the rods module
    (``features.rods.take_rods``), which takes them or raises; revolute and prismatic joints and every D6 joint of an
    axis are the d6 module's (``features.d6.take_d6``, which raises for D6 axes it cannot hold); and a distance joint
    whose distance is bounded to a range or on one side to the distance module (``features.distance``); each in the
    order of the joints."""
    joint_type = model.joint_type.numpy().astype(np.int32)
    kind, store = joint_type.copy(), joint_type.copy()
    supported = [int(t) for t in (JointType.FREE, JointType.REVOLUTE, JointType.PRISMATIC, JointType.FIXED)]
    supported += [int(JointType.BALL), int(JointType.D6), int(JointType.DISTANCE), int(JointType.ROD)]
    other = np.flatnonzero(~np.isin(joint_type, supported))
    if len(other):
        j = int(other[0])
        raise NotImplementedError(
            f"SolverUIPC: joint {j} has the joint type {int(joint_type[j])}, which SolverUIPC does not know; use "
            "revolute, prismatic, fixed, ball, free, D6, distance or rod joints."
        )
    rods = np.flatnonzero(joint_type == int(JointType.ROD))
    features.rods.take_rods(model, rods)
    kind[rods], store[rods] = int(JointType.ROD), int(JointType.FREE)
    d6 = np.flatnonzero(joint_type == int(JointType.D6))
    if len(d6):
        dof_dim = model.joint_dof_dim.numpy()
        qd_start = model.joint_qd_start.numpy()
        axes = model.joint_axis.numpy().astype(np.float64).reshape(-1, 3)
    for j in d6:
        lin, ang = (int(n) for n in dof_dim[j])
        if lin == 0 and ang == 0:  # a D6 joint of no axis is a fixed joint
            kind[j] = store[j] = int(JointType.FIXED)
            continue
        s = int(qd_start[j])
        features.d6.take_d6(int(j), axes[s : s + lin], axes[s + lin : s + lin + ang])
        kind[j], store[j] = int(JointType.D6), int(JointType.FIXED)
    one = np.isin(joint_type, [int(JointType.REVOLUTE), int(JointType.PRISMATIC)])
    kind[one], store[one] = int(JointType.D6), int(JointType.FIXED)
    distance = np.flatnonzero(joint_type == int(JointType.DISTANCE))
    if len(distance):
        # the bounds of a distance joint are those of its first degree of freedom, a negative one being no bound
        first = model.joint_qd_start.numpy()[distance]
        lo, hi = model.joint_limit_lower.numpy()[first], model.joint_limit_upper.numpy()[first]
        taken = np.zeros(len(distance), bool)
        for k, (j, a, b) in enumerate(zip(distance, lo, hi, strict=True)):
            if (a >= 0.0 or b >= 0.0) and not (a == b):  # a range: the distance module takes the joint, or raises
                features.distance.take_distance(model, int(j), a, b)
                taken[k] = True
        kind[distance] = int(JointType.FREE)
        store[distance] = int(JointType.FREE)
        distance = distance[(lo >= 0.0) & ~taken]
    return _JointMap(kind, store, bool(np.any(store != joint_type)), distance.astype(np.int32))


class _JointDofs:
    """The degrees of freedom of a model's joints as the refusals of ``_check_joints`` and of the feature modules
    (``features.joint_refusal``) read them: the joint of every degree of freedom (``joint``) and the type that joint
    maps onto (``kind``, ``_JointMap.kind``), the joints' types and first degrees of freedom (``joint_type``,
    ``qd_start``), the model's per-DOF arrays (``value``) and the message of a refusal (``refusal``)."""

    def __init__(self, model: Model, kind: np.ndarray):
        self.model = model
        self.joint_type = model.joint_type.numpy()
        self.qd_start = model.joint_qd_start.numpy()
        self.joint = np.repeat(np.arange(model.joint_count), np.diff(self.qd_start))
        self.kind = kind[self.joint]
        self._values = {}

    def value(self, name: str) -> np.ndarray:
        """The model's per-DOF array ``name`` in float64, zeros where the model has none."""
        if name not in self._values:
            a = getattr(self.model, name)
            self._values[name] = np.zeros(self.model.joint_dof_count) if a is None else a.numpy().astype(np.float64)
        return self._values[name]

    def refusal(self, dofs: np.ndarray, what: Callable[[int], str], remedy: str) -> tuple[int, str] | None:
        """The refusal of the first of ``dofs``, ``(dof, message)``, or None for none: the message says what it has
        (``what(dof)``), what to do and why (``remedy``)."""
        if not len(dofs):
            return None
        d = int(dofs[0])
        j = int(self.joint[d])
        name = JointType(int(self.joint_type[j])).name
        return d, f"SolverUIPC: DOF {d} of the {name} joint {j} has {what(d)}; {remedy}."


def _refuse(refusal: tuple[int, str] | None) -> None:
    """Raise ``NotImplementedError`` with the message of ``refusal`` (``_JointDofs.refusal``), if any."""
    if refusal is not None:
        raise NotImplementedError(refusal[1])


def _check_joints(model: Model, options: _JointOptions | None = None) -> None:
    """Joints that SolverUIPC represents (:ref:`uipc-joints`): the joints ``_map_joints`` maps, no negative armature, no
    negative effort limit on a driven degree of freedom, and no velocity limit that is not positive (with ``options.velocity_limit``). What the feature modules
    refuse of the degrees of freedom (``features``: what distance and rod joints do not take) is checked in the order
    these checks always had: friction, a negative armature, the modules' armature, drives, limits and velocity limits,
    the effort limit, the velocity limit."""
    if model.joint_count == 0:
        return
    options = options or _JointOptions()
    kind = _map_joints(model).kind
    if model.joint_dof_count == 0:
        return
    dofs = _JointDofs(model, kind)
    _refuse(features.joint_refusal("friction", dofs))
    armature = dofs.value("joint_armature")
    _refuse(
        dofs.refusal(
            np.flatnonzero(~(armature >= 0.0)),
            lambda d: f"joint_armature {float(armature[d])!r}",
            "make it 0 or positive. An armature is an inertia",
        )
    )
    for category in ("armature", "drive", "limit", "velocity"):
        _refuse(features.joint_refusal(category, dofs))
        if category == "armature":
            _refuse(_armature_refusal(model, dofs))
    ke, kd, effort = (dofs.value(name) for name in ("joint_target_ke", "joint_target_kd", "joint_effort_limit"))
    # a rod's gains are its material's stiffness and damping, which no effort limit bounds
    gains = ((ke != 0.0) | (kd != 0.0)) & (dofs.kind != int(JointType.ROD))
    _refuse(
        dofs.refusal(
            np.flatnonzero(gains & ~(effort >= 0.0)),
            lambda d: f"joint_effort_limit {float(effort[d])!r} and a drive",
            "make it 0 or positive. It bounds the drive's force",
        )
    )
    if options.velocity_limit:
        velocity = dofs.value("joint_velocity_limit")
        _refuse(
            dofs.refusal(
                np.flatnonzero(~(velocity > 0.0) & (dofs.kind != int(JointType.FIXED))),
                lambda d: f"joint_velocity_limit {float(velocity[d])!r}",
                f"make it positive, or {_VELOCITY_LIMIT:g}, Newton's default, for none. It bounds the speed of the "
                "degree of freedom",
            )
        )


def _armature_refusal(model: Model, dofs: _JointDofs | None = None) -> tuple[int, str] | None:
    """The refusal of the first degree of freedom whose armature is more than ``_ARMATURE_RATIO`` times the inertia of
    its joint's child about its axis (in the child's frame, through ``joint_X_c``), or the child's mass for a linear
    one; a child without that inertia (a static body) is not checked."""
    if model.joint_dof_count == 0:
        return None
    dofs = dofs or _JointDofs(model, _map_joints(model).kind)
    armature = dofs.value("joint_armature")
    taken = np.flatnonzero(armature > 0.0)
    if not len(taken):
        return None
    child = model.joint_child.numpy()[dofs.joint]
    dim = model.joint_dof_dim.numpy()[dofs.joint]
    linear = np.arange(model.joint_dof_count) - dofs.qd_start[dofs.joint] < dim[:, 0]
    mass, inertia = model.body_mass.numpy().astype(np.float64), model.body_inertia.numpy().astype(np.float64)
    X_c, axes = model.joint_X_c.numpy().astype(np.float64), model.joint_axis.numpy().astype(np.float64)
    own = np.zeros(model.joint_dof_count)
    for d in taken:
        b = int(child[d])
        if b < 0:
            continue
        if linear[d]:
            own[d] = mass[b]
            continue
        n = _quat_to_matrix_np(X_c[dofs.joint[d], 3:]) @ axes[d]
        norm2 = float(n @ n)
        own[d] = float(n @ inertia[b] @ n) / norm2 if norm2 > 0.0 else float(np.trace(inertia[b])) / 3.0
    heavy = taken[(own[taken] > 0.0) & (armature[taken] > _ARMATURE_RATIO * own[taken])]

    def what(d: int) -> str:
        unit, of = ("kg", "mass") if linear[d] else ("kg m^2", "inertia about the axis")
        return (
            f"joint_armature {float(armature[d])!r} [{unit}], {armature[d] / own[d]:.3g} times the {of} of its child "
            f"body {int(child[d])} ({own[d]:.3g} {unit})"
        )

    return dofs.refusal(
        heavy,
        what,
        f"make it at most {_ARMATURE_RATIO:g} times that, or hold the degree of freedom still with a joint that does "
        "not free it (a FIXED joint, or a D6 joint without the axis). SolverUIPC adds the armature to the step's energy "
        "as an inertia, and beyond that the step's linear system is too ill-conditioned to solve",
    )


def _dof_terms(model: Model, options: _JointOptions) -> np.ndarray:
    """Per degree of freedom, whether it has a term SolverUIPC acts on beyond its joint's hold: a drive's gain, a passive
    spring or damping, an armature, friction, a limit (a bound inside Newton's ``MAXVAL`` with ``joint_limit_ke`` above
    0), or, with ``options.velocity_limit``, a velocity limit below Newton's default."""
    if model.joint_dof_count == 0:
        return np.zeros(0, bool)
    dofs = _JointDofs(model, model.joint_type.numpy())
    out = np.zeros(model.joint_dof_count, bool)
    for name in ("joint_target_ke", "joint_target_kd", "joint_stiffness", "joint_damping", "joint_armature",
                 "joint_friction"):  # fmt: skip
        out |= dofs.value(name) != 0.0
    lo, hi = dofs.value("joint_limit_lower"), dofs.value("joint_limit_upper")
    out |= ((lo > -MAXVAL) | (hi < MAXVAL)) & (dofs.value("joint_limit_ke") > 0.0)
    if options.velocity_limit:
        out |= dofs.value("joint_velocity_limit") < _VELOCITY_LIMIT
    return out


def _free_with_terms(model: Model, options: _JointOptions, part: str = "any") -> np.ndarray:
    """The free joints (of their own type) with a term (``_dof_terms``) on a degree of freedom of their translation
    (``part`` ``"linear"``, DOFs 0..2), of their rotation (``"angular"``, DOFs 3..5) or of either (``"any"``)."""
    if model.joint_count == 0:
        return np.zeros(0, np.int64)
    free = np.flatnonzero(model.joint_type.numpy() == int(JointType.FREE))
    if not len(free):
        return free.astype(np.int64)
    terms = _dof_terms(model, options)
    start = model.joint_qd_start.numpy()
    span = {"linear": (0, 3), "angular": (3, 6), "any": (0, 6)}[part]
    return np.array([j for j in free if terms[start[j] + span[0] : start[j] + span[1]].any()], np.int64)


def _plan_distance_joints(solver: SolverUIPC) -> None:
    """The anchors of the distance joints of one length (:ref:`uipc-distance-joints`): one on either side at the origin
    of its joint frame, ``joint_X_p`` in the parent's frame, the fixed body that stands for the world for a parent of
    -1, and ``joint_X_c`` in the child's, after the anchors of the attachments; for every such joint the body and the
    anchor of its two sides."""
    model = solver.model
    solver._joints.distance = np.zeros(0, np.int32)
    solver._joints.distance_anchor = np.zeros((0, 2, 2), np.int64)  # joint, side (parent, child), (body, anchor)
    if model.joint_count == 0:
        return
    joints = _map_joints(model).distance
    parent, child = model.joint_parent.numpy()[joints], model.joint_child.numpy()[joints]
    X_p, X_c = model.joint_X_p.numpy().astype(np.float64), model.joint_X_c.numpy().astype(np.float64)
    anchor = np.zeros((len(joints), 2, 2), np.int64)
    for k, j in enumerate(joints):
        sides = ((parent[k] if parent[k] >= 0 else model.body_count, X_p[j, :3]), (child[k], X_c[j, :3]))
        for side, (b, point) in enumerate(sides):
            points = solver._parts.body_anchors.get(int(b), np.zeros((0, 3)))
            anchor[k, side] = (b, len(points))
            solver._parts.body_anchors[int(b)] = np.vstack([points, point])
    solver._joints.distance, solver._joints.distance_anchor = joints, anchor


def _distance_penalties(solver: SolverUIPC, mass: np.ndarray) -> np.ndarray:
    """The penalty of every distance joint of one length: a ball joint's, ``joint_strength_ratio`` times the
    mass of the dynamic bodies it joins, in the units of the incremental potential, so that its stitch's
    stiffness is that over ``dt^2``."""
    if not len(solver._joints.distance):
        return np.zeros(1)
    dynamic = np.append(np.where(solver._parts.kinematic_body, 0.0, mass), 0.0)  # the world's after Newton's bodies
    bodies = solver._joints.distance_anchor[:, :, 0]
    return solver._joint_strength_ratio * dynamic[bodies].sum(axis=1)


def _joint_inputs_now(solver: SolverUIPC) -> tuple:
    """What the joints were laid out from: their types, bodies and frames. The other joint data are read at every
    step."""
    model = solver.model
    if model.joint_count == 0:
        return ()
    arrays = (model.joint_type, model.joint_parent, model.joint_child, model.joint_X_p, model.joint_X_c)
    arrays = (*arrays, model.joint_axis, model.joint_qd_start, model.joint_dof_dim)
    return tuple(a.numpy().copy() for a in arrays)


def _add_joints(solver: SolverUIPC, scene) -> None:
    """Newton's fixed and ball joints as libuipc's (:ref:`uipc-joints`), and the D6 joints of no axis as fixed ones,
    joint frames taken as the reference rotations, a fixed affine body without mass standing for the world; their
    penalty is ``joint_strength_ratio`` times the mass of the bodies they join that move (libuipc-warp's rule of the
    array path). Sets up what the per-step kernels read (``_Joints``): per kind the joint of every group row, and the
    free and ball joints, whose ``joint_f`` acts through the bodies' wrenches. The revolute, prismatic and D6 joints are
    the d6 module's (``features.d6``)."""
    model, device = solver.model, solver.model.device
    if model.joint_count == 0:
        return
    # the libuipc joint of every joint: its own type, but for a D6 joint of no axis a fixed joint; the type the kernels
    # that write the coordinates and joint_f take it for
    mapping = _map_joints(model)
    joint_type = mapping.kind
    solver._joints.store_type = model.joint_type
    if mapping.relabeled:
        solver._joints.store_type = wp.array(mapping.store, dtype=wp.int32, device=device)
    parent, child = model.joint_parent.numpy(), model.joint_child.numpy()
    X_p, X_c = model.joint_X_p.numpy().astype(np.float64), model.joint_X_c.numpy().astype(np.float64)
    wrenched = np.isin(mapping.store, [int(JointType.FREE), int(JointType.BALL)])
    solver._joints.wrenched = wp.array(np.flatnonzero(wrenched).astype(np.int32), dtype=wp.int32, device=device)
    joints = np.flatnonzero(joint_type != int(JointType.FREE))
    # the distance joints' stitches need the world's body too, and so may the joints a feature module took (D6, rod)
    # and the free joints with terms
    world = np.concatenate([joints, mapping.distance, _free_with_terms(model, solver._joint_options)])
    if len(world) and np.any(parent[world] < 0):
        solver._joints.world_body = model.body_count
        scene.add_affine_body(
            np.zeros((0, 3)),
            np.zeros((0, 3), np.int64),
            mass=0.0,
            first_moment=np.zeros(3),
            second_moment=np.zeros((3, 3)),
            volume=0.0,
            fixed=True,
            anchors=solver._parts.body_anchors.get(model.body_count),
        )
    for kind, t in (("fixed", JointType.FIXED), ("spherical", JointType.BALL)):
        rows = joints[joint_type[joints] == int(t)]
        if not len(rows):
            continue
        left = np.where(parent[rows] >= 0, parent[rows], solver._joints.world_body)
        bodies = np.stack([left, child[rows]], axis=1)
        solver._joints.bodies[kind] = bodies
        R_p = np.array([_quat_to_matrix_np(q) for q in X_p[rows, 3:7]]).reshape(-1, 3, 3)
        R_c = np.array([_quat_to_matrix_np(q) for q in X_c[rows, 3:7]]).reshape(-1, 3, 3)
        p_p, p_c = X_p[rows, :3], X_c[rows, :3]
        ratio = solver._joint_strength_ratio
        if kind == "fixed":
            # the rotations at which the joint frames coincide, in which Newton's joint coordinates are 0
            reference = np.stack([np.swapaxes(R_p, 1, 2), np.swapaxes(R_c, 1, 2)], axis=1)
            scene.add_fixed_joints(bodies, p_p, p_c, strength_ratio=ratio, reference_rotations=reference)
        else:
            scene.add_spherical_joints(bodies, p_p, p_c, strength_ratio=ratio)
        solver._joints.rows[kind] = wp.array(rows.astype(np.int32), dtype=wp.int32, device=device)
    solver._joints.q_written = wp.full(model.joint_coord_count, np.nan, dtype=wp.float32, device=device)


def _masses_changed(solver: SolverUIPC, mass: np.ndarray) -> None:
    """The penalties that scale with the masses of the bodies a joint joins, made for the bodies' masses ``mass``
    (when the engine is made, and at ``notify_model_changed`` with ``BODY_INERTIAL_PROPERTIES``): libuipc-warp's joint
    groups' (``set_body_masses``, one mass per affine body of the scene: Newton's bodies', then the world's 0). A
    kinematic body counts 0, as the world does: one that aims moves in the scene with the mass of its aim, which is not
    a mass the joint moves."""
    mass = np.where(solver._parts.kinematic_body, 0.0, np.asarray(mass, np.float64))
    masses = np.append(mass, 0.0)
    groups = solver._joint_groups
    for group in (groups.fixed, groups.spherical):
        if group is not None:
            group.set_body_masses(masses[: len(group.body_moving)])
    features.masses_changed(solver, masses)


def _write_joint_controls(solver: SolverUIPC, control: Control, dt: float) -> None:
    """The step's ``joint_enabled`` of the fixed and spherical joints, on the device (``_enable_anchor_joints``)."""
    model, groups = solver.model, solver._joint_groups
    if solver._engine is None or model.joint_count == 0:
        return
    for kind, group in (("fixed", groups.fixed), ("spherical", groups.spherical)):
        # the group's first rows are the joints'; the rows after them are the equality rows' (features.equality)
        if group is not None and kind in solver._joints.rows:
            rows = solver._joints.rows[kind]
            wp.launch(
                _enable_anchor_joints,
                rows.shape[0],
                inputs=[rows, model.joint_enabled, group.strength],
                outputs=[group.kappa],
                device=model.device,
            )
