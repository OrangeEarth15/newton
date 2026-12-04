# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""MuJoCo's CONNECT and WELD equality rows (``model.mujoco.equality_constraint_*``) that no loop joint holds, as
libuipc's spherical and fixed joints between the rows' bodies (see :ref:`uipc-equality`).

Newton's importers turn a CONNECT or WELD equality into a loop joint and link the row to it, which the solver
simulates as every joint (``solver_uipc._unprojected_equality_rows``). A row linked to no joint, as
``add_equality_connect`` and ``add_equality_weld`` and the importers with ``convert_mjc_equality_constraints=False``
make it, is held here, with MuJoCo's meaning of its fields:

- a CONNECT row holds the point ``anchor`` of ``body1`` (in its frame) on the point of ``body2`` that coincides with it
  at the reference pose, as SolverMuJoCo computes it: forward kinematics with the hinge, slide and D6 coordinates 0,
  ball joints at the identity, and free and distance joints at the model's ``joint_q``. It is libuipc's spherical
  joint between those two points;
- a WELD row holds the point ``relpose.p`` of ``body1`` on the point ``anchor`` of ``body2``, and ``body2``'s
  orientation in ``body1``'s frame at ``relpose.q``; a ``relpose.q`` of zeros, MuJoCo's sentinel, takes both from the
  reference pose. It is libuipc's fixed joint between those points, at the rotations where ``body2`` turns by
  ``relpose.q`` from ``body1``; a ``torquescale`` of 0 holds no rotation, a spherical joint, as the importers' rule
  turns such a weld into a ball joint.

A body of -1 is the world: the fixed body without mass that stands for it (``joints._Joints.world_body``). The
penalties are those of loop joints, ``joint_strength_ratio`` times the mass of the bodies a row joins that move,
which libuipc-warp's groups keep (``strength``) and make anew with the masses (``joints._masses_changed``). MuJoCo's
``solref`` and
``solimp`` and the value of ``torquescale`` beyond 0 are not read: libuipc's joints are penalties of their own
stiffness.

``equality_constraint_enabled`` is read at every step, on the device: a disabled row has no stiffness, and a caller
switches a row by writing the array, inside a captured graph too. A change of the rows' bodies, anchors, poses, types
or links (``CONSTRAINT_PROPERTIES``) builds the solve again. The hooks are those of ``features`` (its docstring).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import warp as wp

import newton
from newton import JointType, ModelFlags

from ...mujoco.enums import EqType
from ...mujoco.equality import MjcEqualityTargetKind
from ..rotations import _quat_to_matrix_np

if TYPE_CHECKING:
    from newton import Control, Model, State

    from ..solver_uipc import SolverUIPC

# MuJoCo's object types of a row's two sides (newton._src.solvers.mujoco.equality: MJC_OBJ_UNKNOWN, MJC_OBJ_BODY):
# a CONNECT or WELD row joins bodies, also where the type was left at its default
_OBJ_UNKNOWN, _OBJ_BODY = -1, 1
# the fields whose change builds the solve again
_FIELDS = ("type", "objtype", "body1", "body2", "anchor", "relpose", "torquescale", "target_kind", "target")
# the names under which the rows' bodies join the joints' (joints._Joints.bodies)
_KINDS = {"spherical": "equality_spherical", "fixed": "equality_fixed"}


@dataclass
class _Kind:
    """The rows held by one kind of libuipc joint: their equality rows, their first row in the scene's group of that
    kind, the name of their bodies among the joints', and the group of the current engine (its stiffness, written at
    every step, and the penalties it was built with)."""

    rows: wp.array  # (n,) int32: the equality row of every joint
    first: int  # the first of these joints in the scene's group
    key: str  # their name in _joints.bodies
    group: object = None  # the engine's fixed or spherical group


@dataclass
class _State:
    """The equality rows a solve holds, per kind of libuipc joint (None for none), what they were laid out from, and
    the enabled flags read at every step."""

    spherical: _Kind | None
    fixed: _Kind | None
    fields: tuple
    enabled: wp.array


def _field(mujoco, count: int, name: str, missing) -> np.ndarray:
    """``equality_constraint_<name>`` as an array, ``missing`` for every row where the model has none."""
    values = getattr(mujoco, f"equality_constraint_{name}", None)
    return np.full(count, missing) if values is None else values.numpy()


def _rows(model: Model) -> tuple[int, object]:
    """The number of equality rows of ``model`` and its ``mujoco`` namespace."""
    mujoco = getattr(model, "mujoco", None)
    count = int(getattr(mujoco, "equality_constraint_count", 0) or 0) if mujoco is not None else 0
    return count, mujoco


def held_rows(model: Model) -> np.ndarray:
    """Per row of ``model.mujoco``'s equality constraints, whether this module holds it, enabled or not: a CONNECT or
    WELD row between bodies (or a body and the world) that is linked to no joint (``equality_constraint_target_kind``
    not JOINT, or a target that is no joint), whose two bodies are distinct, of the model and not both the world."""
    count, mujoco = _rows(model)
    if count == 0:
        return np.zeros(0, bool)
    kind, objtype = _field(mujoco, count, "type", -1), _field(mujoco, count, "objtype", _OBJ_UNKNOWN)
    target_kind, target = _field(mujoco, count, "target_kind", 0), _field(mujoco, count, "target", -1)
    body1, body2 = _field(mujoco, count, "body1", -2), _field(mujoco, count, "body2", -2)
    linked = (target_kind == int(MjcEqualityTargetKind.JOINT)) & (target >= 0) & (target < model.joint_count)
    bodies = (body1 >= -1) & (body1 < model.body_count) & (body2 >= -1) & (body2 < model.body_count)
    return (
        np.isin(kind, (int(EqType.CONNECT), int(EqType.WELD)))
        & np.isin(objtype, (_OBJ_UNKNOWN, _OBJ_BODY))
        & ~linked
        & bodies
        & (body1 != body2)
    )


def _fields_now(model: Model) -> tuple:
    """What the rows' joints were laid out from (``_FIELDS``)."""
    count, mujoco = _rows(model)
    if count == 0:
        return ()
    return tuple(_field(mujoco, count, name, 0).copy() for name in _FIELDS)


def _reference_poses(model: Model) -> np.ndarray:
    """The bodies' poses at the reference pose (body_count, 7), as SolverMuJoCo takes it for the anchors of CONNECT
    rows and the poses of WELD rows without one: forward kinematics with the coordinates of hinge, slide and D6 joints
    0, ball joints at the identity, and free and distance joints at the model's ``joint_q``; a body of no joint stays
    where the model holds it."""
    state = model.state()
    if model.joint_count:
        joint_type = model.joint_type.numpy()
        q_start = model.joint_q_start.numpy()
        q = model.joint_q.numpy().copy()
        ref = np.zeros_like(q)
        for j, t in enumerate(joint_type):
            s = int(q_start[j])
            if t in (int(JointType.FREE), int(JointType.DISTANCE)):
                ref[s : s + 7] = q[s : s + 7]
            elif t == int(JointType.BALL):
                ref[s + 3] = 1.0
            elif t not in (int(JointType.REVOLUTE), int(JointType.PRISMATIC), int(JointType.D6)):
                end = int(q_start[j + 1]) if j + 1 < len(q_start) else len(q)
                ref[s:end] = q[s:end]  # other joints keep the model's coordinates
        device = model.device
        newton.eval_fk(
            model,
            wp.array(ref, dtype=wp.float32, device=device),
            wp.zeros(model.joint_dof_count, dtype=wp.float32, device=device),
            state,
        )
    return state.body_q.numpy().astype(np.float64)


def _pose(poses: np.ndarray, body: int) -> tuple[np.ndarray, np.ndarray]:
    """``(R, p)`` of ``body`` in ``poses``, the identity for the world (-1)."""
    if body < 0:
        return np.eye(3), np.zeros(3)
    return _quat_to_matrix_np(poses[body, 3:7]), poses[body, :3]


def _plan(model: Model, rows: np.ndarray) -> dict:
    """Per kind of libuipc joint, the rows that become one and their bodies, points and reference rotations."""
    count, mujoco = _rows(model)
    kind, torquescale = _field(mujoco, count, "type", -1), _field(mujoco, count, "torquescale", 0.0)
    body1, body2 = _field(mujoco, count, "body1", -1), _field(mujoco, count, "body2", -1)
    anchor = _field(mujoco, count, "anchor", 0.0).astype(np.float64).reshape(-1, 3)
    relpose = _field(mujoco, count, "relpose", 0.0).astype(np.float64).reshape(-1, 7)
    poses = _reference_poses(model) if model.body_count else np.zeros((0, 7))
    plan = {"spherical": [], "fixed": []}
    for r in rows:
        b1, b2 = int(body1[r]), int(body2[r])
        R1, p1 = _pose(poses, b1)
        R2, p2 = _pose(poses, b2)
        if kind[r] == int(EqType.CONNECT):
            # anchor on body1; on body2 the point that coincides with it at the reference pose
            at = R1 @ anchor[r] + p1
            plan["spherical"].append((r, b1, b2, anchor[r], R2.T @ (at - p2), None))
            continue
        if np.all(relpose[r, 3:] == 0.0):  # MuJoCo's sentinel: the relative pose of the reference pose
            point = R1.T @ (R2 @ anchor[r] + p2 - p1)
            R_rel = R1.T @ R2
        else:
            q = relpose[r, 3:]
            point, R_rel = relpose[r, :3], _quat_to_matrix_np(q / np.linalg.norm(q))
        if torquescale[r] == 0.0:
            plan["spherical"].append((r, b1, b2, point, anchor[r], None))
        else:
            # the rotations at which the frames coincide: body1 turned by R_rel^T, body2 at the identity
            plan["fixed"].append((r, b1, b2, point, anchor[r], np.stack([R_rel.T, np.eye(3)])))
    return plan


@wp.kernel
def _equality_stiffness(
    rows: wp.array[wp.int32],
    enabled: wp.array[wp.bool],
    strength: wp.array[wp.float64],
    first: int,
    kappa: wp.array[wp.float64],
):
    """The stiffness of every held row's joint for the next step (the group's ``strength``), 0 while the row is
    disabled."""
    e = wp.tid()
    kappa[first + e] = wp.where(enabled[rows[e]], strength[first + e], wp.float64(0.0))


# ---------------------------------------------------------------- hooks
def build(solver: SolverUIPC, scene) -> None:
    """The joints of the held rows (``held_rows``), after the solver's own joints in the scene's groups, with the
    world's body when a row needs it and the joints made none."""
    model, device = solver.model, solver.model.device
    count, mujoco = _rows(model)
    rows = np.flatnonzero(held_rows(model))
    if not len(rows):
        return
    plan = _plan(model, rows)
    if solver._joints.world_body < 0 and any(b < 0 for k in plan.values() for _, b1, b2, *_ in k for b in (b1, b2)):
        # the world's body after Newton's, where the joints would have put it (joints._add_joints, _engine_dyadic)
        world = scene.add_affine_body(
            np.zeros((0, 3)),
            np.zeros((0, 3), np.int64),
            mass=0.0,
            first_moment=np.zeros(3),
            second_moment=np.zeros((3, 3)),
            volume=0.0,
            fixed=True,
        )
        if world != model.body_count:
            raise RuntimeError("SolverUIPC: the world's body of the equality rows is not the body after Newton's.")
        solver._joints.world_body = world
    world = solver._joints.world_body
    kinds = {}
    for kind, items in plan.items():
        if not items:
            kinds[kind] = None
            continue
        key = _KINDS[kind]
        bodies = np.array([[b1 if b1 >= 0 else world, b2 if b2 >= 0 else world] for _, b1, b2, *_ in items])
        solver._joints.bodies[key] = bodies
        ratio = solver._joint_strength_ratio
        left = np.array([item[3] for item in items])
        right = np.array([item[4] for item in items])
        if kind == "spherical":
            first = scene.add_spherical_joints(bodies, left, right, strength_ratio=ratio)
        else:
            reference = np.array([item[5] for item in items])
            first = scene.add_fixed_joints(bodies, left, right, strength_ratio=ratio, reference_rotations=reference)
        held = np.array([item[0] for item in items], np.int32)
        kinds[kind] = _Kind(wp.array(held, dtype=wp.int32, device=device), int(first), key)
    enabled = getattr(mujoco, "equality_constraint_enabled", None)
    if enabled is None:
        enabled = wp.ones(count, dtype=wp.bool, device=device)
    solver._features.equality = _State(kinds["spherical"], kinds["fixed"], _fields_now(model), enabled)


def engine_inputs(solver: SolverUIPC, inputs: dict) -> None:
    """The stiffness of the held rows' joints in an engine made from the scene, from the rows' enabled flags now."""
    state = solver._features.equality
    if state is None:
        return
    groups = solver._uipc_warp.arrays.joint_groups(inputs["elements"])
    for kind, group in (("spherical", groups.spherical), ("fixed", groups.fixed)):
        held = getattr(state, kind)
        if held is not None:
            held.group = group
    _write(solver)


def prepare(solver: SolverUIPC, state_in: State, control: Control, dt: float) -> None:
    """The stiffness of the held rows' joints for the step, from the rows' enabled flags (on the device)."""
    if solver._features.equality is not None:
        _write(solver)


def _write(solver: SolverUIPC) -> None:
    state = solver._features.equality
    for kind in (state.spherical, state.fixed):
        if kind is not None:
            wp.launch(
                _equality_stiffness,
                kind.rows.shape[0],
                inputs=[kind.rows, state.enabled, kind.group.strength, kind.first],
                outputs=[kind.group.kappa],
                device=solver.model.device,
            )


def notify(solver: SolverUIPC, flags) -> bool:
    """``CONSTRAINT_PROPERTIES``: whether the rows' fields the joints were laid out from changed (``_FIELDS``), or a
    model without held rows gained one: the solve is built again."""
    if not (flags & ModelFlags.CONSTRAINT_PROPERTIES):
        return False
    state = solver._features.equality
    if state is None:
        return bool(held_rows(solver.model).any())
    now = _fields_now(solver.model)
    return len(now) != len(state.fields) or any(
        not np.array_equal(a, b) for a, b in zip(now, state.fields, strict=True)
    )
