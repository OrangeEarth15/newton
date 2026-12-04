# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Terms on joint coordinates: mimic joints and MuJoCo's fixed tendons (:ref:`uipc-joint-terms`).

SolverUIPC gives each of these terms to libuipc-warp as an item of its joint coordinate terms
(``uipc_warp.ext.coordinate_terms``): a coordinate ``L = c_0 + sum_t c_t q_t`` over the coordinates ``q_t`` of the
d6 module's joints (revolute, prismatic and D6 joints), which are Newton's ``joint_q``, with convex potentials of
``L``:

- a mimic joint (``joint_mimic_joint`` and ``joint_mimic_coeffs``): per coordinate ``k`` of the follower ``L = q_f[k]
  - c_1 q_r[k] - c_0``, componentwise as Newton defines it (a D6 joint mimics one of as many coordinates), and a row
  of the deprecated ``constraint_mimic_*``, between joints of one coordinate: held at 0 by a penalty of a joint's
  strength, ``joint_strength_ratio`` times the mass of the bodies the two joints join that move, while both joints
  (and the row) are enabled;
- a fixed tendon of MuJoCo (``model.mujoco.tendon_*`` of type 0): ``L = sum coef_i q_i`` with its stiffness toward its
  spring length (a band when the pair differs, the model's length for -1), its damping, its armature, its friction
  loss and its limit, Newton's linear spring of its force-space stiffness as a joint's limit, with the damping of the
  limit past it.

The friction and velocity limits of a joint are terms of its own coordinates (the d6 and ball modules'). A model with
friction on any degree of freedom of any joint, or on a tendon, fixed or spatial (``has_friction``), takes lower
default Newton tolerances, which the solver decides with its other defaults (``solver_uipc._newton_tolerances``).
MuJoCo's JOINT equality rows that repeat the mimic rows Newton's importers made of them are held by those
(``held_equality_rows``).

Refused: an actuator that drives a fixed tendon (or a tendon the model does not have) and a limit margin other than 0,
of every MuJoCo tendon, a fixed tendon or a mimic row of ``constraint_mimic_*`` over a joint of other coordinates than
one, and a mimic joint between joints of no coordinates or of different numbers of them. The friction and velocity
limits of the other joints are the d6 and ball modules' (the distance module refuses those of distance joints). The
``tendons`` module holds MuJoCo's spatial tendons and the actuators that drive them, ``routed_tendons`` Newton's own.
The hooks are those of ``features`` (its docstring), ``parent_terms`` among them, which gives the terms' forces to
``BODY_PARENT_F``.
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
from . import d6
from ._solref import _DEFAULT_SOLREF, _SOLREF_FORCE_SPACE, eval_fk_and_mass_matrix, solref_to_gains

if TYPE_CHECKING:
    from newton import Control, Model, State

    from ..solver_uipc import SolverUIPC
    from . import FeatureOptions

# the transmission of a MuJoCo actuator that drives a tendon (SolverMuJoCo.TrnType.TENDON)
_TRN_TENDON = 2


def _one_coordinate(model: Model) -> np.ndarray:
    """Per joint, the kind of joint of one coordinate it is: REVOLUTE, PRISMATIC (a D6 joint of one free angular or
    linear axis among them), else -1."""
    if model.joint_count == 0:
        return np.zeros(0, np.int32)
    joint_type = model.joint_type.numpy()
    dof_dim = model.joint_dof_dim.numpy()
    out = np.full(model.joint_count, -1, np.int32)
    out[joint_type == int(JointType.REVOLUTE)] = int(JointType.REVOLUTE)
    out[joint_type == int(JointType.PRISMATIC)] = int(JointType.PRISMATIC)
    d6 = joint_type == int(JointType.D6)
    out[d6 & (dof_dim[:, 0] == 0) & (dof_dim[:, 1] == 1)] = int(JointType.REVOLUTE)
    out[d6 & (dof_dim[:, 0] == 1) & (dof_dim[:, 1] == 0)] = int(JointType.PRISMATIC)
    return out


def _mimics(model: Model) -> list[tuple[int, int, float, float, int]]:
    """The model's mimic relations ``(follower, reference, offset, multiplier, row)``: those of ``joint_mimic_joint``
    (``row`` -1) and the rows of ``constraint_mimic_*`` (``row`` their index)."""
    out = []
    if model.joint_count and model.joint_mimic_joint is not None:
        reference = model.joint_mimic_joint.numpy()
        coeffs = model.joint_mimic_coeffs.numpy().astype(np.float64)
        for f in np.flatnonzero(reference >= 0):
            out.append((int(f), int(reference[f]), float(coeffs[f, 0]), float(coeffs[f, 1]), -1))
    if model.constraint_mimic_count:
        rows = (model.constraint_mimic_joint0, model.constraint_mimic_joint1, model.constraint_mimic_coef0)
        joint0, joint1, coef0 = (a.numpy() for a in rows)
        coef1 = model.constraint_mimic_coef1.numpy()
        for row in range(int(model.constraint_mimic_count)):
            out.append((int(joint0[row]), int(joint1[row]), float(coef0[row]), float(coef1[row]), row))
    return out


def _tendons(model: Model) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """MuJoCo's tendons of ``model.mujoco`` as ``(tendon, joints, coefficients)``, spatial ones with no joints."""
    mujoco = getattr(model, "mujoco", None)
    count = model.custom_frequency_counts.get("mujoco:tendon", 0)
    if mujoco is None or count == 0:
        return []
    kind = mujoco.tendon_type.numpy() if hasattr(mujoco, "tendon_type") else np.zeros(count, np.int32)
    adr, num = mujoco.tendon_joint_adr.numpy(), mujoco.tendon_joint_num.numpy()
    joints = mujoco.tendon_joint.numpy() if num.sum() else np.zeros(0, np.int32)
    coef = mujoco.tendon_coef.numpy().astype(np.float64) if num.sum() else np.zeros(0)
    out = []
    for t in range(count):
        rows = slice(int(adr[t]), int(adr[t]) + int(num[t]))
        fixed = int(kind[t]) == 0
        out.append((t, joints[rows] if fixed else np.zeros(0, np.int32), coef[rows] if fixed else np.zeros(0)))
    return out


def unread_tendon_friction(model: Model) -> list[str]:
    """The ``solreffriction`` and ``solimpfriction`` of MuJoCo's fixed tendons with a friction loss where they differ
    from Newton's defaults (``SolverMuJoCo.register_custom_attributes`` declares them), each named with the first
    tendon that sets it. SolverUIPC does not read them: a tendon's friction loss is libuipc's smoothed friction, which
    has no solref or solimp. A tendon without a friction loss has no friction for them to shape, in MuJoCo either."""
    fixed = [t for t, joints, _ in _tendons(model) if len(joints)]
    mujoco = getattr(model, "mujoco", None)
    if not fixed or mujoco is None:
        return []
    loss = mujoco.tendon_frictionloss.numpy()
    rubbing = [t for t in fixed if loss[t] != 0.0]
    if not rubbing:
        return []
    builder = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    out = []
    for name, attribute in (("solreffriction", "tendon_solref_friction"), ("solimpfriction", "tendon_solimp_friction")):
        values = getattr(mujoco, attribute, None)
        if values is None:
            continue
        values = values.numpy()
        default = np.asarray(builder.custom_attributes[f"mujoco:{attribute}"].default, values.dtype)
        other = [t for t in rubbing if np.any(values[t] != default)]
        if other:
            t = other[0]
            shown = ", ".join(f"{float(v):g}" for v in values[t])
            out.append(f"the {name} ({shown}) of MuJoCo's fixed tendon {t}")
    return out


def _coordinates(model: Model) -> np.ndarray:
    """Per joint, its number of coordinates if the d6 module holds them (1 for a revolute or prismatic joint, the axes
    of a D6 joint), else -1."""
    if model.joint_count == 0:
        return np.zeros(0, np.int32)
    joint_type = model.joint_type.numpy()
    out = np.full(model.joint_count, -1, np.int32)
    out[np.isin(joint_type, [int(JointType.REVOLUTE), int(JointType.PRISMATIC)])] = 1
    d6 = joint_type == int(JointType.D6)
    out[d6] = model.joint_dof_dim.numpy()[d6].sum(axis=1)
    return out


def _tendon_actuators(model: Model) -> list[tuple[int, int]]:
    """The MuJoCo actuators of ``model.mujoco`` that drive a tendon, as ``(actuator, tendon)``: the tendon their
    ``actuator_trnid[0]`` names, or ``[1]`` where older USD files wrote it (as SolverMuJoCo reads it), -1 for none."""
    mujoco = getattr(model, "mujoco", None)
    if mujoco is None or model.custom_frequency_counts.get("mujoco:actuator", 0) == 0:
        return []
    trnid = mujoco.actuator_trnid.numpy()
    out = []
    for a in np.flatnonzero(mujoco.actuator_trntype.numpy() == _TRN_TENDON):
        t, alt = int(trnid[a, 0]), int(trnid[a, 1])
        if (t < 0 and alt >= 0) or (t == 0 and alt > 0):
            t = alt
        out.append((int(a), t))
    return out


def check(model: Model, options: FeatureOptions, at: str) -> None:
    """``NotImplementedError`` for what SolverUIPC cannot hold of MuJoCo's tendons (``"tendons"``): an actuator that
    drives a fixed tendon or a tendon the model does not have, a limit margin other than 0, and a fixed tendon over a
    joint that becomes no revolute or prismatic joint; and of the mimic relations (``"constraints"``): one between
    joints that are not both revolute or prismatic joints (or D6 joints of one coordinate). The ``tendons`` module
    checks the spatial tendons and the actuators that drive them."""
    one = _one_coordinate(model)
    if at == "tendons":
        for t, joints, _ in _tendons(model):
            bad = [int(j) for j in joints if not (0 <= j < model.joint_count) or one[j] < 0]
            if bad:
                raise NotImplementedError(
                    f"SolverUIPC: MuJoCo's fixed tendon {t} runs over joint {bad[0]}, which is no revolute or prismatic "
                    "joint; remove it from the tendon. SolverUIPC takes the coordinates of revolute and prismatic joints "
                    "(and of D6 joints of one axis) only."
                )
        mujoco = getattr(model, "mujoco", None)
        if mujoco is not None and model.custom_frequency_counts.get("mujoco:tendon", 0):
            margin = mujoco.tendon_margin.numpy()
            if np.any(margin != 0.0):
                t = int(np.flatnonzero(margin != 0.0)[0])
                raise NotImplementedError(
                    f"SolverUIPC: MuJoCo's tendon {t} has a limit margin of {float(margin[t]):g}; set it to 0. SolverUIPC's "
                    "limit acts from the bound on, as a joint's does."
                )
        n_tendons = model.custom_frequency_counts.get("mujoco:tendon", 0)
        kind = mujoco.tendon_type.numpy() if mujoco is not None and n_tendons else np.zeros(0, np.int32)
        for a, t in _tendon_actuators(model):
            if not 0 <= t < n_tendons:
                raise NotImplementedError(
                    f"SolverUIPC: MuJoCo's actuator {a} drives the tendon {t}, which the model does not have; name one "
                    "of its tendons."
                )
            if int(kind[t]) != 1:
                raise NotImplementedError(
                    f"SolverUIPC: MuJoCo's actuator {a} drives the fixed tendon {t}; remove it. SolverUIPC's actuators "
                    "drive spatial tendons only (the ``tendons`` module)."
                )
    if at == "constraints":
        count = _coordinates(model)
        for f, r, _, _, row in _mimics(model):
            for role, j in (("follower", f), ("reference", r)):
                name = JointType(int(model.joint_type.numpy()[j])).name
                if row >= 0 and one[j] < 0:
                    raise NotImplementedError(
                        f"SolverUIPC: the {role} of the mimic constraint row {row} is the {name} joint {j}, which has "
                        "more or other coordinates than one angle or one distance; mimic revolute and prismatic joints "
                        "(or D6 joints of one axis) by a row, or use joint_mimic_joint. SolverUIPC holds a mimic row "
                        "of one coordinate."
                    )
                if row < 0 and count[j] < 1:
                    raise NotImplementedError(
                        f"SolverUIPC: the {role} of the mimic joint {f} is the {name} joint {j}, which has no coordinates "
                        "SolverUIPC holds; mimic revolute, prismatic and D6 joints of an axis."
                    )
            if row < 0 and count[f] != count[r]:
                raise NotImplementedError(
                    f"SolverUIPC: the mimic joint {f} has {int(count[f])} coordinates and its reference, joint {r}, "
                    f"{int(count[r])}; mimic a joint of as many coordinates. SolverUIPC holds a mimic relation "
                    "componentwise."
                )


def held_equality_rows(model: Model) -> np.ndarray:
    """Per row of ``model.mujoco``'s equality constraints, whether this module holds it: a JOINT row that Newton's
    importers turned into a row of ``constraint_mimic_*`` (target kind MIMIC) and that repeats it, the same two whole
    joints (follower ``joint1``, reference ``joint2``) and the same linear coefficients (``polycoef`` = ``coef0``,
    ``coef1`` and no term of higher order), while that mimic row is enabled. Any other JOINT row, a polynomial of
    higher order or other coefficients among them, is not held (``solver_uipc._unprojected_equality_rows``)."""
    mujoco = getattr(model, "mujoco", None)
    count = int(getattr(mujoco, "equality_constraint_count", 0) or 0) if mujoco is not None else 0
    held = np.zeros(count, bool)
    rows = int(model.constraint_mimic_count)
    if count == 0 or rows == 0:
        return held
    kind, target = mujoco.equality_constraint_type.numpy(), mujoco.equality_constraint_target.numpy()
    target_kind = mujoco.equality_constraint_target_kind.numpy()
    joint1, joint2 = mujoco.equality_constraint_joint1.numpy(), mujoco.equality_constraint_joint2.numpy()
    dof1, dof2 = mujoco.equality_constraint_joint1_dof.numpy(), mujoco.equality_constraint_joint2_dof.numpy()
    polycoef = mujoco.equality_constraint_polycoef.numpy()
    follower, reference = model.constraint_mimic_joint0.numpy(), model.constraint_mimic_joint1.numpy()
    coef0, coef1 = model.constraint_mimic_coef0.numpy(), model.constraint_mimic_coef1.numpy()
    enabled = model.constraint_mimic_enabled.numpy()
    qd_start = model.joint_qd_start.numpy()
    for e in np.flatnonzero((kind == int(EqType.JOINT)) & (target_kind == int(MjcEqualityTargetKind.MIMIC))):
        m = int(target[e])
        if not (0 <= m < rows and enabled[m]):
            continue
        j1, j2 = int(joint1[e]), int(joint2[e])
        whole = all(d in (-1, int(qd_start[j])) for d, j in ((int(dof1[e]), j1), (int(dof2[e]), j2)) if j >= 0)
        held[e] = (
            whole
            and (j1, j2) == (int(follower[m]), int(reference[m]))
            and polycoef[e][0] == coef0[m]
            and polycoef[e][1] == coef1[m]
            and not np.any(polycoef[e][2:])
        )
    return held


# ================================================================================================ the solve's items
@dataclass
class _Plan:
    """The coordinate terms of a solve (``solver._features.joint_terms.plan``, None for a model without any).

    Per item: its terms (``items``, ``CoordinateTerms``' form: the d6 module's element of a joint and a coordinate of
    it), its
    coefficients as the terms are made with them (``values``), and the joints whose ``joint_enabled`` and the row of
    ``constraint_mimic_*`` whose ``constraint_mimic_enabled`` a step takes (``gate``, -1 for none). Per term its joint
    (``joints``). ``terms``: the ``CoordinateTerms`` of the solve's engine."""

    items: list
    joints: np.ndarray
    values: dict
    gate: wp.array
    terms: object = None


def has_friction(model: Model) -> bool:
    """Whether a degree of freedom of any joint, of whatever kind, has a ``joint_friction`` other than 0, or one of
    MuJoCo's tendons, fixed or spatial, a friction loss: a model whose default Newton tolerances are lowered
    (``solver_uipc._newton_tolerances``)."""
    if model.joint_dof_count and model.joint_friction is not None and np.any(model.joint_friction.numpy() != 0.0):
        return True
    return bool(_tendons(model)) and bool(np.any(model.mujoco.tendon_frictionloss.numpy() != 0.0))


def _signature(model: Model) -> tuple:
    """What the solve is built from here: the mimic relations' joints and the tendons' joints and coefficients, and
    whether the model has friction (the Newton tolerances). A change of it builds the solve again (``notify``)."""
    mimics = tuple((f, r, row) for f, r, _, _, row in _mimics(model))
    tendons = tuple((t, tuple(j.tolist()), tuple(c.tolist())) for t, j, c in _tendons(model))
    return mimics, tendons, has_friction(model)


def _inverse_weights(model: Model, tendons: list) -> np.ndarray:
    """MuJoCo's ``tendon_invweight0`` of every fixed tendon, ``coef^T H^-1 coef`` with the joint-space inertia ``H``
    of its articulation at ``model.joint_q`` (armature included, ``newton.eval_mass_matrix``); 0 for a tendon over
    joints of no articulation or of two."""
    out = np.zeros(len(tendons))
    if not tendons or model.articulation_count == 0:
        return out
    _, H = eval_fk_and_mass_matrix(model)
    articulation = model.joint_articulation.numpy()
    start = model.articulation_start.numpy()
    qd_start = model.joint_qd_start.numpy()
    for k, (_, joints, coef) in enumerate(tendons):
        arts = {int(articulation[j]) for j in joints}
        if len(arts) != 1 or -1 in arts:
            continue
        a = arts.pop()
        first = int(qd_start[start[a]])
        n = int(qd_start[start[a + 1]]) - first
        c = np.zeros(n)
        for j, cj in zip(joints, coef, strict=True):
            c[int(qd_start[j]) - first] += cj
        out[k] = float(c @ np.linalg.solve(H[a, :n, :n], c))
    return out


def _tendon_limits(model: Model, tendons: list) -> tuple[np.ndarray, np.ndarray]:
    """The force-space stiffness and damping of every fixed tendon's limit: its ``tendon_limit_ke`` and
    ``tendon_limit_kd`` when they are given in force space, else from its solref ``(T, zeta)`` and the width ``d_max``
    of its solimp as Newton's MuJoCo solver reports them, ``1 / (T^2 zeta^2 w)`` and ``2 / (T w)`` with ``w = invweight
    (1 - d_max)``."""
    mujoco = model.mujoco
    mode = mujoco.tendon_solref_limit_mode.numpy()
    ke, kd = mujoco.tendon_limit_ke.numpy().astype(np.float64), mujoco.tendon_limit_kd.numpy().astype(np.float64)
    solref, solimp = mujoco.tendon_solref_limit.numpy().astype(np.float64), mujoco.tendon_solimp_limit.numpy()
    invweight = _inverse_weights(model, tendons)
    out_ke, out_kd = np.zeros(len(tendons)), np.zeros(len(tendons))
    for k, (t, _, _) in enumerate(tendons):
        if int(mode[t]) == _SOLREF_FORCE_SPACE:
            out_ke[k], out_kd[k] = ke[t], kd[t]
            continue
        T, zeta = solref[t] if (solref[t] > 0.0).all() else _DEFAULT_SOLREF
        out_ke[k], out_kd[k] = solref_to_gains(float(T), float(zeta), float(solimp[t][1]), float(invweight[k]))
    return out_ke, out_kd


def _make_plan(solver: SolverUIPC) -> _Plan | None:
    """The items of the model's mimic relations and fixed tendons (``_Plan``), or None for none."""
    model = solver.model
    if model.joint_count == 0:
        return None
    element = d6.element_of(solver)
    q0 = model.joint_q.numpy().astype(np.float64)
    q_start = model.joint_q_start.numpy()
    items, joints, values, gate = [], [], [], []

    def term(j: int, c: float, k: int = 0):
        joints.append(j)
        return int(element[j]), k, c

    def item(terms: list, gates=(-1, -1, -1), **coefficients):
        items.append(terms)
        values.append(coefficients)
        gate.append(gates)

    count, ratio = _coordinates(model), solver._joint_strength_ratio
    for f, r, c0, c1, row in _mimics(model):
        for k in range(1 if row >= 0 else int(count[f])):  # componentwise; a row of one coordinate
            item([term(f, 1.0, k), term(r, -c1, k)], (f, r, row), offset=-c0, strength_ratio=ratio)
    tendons = [t for t in _tendons(model) if len(t[1])]
    if tendons:
        mujoco = model.mujoco
        stiffness, damping = mujoco.tendon_stiffness.numpy(), mujoco.tendon_damping.numpy()
        friction, armature = mujoco.tendon_frictionloss.numpy(), mujoco.tendon_armature.numpy()
        length, limited, bounds = (
            mujoco.tendon_springlength.numpy(),
            mujoco.tendon_limited.numpy(),
            mujoco.tendon_range.numpy(),
        )
        limit_ke, limit_kd = _tendon_limits(model, tendons)
        damped = True
        for k, (t, tj, coef) in enumerate(tendons):
            # SolverMuJoCo's reading of the spring length: -1 first, the length at the model's coordinates; a pair in
            # order, a band; else one length
            lo, hi = (float(v) for v in length[t])
            if lo == -1.0:
                lo = hi = float(sum(c * q0[q_start[j]] for j, c in zip(tj, coef, strict=True)))
            elif hi < lo:
                hi = lo
            on_limit = int(limited[t]) == 1 or (int(limited[t]) == 2 and bounds[t][0] < bounds[t][1])
            item(
                [term(int(j), float(c)) for j, c in zip(tj, coef, strict=True)],
                stiffness=float(stiffness[t]), rest_lower=min(lo, hi), rest_upper=max(lo, hi),
                damping=float(damping[t]), armature=float(armature[t]), friction=float(friction[t]),
                limit_lower=float(bounds[t][0]) if on_limit else -np.inf,
                limit_upper=float(bounds[t][1]) if on_limit else np.inf,
                limit_ke=float(limit_ke[k]) if on_limit else 0.0,
                limit_kd=float(limit_kd[k]) if on_limit and damped else 0.0,
            )  # fmt: skip
    if not items:
        return None
    defaults = {"limit_lower": -np.inf, "limit_upper": np.inf}
    names = ("offset", "strength_ratio", "stiffness", "rest_lower", "rest_upper", "limit_lower", "limit_upper",
             "limit_ke", "limit_kd", "damping", "armature", "friction")  # fmt: skip
    table = {name: np.array([v.get(name, defaults.get(name, 0.0)) for v in values]) for name in names}
    return _Plan(
        items=items, joints=np.asarray(joints, np.int64), values=table,
        gate=wp.array(np.asarray(gate, np.int32), dtype=wp.vec3i, device=model.device),
    )  # fmt: skip


@dataclass
class _State:
    """What the module keeps of a solve (``solver._features.joint_terms``): the plan of its coordinate terms (None for
    a model without any) and what the plan was made of (``_signature``)."""

    plan: _Plan | None
    signature: tuple


def _plan(solver: SolverUIPC) -> _Plan | None:
    """The plan of the solve's coordinate terms, None for a solve without any or not built."""
    state = solver._features.joint_terms
    return None if state is None else state.plan


def build(solver: SolverUIPC, scene) -> None:
    """The items of the model's mimic relations and fixed tendons (``_Plan``), when the solve is built (after the d6
    module's, whose joints they combine)."""
    solver._features.joint_terms = _State(_make_plan(solver), _signature(solver.model))


def engine_inputs(solver: SolverUIPC, inputs: dict) -> None:
    """The coordinate terms of the plan, made over the d6 module's group of ``inputs`` and appended to its element
    groups after it."""
    plan = _plan(solver)
    if plan is None:
        return
    from uipc_warp.ext.coordinate_terms import CoordinateTerms  # noqa: PLC0415 (libuipc-warp is imported lazily)

    plan.terms = CoordinateTerms(solver._features.d6.group, plan.items, **plan.values)
    inputs["elements"] += plan.terms.groups


def parent_terms(solver: SolverUIPC, engine) -> list:
    """The terms' group of ``engine`` whose elements are the items' forces through each joint, with the joint of every
    element, for ``BODY_PARENT_F``."""
    plan = _plan(solver)
    if plan is None or plan.terms is None:
        return []
    group = plan.terms.groups[0]
    if not any(g is group for g in engine.elements):
        return []
    return [(group, plan.joints)]


@wp.kernel
def _write_terms(
    gate: wp.array[wp.vec3i],
    joint_enabled: wp.array[wp.bool],
    mimic_enabled: wp.array[wp.bool],
    on: wp.array[wp.int32],
):
    """Whether item ``i`` acts in the step: its joints' ``joint_enabled`` and its mimic row's
    ``constraint_mimic_enabled``."""
    i = wp.tid()
    g = gate[i]
    act = True
    for k in range(2):
        if g[k] >= 0:
            act = act and joint_enabled[g[k]]
    if g[2] >= 0 and mimic_enabled:
        act = act and mimic_enabled[g[2]]
    on[i] = wp.where(act, 1, 0)


def prepare(solver: SolverUIPC, state_in: State, control: Control, dt: float) -> None:
    """Whether the items act in the step (``_write_terms``), on the device."""
    plan = _plan(solver)
    if plan is None:
        return
    model = solver.model
    wp.launch(
        _write_terms,
        len(plan.items),
        inputs=[
            plan.gate,
            model.joint_enabled,
            model.constraint_mimic_enabled if model.constraint_mimic_count else None,
        ],
        outputs=[plan.terms.on],
        device=model.device,
    )


def masses_changed(solver: SolverUIPC, mass: np.ndarray) -> None:
    """New masses give the mimic relations new penalties (``CoordinateTerms.set_body_masses``)."""
    plan = _plan(solver)
    if plan is not None and plan.terms is not None:
        plan.terms.set_body_masses(mass[: len(plan.terms.d6.body_moving)])


def notify(solver: SolverUIPC, flags: ModelFlags | int) -> bool:
    """Whether the solve must be built again: when the mimic relations or the fixed tendons have changed which joints
    they hold, or the model has gained or lost friction. New coefficients of the mimic relations and the tendons
    (``CONSTRAINT_PROPERTIES``, ``TENDON_PROPERTIES``), and new inertias or joint armatures/reference poses that
    change fixed-tendon solref limit stiffnesses (``BODY_INERTIAL_PROPERTIES``, ``JOINT_DOF_INERTIAL_PROPERTIES``,
    ``JOINT_DOF_PROPERTIES``, ``JOINT_REFERENCE_POSE_PROPERTIES``), are written into the terms in place (and mimic
    penalties for new masses by ``masses_changed``)."""
    plan = _plan(solver)
    joints = (
        ModelFlags.JOINT_PROPERTIES
        | ModelFlags.JOINT_DOF_PROPERTIES
        | ModelFlags.JOINT_DOF_FORCE_PROPERTIES
        | ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES
        | ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES
    )
    values = ModelFlags.CONSTRAINT_PROPERTIES | ModelFlags.TENDON_PROPERTIES | ModelFlags.BODY_INERTIAL_PROPERTIES
    if not flags & (joints | values):
        return False
    if solver._features.joint_terms.signature != _signature(solver.model):
        return True
    if plan is None or plan.terms is None:
        return False
    now = _make_plan(solver)
    plan.items, plan.values = now.items, now.values
    v, terms = now.values, plan.terms
    for name in ("offset", "stiffness", "rest_lower", "rest_upper", "limit_lower", "limit_upper", "limit_ke",
                 "limit_kd", "damping", "armature", "friction"):  # fmt: skip
        getattr(terms, name).assign(v[name])
    terms.coefficient.assign(np.array([c for item in now.items for _, _, c in item], np.float64))
    return False
