# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""MuJoCo's spatial tendons (:ref:`uipc-spatial-tendons`).

A spatial tendon of MuJoCo (``model.mujoco.tendon_*`` of type 1, which :func:`newton.solvers.mujoco.add_tendon_spatial`
and the MJCF and USD importers write) is a path through sites, around spheres and cylinders between two sites, and over
pulleys that divide the length of the branch after them. SolverUIPC gives every such tendon to libuipc-warp's spatial
tendons (``uipc_warp.ext.tendons.SpatialTendons``), whose length and moment arms are MuJoCo's, with the forces it gives
a fixed tendon (``joint_terms``): the stiffness toward the spring length (a band where the pair differs, the length at
the model's pose for -1), the damping, the armature, the friction loss, and the limit as SolverUIPC takes a joint's. The
limit's stiffness is ``tendon_limit_ke`` where it is given in force space, else what Newton's MuJoCo solver makes of
``solreflimit`` and ``solimplimit`` with the tendon's inverse weight ``J H^-1 J^T`` at the model's pose (``J`` the
tendon's moment arms in joint space, ``H`` the joint-space inertia), and the limit's damping acts past a bound. A site or a shape of body -1 is a point of the world.

A MuJoCo actuator that drives a spatial tendon (``actuator_trntype`` TENDON) gives it, every step, the force MuJoCo's
actuator gives its length ``g L`` (``g`` the gear's first entry): ``g (gain u + b_0 + b_1 g L + b_2 g L')``, ``u`` the
control ``control.mujoco.ctrl`` clamped to ``ctrlrange`` where it is limited, ``b`` the bias's coefficients. Its parts
are the tendon's drive ``-g^2 b_1`` toward the length where they cancel, its force where ``b_1`` is 0, and the damping
``-g^2 b_2`` added to the tendon's own (``_write_actuators``): a position actuator's ``kp`` and ``kv``, a motor's gain.

Newton's own tendons (``ModelBuilder.add_tendon``) are ``routed_tendons``'. Refused, each with its reason: a spatial
tendon that wraps a shape other than a sphere or a cylinder, whose path MuJoCo's compiler refuses, or whose side site
lies inside the shape it wraps at the model's pose, where MuJoCo wraps inside the shape; an actuator on a spatial
tendon with activation dynamics, a gain that depends on the length or its rate, a bias other than an affine one or one
that pushes the length away from where it cancels (``b_1`` above 0: no convex potential), a damping ratio (``b_2``
above 0, MuJoCo's ``dampratio``), a force range, a damping or armature of its own, or control from joint targets.
``joint_terms`` refuses an actuator that drives a fixed tendon and a limit margin other than 0, of every tendon. A
spatial tendon whose sites and shapes are all of the world has a constant length and so no force, as in MuJoCo, and
gets no term (nor do its actuators). The hooks are those of ``features`` (its docstring).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import warp as wp

import newton
from newton import GeoType, ModelFlags, ShapeFlags

from ..rotations import _quat_to_matrix_np
from ._solref import _DEFAULT_SOLREF, _SOLREF_FORCE_SPACE, eval_fk_and_mass_matrix, solref_to_gains
from .joint_terms import _tendon_actuators

if TYPE_CHECKING:
    from newton import Control, Model, State

    from ..solver_uipc import SolverUIPC
    from . import FeatureOptions

# MuJoCo's kinds of path entries (mujoco:tendon_wrap_type), and the shapes it wraps a tendon around
_SITE, _GEOM, _PULLEY = 0, 1, 2
_SHAPES = (int(GeoType.SPHERE), int(GeoType.CYLINDER))
# the MuJoCo actuators a spatial tendon takes (newton/_src/solvers/mujoco/enums.py and SolverMuJoCo.CtrlSource): no
# activation dynamics, a fixed gain (or an affine one of no slopes), an affine bias or none, the control of
# control.mujoco.ctrl
_DYN_NONE = 0
_GAIN_FIXED, _GAIN_AFFINE = 0, 1
_BIAS_NONE, _BIAS_AFFINE = 0, 1
_CTRL_DIRECT = 1


def _spatial(model: Model) -> list[tuple[int, list | None]]:
    """MuJoCo's spatial tendons of ``model`` as ``(tendon, entries)``, every entry of its path ``(kind, shape, side
    site, divisor)``; None for a path whose entries lie outside the model's."""
    mujoco = getattr(model, "mujoco", None)
    if (
        mujoco is None
        or model.custom_frequency_counts.get("mujoco:tendon", 0) == 0
        or not hasattr(mujoco, "tendon_type")
    ):
        return []
    spatial = np.flatnonzero(mujoco.tendon_type.numpy() == 1)
    if not len(spatial):
        return []
    n_wraps = model.custom_frequency_counts.get("mujoco:tendon_wrap", 0)
    adr, num = mujoco.tendon_wrap_adr.numpy(), mujoco.tendon_wrap_num.numpy()
    kind, shape = mujoco.tendon_wrap_type.numpy(), mujoco.tendon_wrap_shape.numpy()
    side, prm = mujoco.tendon_wrap_sidesite.numpy(), mujoco.tendon_wrap_prm.numpy()
    out = []
    for t in spatial:
        first, count = int(adr[t]), int(num[t])
        if first < 0 or count < 0 or first + count > n_wraps:
            out.append((int(t), None))
            continue
        rows = range(first, first + count)
        out.append((int(t), [(int(kind[w]), int(shape[w]), int(side[w]), float(prm[w])) for w in rows]))
    return out


def _poses(model: Model) -> np.ndarray:
    """The bodies' poses (p, q) at the model's pose: ``body_q``, an articulation's links by forward kinematics of
    ``joint_q``."""
    state = model.state()
    if model.articulation_count:
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    return state.body_q.numpy().astype(np.float64)


def _world_point(poses: np.ndarray, body: int, point: np.ndarray) -> np.ndarray:
    """A point of a body's frame in the world (a point of the world for body -1)."""
    if body < 0:
        return point
    return poses[body, :3] + _quat_to_matrix_np(poses[body, 3:7]) @ point


def _actuator_fault(mujoco, a: int) -> str | None:
    """What SolverUIPC cannot give a spatial tendon of the MuJoCo actuator ``a`` of ``mujoco`` (``model.mujoco``), as
    the end of a sentence, or None."""

    def value(name: str, default=0):
        array = getattr(mujoco, name, None)
        return default if array is None else array.numpy()[a]

    gain, bias = value("actuator_gainprm", np.zeros(10)), value("actuator_biasprm", np.zeros(10))
    gaintype, biastype = int(value("actuator_gaintype")), int(value("actuator_biastype"))
    forcelimited = int(value("actuator_forcelimited"))
    if int(value("actuator_dyntype")) != _DYN_NONE:
        return f"has activation dynamics (dyntype {int(value('actuator_dyntype'))}); give it none"
    if gaintype not in (_GAIN_FIXED, _GAIN_AFFINE) or (gaintype == _GAIN_AFFINE and (gain[1] != 0.0 or gain[2] != 0.0)):
        return f"has a gain of type {gaintype} that depends on the length or its rate; give it a fixed gain"
    if biastype not in (_BIAS_NONE, _BIAS_AFFINE):
        return f"has a bias of type {biastype}; give it an affine bias or none"
    if biastype == _BIAS_AFFINE and bias[1] > 0.0:
        return (
            f"has a bias coefficient of the length of {float(bias[1]):g}, which pushes the length away from where the "
            "force cancels and has no convex energy; make it 0 or negative, as a position actuator's -kp is"
        )
    if biastype == _BIAS_AFFINE and bias[2] > 0.0:
        return (
            f"has a bias coefficient of the rate of {float(bias[2]):g}, a damping ratio (dampratio) that MuJoCo "
            "resolves from the inertia it drives; give the actuator a kv instead"
        )
    if forcelimited == 1 or (forcelimited == 2 and int(value("actuator_has_forcerange"))):
        return "has a force range; remove it"
    if value("actuator_damping", 0.0) != 0.0 or np.any(value("actuator_dampingpoly", np.zeros(2)) != 0.0):
        return "has a damping of its own; put it on the tendon (its damping) instead"
    if value("actuator_armature", 0.0) != 0.0:
        return "has an armature of its own; put it on the tendon (its armature) instead"
    if int(value("ctrl_source", _CTRL_DIRECT)) != _CTRL_DIRECT:
        return "takes its control from joint targets; give it the control of control.mujoco.ctrl"
    return None


def check(model: Model, options: FeatureOptions, at: str) -> None:
    """``NotImplementedError`` (``"tendons"``) for MuJoCo's spatial tendons SolverUIPC cannot hold: a path entry outside
    the model's, a path MuJoCo's compiler refuses, a shape that is no site where a site is named or a site where a shape
    is, a wrap around a shape other than a sphere or a cylinder, and a side site inside the shape it chooses the side of
    at the model's pose (MuJoCo's inside wrap); and for an actuator of one that SolverUIPC cannot give it
    (``_actuator_fault``)."""
    if at != "tendons":
        return
    mujoco = getattr(model, "mujoco", None)
    n_tendons = model.custom_frequency_counts.get("mujoco:tendon", 0)
    for a, t in _tendon_actuators(model):
        if 0 <= t < n_tendons and int(mujoco.tendon_type.numpy()[t]) == 1:
            fault = _actuator_fault(mujoco, a)
            if fault is not None:
                raise NotImplementedError(
                    f"SolverUIPC: MuJoCo's actuator {a}, which drives the spatial tendon {t}, {fault}. SolverUIPC gives "
                    "a spatial tendon the force of an actuator of a fixed gain and an affine bias, as a convex "
                    "potential of its length."
                )
    spatial = _spatial(model)
    if not spatial:
        return
    from uipc_warp.ext.tendons import check_path  # noqa: PLC0415 (libuipc-warp is imported lazily)

    shape_type, shape_body = model.shape_type.numpy(), model.shape_body.numpy()
    site = (model.shape_flags.numpy() & int(ShapeFlags.SITE)) != 0
    xform = model.shape_transform.numpy().astype(np.float64)
    radius = model.shape_scale.numpy().astype(np.float64)[:, 0]
    poses = None
    for t, entries in spatial:
        if entries is None:
            n = model.custom_frequency_counts.get("mujoco:tendon_wrap", 0)
            raise NotImplementedError(
                f"SolverUIPC: MuJoCo's spatial tendon {t} names path entries outside the model's {n}; give it its own "
                "entries (mujoco:tendon_wrap_adr and tendon_wrap_num)."
            )
        spec = []
        for w, (kind, shape, _side, divisor) in enumerate(entries):
            if kind == _SITE:
                spec.append(("site",))
            elif kind == _GEOM:
                cyl = 0 <= shape < model.shape_count and int(shape_type[shape]) == int(GeoType.CYLINDER)
                spec.append(("cylinder",) if cyl else ("sphere",))
            elif kind == _PULLEY:
                spec.append(("pulley", divisor))
            else:
                raise NotImplementedError(
                    f"SolverUIPC: MuJoCo's spatial tendon {t} has an entry of the unknown kind {kind} at path entry {w}."
                )
        try:
            check_path(spec, tendon=t)
        except ValueError as exc:
            detail = exc.args[0].removeprefix("SpatialTendons: ")
            raise NotImplementedError(f"SolverUIPC: MuJoCo's spatial {detail}") from exc
        for w, (kind, shape, side, _) in enumerate(entries):
            if kind == _PULLEY:
                continue
            wants_site = kind == _SITE
            if not (0 <= shape < model.shape_count and site[shape] == wants_site):
                raise NotImplementedError(
                    f"SolverUIPC: MuJoCo's spatial tendon {t} names shape {shape} at path entry {w}, which is no "
                    f"{'site' if wants_site else 'shape other than a site'} of the model; name one."
                )
            if kind == _GEOM and not (side == -1 or (0 <= side < model.shape_count and site[side])):
                raise NotImplementedError(
                    f"SolverUIPC: MuJoCo's spatial tendon {t} has the side site {side} at path entry {w}, which is no "
                    "site of the model; name one, or -1 for none."
                )
            if kind == _GEOM and int(shape_type[shape]) not in _SHAPES:
                raise NotImplementedError(
                    f"SolverUIPC: MuJoCo's spatial tendon {t} wraps shape {shape}, a {GeoType(int(shape_type[shape])).name}; "
                    "wrap it around a sphere or a cylinder. MuJoCo wraps tendons around spheres and cylinders only."
                )
            if kind == _GEOM and side >= 0:
                if poses is None:
                    poses = _poses(model)
                centre = _world_point(poses, int(shape_body[shape]), xform[shape, :3])
                where = _world_point(poses, int(shape_body[side]), xform[side, :3])
                if np.linalg.norm(where - centre) < radius[shape]:
                    raise NotImplementedError(
                        f"SolverUIPC: MuJoCo's spatial tendon {t} has its side site {side} inside the shape {shape} it "
                        "wraps (an inside wrap); move the side site outside the shape. SolverUIPC wraps tendons around "
                        "the outside of a shape only."
                    )


# ================================================================================================ the solve's tendons
@dataclass
class _Actuators:
    """The MuJoCo actuators that drive a plan's tendons, on the device: per tendon ``k`` its actuators' rows
    ``start[k]:start[k + 1]``; per row the actuator (its entry of ``control.mujoco.ctrl``), its gear ``g`` (the first
    entry), its gain, its bias's three coefficients (0 for none), and whether its control is clamped to
    ``[lower, upper]``; per tendon its own damping (``damping``), to which the actuators' rate gains add. ``zeros``: the
    control of a step whose control has none."""

    start: wp.array
    actuator: wp.array
    gear: wp.array
    gain: wp.array
    bias: wp.array
    limited: wp.array
    lower: wp.array
    upper: wp.array
    damping: wp.array
    zeros: wp.array

    def assign(self, other: _Actuators) -> None:
        """``other``'s values into these arrays, in place (the arrays captured steps read)."""
        for name in ("start", "actuator", "gear", "gain", "bias", "limited", "lower", "upper", "damping"):
            wp.copy(getattr(self, name), getattr(other, name))


def _make_actuators(model: Model, rows: np.ndarray, damping: np.ndarray) -> _Actuators | None:
    """The actuators that drive the tendons of ``rows`` (``_Actuators``, ``damping`` the tendons' own), None for none.
    ``check`` has refused the actuators these arrays cannot hold."""
    index = {int(t): k for k, t in enumerate(rows)}
    driving = sorted((index[t], a) for a, t in _tendon_actuators(model) if t in index)
    if not driving:
        return None
    mujoco = model.mujoco
    acts = np.asarray([a for _, a in driving], np.int64)
    counts = np.bincount([k for k, _ in driving], minlength=len(rows))
    gain = mujoco.actuator_gainprm.numpy().astype(np.float64)[acts, 0]
    bias = np.where((mujoco.actuator_biastype.numpy()[acts] == _BIAS_AFFINE)[:, None],
                    mujoco.actuator_biasprm.numpy().astype(np.float64)[acts, :3], 0.0)  # fmt: skip
    flag = mujoco.actuator_ctrllimited.numpy()[acts]
    limited = (flag == 1) | ((flag == 2) & (mujoco.actuator_has_ctrlrange.numpy()[acts] != 0))
    ctrlrange = mujoco.actuator_ctrlrange.numpy().astype(np.float64)[acts]
    device = model.device

    def f64(a):
        return wp.array(np.asarray(a, np.float64), dtype=wp.float64, device=device)

    def i32(a):
        return wp.array(np.asarray(a, np.int32), dtype=wp.int32, device=device)

    n_controls = model.custom_frequency_counts.get("mujoco:actuator", 0)
    return _Actuators(
        start=i32(np.concatenate([[0], np.cumsum(counts)])), actuator=i32(acts),
        gear=f64(mujoco.actuator_gear.numpy().astype(np.float64)[acts, 0]), gain=f64(gain),
        bias=wp.array(bias, dtype=wp.vec3d, device=device), limited=i32(limited), lower=f64(ctrlrange[:, 0]),
        upper=f64(ctrlrange[:, 1]), damping=f64(damping), zeros=wp.zeros(n_controls, dtype=wp.float32, device=device),
    )  # fmt: skip


@dataclass
class _Plan:
    """The spatial tendons of a solve (``solver._features.tendons.plan``, None for a model without any).

    ``rows``: the tendons' rows of ``model.mujoco.tendon_*``; ``paths``: their paths as ``SpatialTendons`` takes them;
    ``values``: the coefficients they are made with; ``measured``: per tendon, whether its spring length is its length at
    the model's pose (-1); ``solref``: per tendon, ``(T, zeta, d_max)`` of a limit given in MuJoCo's solref mode, else
    None; ``ke``, ``kd``: per tendon the stiffness [N/m] and damping [N s/m] of a limit given in force space (0 for
    none); ``actuators``: the MuJoCo actuators that drive the tendons (``_Actuators``), None for none; ``tendons``: the
    ``SpatialTendons`` of the solve's engine; ``x0``: the scene's positions when the solve was built, the model's
    pose."""

    rows: np.ndarray
    paths: list
    values: dict
    measured: np.ndarray
    solref: list
    ke: np.ndarray
    kd: np.ndarray
    actuators: _Actuators | None = None
    tendons: object = None
    x0: np.ndarray | None = None


def _make_plan(solver: SolverUIPC) -> _Plan | None:
    """The paths and coefficients of the model's spatial tendons (``_Plan``), without what the model's pose gives (the
    spring lengths of -1, the limits' stiffness from solref; ``_measure``), or None for none."""
    model = solver.model
    spatial = [(t, entries) for t, entries in _spatial(model) if entries]
    if not spatial:
        return None
    shape_type, shape_body = model.shape_type.numpy(), model.shape_body.numpy()
    xform = model.shape_transform.numpy().astype(np.float64)
    radius = model.shape_scale.numpy().astype(np.float64)[:, 0]
    paths, rows = [], []
    for t, entries in spatial:
        path = []
        for kind, shape, side, divisor in entries:
            if kind == _PULLEY:
                path.append(("pulley", divisor))
                continue
            body, point = int(shape_body[shape]), tuple(xform[shape, :3])
            if kind == _SITE:
                path.append(("site", body, point))
                continue
            sd = None if side < 0 else (int(shape_body[side]), tuple(xform[side, :3]))
            if int(shape_type[shape]) == int(GeoType.SPHERE):
                path.append(("sphere", body, point, float(radius[shape]), sd))
            else:  # a cylinder's axis is its frame's z
                axis = tuple(_quat_to_matrix_np(xform[shape, 3:7])[:, 2])
                path.append(("cylinder", body, point, axis, float(radius[shape]), sd))
        if all(e[1] < 0 for e in path if e[0] != "pulley"):
            continue  # every point of the world: a constant length, no force (as in MuJoCo)
        paths.append(path)
        rows.append(t)
    if not paths:
        return None
    rows = np.asarray(rows, np.int64)
    mujoco = model.mujoco
    length = mujoco.tendon_springlength.numpy().astype(np.float64)[rows]
    lo, hi = length[:, 0].copy(), length[:, 1].copy()
    # SolverMuJoCo's reading of the spring length: -1 first, the length at the model's pose (_measure); a pair in
    # order, a band; else one length
    measured = lo == -1.0
    hi = np.where(measured, -1.0, np.where(hi < lo, lo, hi))
    limited, bounds = mujoco.tendon_limited.numpy()[rows], mujoco.tendon_range.numpy().astype(np.float64)[rows]
    on_limit = (limited == 1) | ((limited == 2) & (bounds[:, 0] < bounds[:, 1]))
    mode = mujoco.tendon_solref_limit_mode.numpy()[rows]
    ke, kd = (
        mujoco.tendon_limit_ke.numpy().astype(np.float64)[rows],
        mujoco.tendon_limit_kd.numpy().astype(np.float64)[rows],
    )
    solref = mujoco.tendon_solref_limit.numpy().astype(np.float64)[rows]
    solimp = mujoco.tendon_solimp_limit.numpy().astype(np.float64)[rows]
    refs, limit_ke, limit_kd = [], np.zeros(len(rows)), np.zeros(len(rows))
    for k in range(len(rows)):
        ref = None
        if on_limit[k] and int(mode[k]) == _SOLREF_FORCE_SPACE:
            limit_ke[k], limit_kd[k] = ke[k], kd[k]
        elif on_limit[k]:
            T, zeta = solref[k] if (solref[k] > 0.0).all() else _DEFAULT_SOLREF
            ref = (float(T), float(zeta), float(solimp[k][1]))
        refs.append(ref)
    values = {
        "spring": mujoco.tendon_stiffness.numpy().astype(np.float64)[rows],
        "spring_lower": np.minimum(lo, hi),
        "spring_upper": np.maximum(lo, hi),
        "damping": mujoco.tendon_damping.numpy().astype(np.float64)[rows],
        "armature": mujoco.tendon_armature.numpy().astype(np.float64)[rows],
        "friction": mujoco.tendon_frictionloss.numpy().astype(np.float64)[rows],
        "limit_lower": np.where(on_limit, bounds[:, 0], -np.inf),
        "limit_upper": np.where(on_limit, bounds[:, 1], np.inf),
        "limit_ke": np.zeros(len(rows)),
        "limit_kd": np.zeros(len(rows)),
    }
    return _Plan(rows=rows, paths=paths, values=values, measured=measured, solref=refs, ke=limit_ke, kd=limit_kd,
                 actuators=_make_actuators(model, rows, values["damping"]))  # fmt: skip


def _vee(S: np.ndarray) -> np.ndarray:
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


def _inverse_weights(solver: SolverUIPC, bodies: list, gradients: list, x: np.ndarray) -> np.ndarray:
    """Every tendon's inverse weight ``J H^-1 J^T`` at the model's pose, MuJoCo's ``tendon_invweight0``: ``J`` its
    moment arms in the joint space of the articulations its bodies are links of, from its length's gradient on each
    body (``SpatialTendons.measure``: on ``p`` the force, on the rows of ``A`` the torque ``vee(G A^T - A G^T)`` about
    the body's origin) and the links' Jacobians (``newton.eval_jacobian``, of the centre of mass and the angular
    velocity), ``H`` the articulations' inertia (``newton.eval_mass_matrix``, armature included), summed over the
    articulations; 0 for a tendon over no articulation."""
    model = solver.model
    out = np.zeros(len(bodies))
    if model.articulation_count == 0:
        return out
    state, H = eval_fk_and_mass_matrix(model)
    J = newton.eval_jacobian(model, state).numpy().astype(np.float64)
    child, articulation = model.joint_child.numpy(), model.joint_articulation.numpy()
    start, qd_start = model.articulation_start.numpy(), model.joint_qd_start.numpy()
    link = {int(child[j]): (int(articulation[j]), j - int(start[articulation[j]]))
            for j in range(model.joint_count) if articulation[j] >= 0}  # fmt: skip
    com = model.body_com.numpy().astype(np.float64)
    base = solver._scene.layout().body_base
    for k, (tendon_bodies, gradient) in enumerate(zip(bodies, gradients, strict=True)):
        rows = {}
        for b, g in zip(tendon_bodies, gradient, strict=True):
            if int(b) not in link:
                continue
            a, l = link[int(b)]
            n = int(qd_start[start[a + 1]]) - int(qd_start[start[a]])
            A = x[base[b] + 1 : base[b] + 4]
            torque = _vee(g[1:] @ A.T - A @ g[1:].T)
            r = -A @ com[b]  # the body's origin from its centre of mass
            row = g[0] @ J[a, 6 * l : 6 * l + 3, :n] + (torque + np.cross(r, g[0])) @ J[a, 6 * l + 3 : 6 * l + 6, :n]
            rows[a] = rows.get(a, 0.0) + row
        out[k] = sum(float(row @ np.linalg.solve(H[a, : len(row), : len(row)], row)) for a, row in rows.items())
    return out


def _measure(solver: SolverUIPC, plan: _Plan) -> None:
    """What the model's pose gives the plan (``plan.x0``, with ``plan.tendons``): the spring lengths of -1 (MuJoCo's
    length at ``qpos0``) and the stiffness and damping of the limits given in solref mode, ``1 / (T^2 zeta^2 w)`` and
    ``2 / (T w)`` with ``w = invweight (1 - d_max)`` as Newton's MuJoCo solver reports them; the limits' damping as the
    tendons take it."""
    length, gradients = plan.tendons.measure(plan.x0)
    values = plan.values
    values["spring_lower"] = np.where(plan.measured, length, values["spring_lower"])
    values["spring_upper"] = np.where(plan.measured, length, values["spring_upper"])
    ke, kd = plan.ke.copy(), plan.kd.copy()
    if any(ref is not None for ref in plan.solref):
        weights = _inverse_weights(solver, plan.tendons.bodies, gradients, plan.x0)
        for k, ref in enumerate(plan.solref):
            if ref is None:
                continue
            T, zeta, d_max = ref
            ke[k], kd[k] = solref_to_gains(T, zeta, d_max, float(weights[k]))
    values["limit_ke"] = ke
    values["limit_kd"] = kd


def _assign(plan: _Plan) -> None:
    """The plan's coefficients into its tendons' arrays, in place."""
    t, v = plan.tendons, plan.values
    t.spring.assign(v["spring"])
    t.spring_lower.assign(v["spring_lower"])
    t.spring_upper.assign(v["spring_upper"])
    t.damping.assign(v["damping"])
    t.armature.assign(v["armature"])
    t.friction.assign(v["friction"])
    t.limit_lower.assign(v["limit_lower"])
    t.limit_upper.assign(v["limit_upper"])
    t.limit_ke.assign(v["limit_ke"])
    t.limit_kd.assign(v["limit_kd"])
    if plan.actuators is not None:
        plan.actuators.damping.assign(v["damping"])


def _signature(model: Model) -> tuple:
    """What the tendons' paths are made of: their entries, and the bodies, transforms, sizes and types of the shapes they
    name; and which actuators drive which tendons. A change of it builds the solve again (``notify``)."""
    spatial = _spatial(model)
    if not spatial:
        return ()
    shapes = sorted({s for _, entries in spatial if entries for kind, shape, side, _ in entries if kind != _PULLEY
                     for s in (shape, side) if 0 <= s < model.shape_count})  # fmt: skip
    arrays = (model.shape_body, model.shape_transform, model.shape_scale, model.shape_type)
    return (
        tuple((t, None if e is None else tuple(e)) for t, e in spatial),
        *(tuple(a.numpy()[shapes].reshape(-1).tolist()) for a in arrays),
        tuple(_tendon_actuators(model)),
    )


@dataclass
class _State:
    """What the module keeps of a solve (``solver._features.tendons``): the plan of its spatial tendons (None for a
    model without any) and what their paths were made of (``_signature``)."""

    plan: _Plan | None
    signature: tuple


def _plan(solver: SolverUIPC) -> _Plan | None:
    """The plan of the solve's spatial tendons, None for a solve without any or not built."""
    state = solver._features.tendons
    return None if state is None else state.plan


def build(solver: SolverUIPC, scene) -> None:
    """The plan of the model's spatial tendons (``_Plan``) when the solve is built."""
    solver._features.tendons = _State(_make_plan(solver), _signature(solver.model))


def engine_inputs(solver: SolverUIPC, inputs: dict) -> None:
    """The plan's ``SpatialTendons`` for an engine made from the scene, appended to ``inputs``' element groups, with
    what the model's pose (the scene's positions) gives them (``_measure``)."""
    plan = _plan(solver)
    if plan is None:
        return
    from uipc_warp.ext.tendons import SpatialTendons  # noqa: PLC0415 (libuipc-warp is imported lazily)

    plan.tendons = SpatialTendons(solver._scene.layout(), plan.paths, solver.model.device, **plan.values)
    if plan.x0 is None:
        plan.x0 = np.asarray(inputs["x"], np.float64).reshape(-1, 3).copy()
        _measure(solver, plan)
    _assign(plan)
    inputs["elements"] += plan.tendons.groups


@wp.kernel
def _write_actuators(
    start: wp.array[wp.int32],
    actuator: wp.array[wp.int32],
    gear: wp.array[wp.float64],
    gain: wp.array[wp.float64],
    bias: wp.array[wp.vec3d],
    limited: wp.array[wp.int32],
    lower: wp.array[wp.float64],
    upper: wp.array[wp.float64],
    own_damping: wp.array[wp.float64],
    ctrl: wp.array[wp.float32],
    drive: wp.array[wp.float64],
    drive_target: wp.array[wp.float64],
    force: wp.array[wp.float64],
    damping: wp.array[wp.float64],
):
    """The step's drive, force and damping of tendon ``k`` from its actuators: each gives the length ``L`` the force
    ``g (gain u + b_0 + b_1 g L + b_2 g L')``, which sums to ``S - K L - C L'`` with ``S = sum g (gain u + b_0)``,
    ``K = -sum g^2 b_1``, ``C = -sum g^2 b_2``: the drive ``K`` toward ``S / K``, else the force ``S``, and the damping
    ``C`` beside the tendon's own."""
    k = wp.tid()
    S = wp.float64(0.0)
    K = wp.float64(0.0)
    C = wp.float64(0.0)
    for r in range(start[k], start[k + 1]):
        u = wp.float64(ctrl[actuator[r]])
        if limited[r] != 0:
            u = wp.clamp(u, lower[r], upper[r])
        g = gear[r]
        b = bias[r]
        S = S + g * (gain[r] * u + b[0])
        K = K - g * g * b[1]
        C = C - g * g * b[2]
    drive[k] = K
    if K > wp.float64(0.0):
        drive_target[k] = S / K
        force[k] = wp.float64(0.0)
    else:
        drive_target[k] = wp.float64(0.0)
        force[k] = S
    damping[k] = own_damping[k] + C


def prepare(solver: SolverUIPC, state_in: State, control: Control, dt: float) -> None:
    """The actuators' drive, force and damping (``_write_actuators``, from ``control.mujoco.ctrl``), on the device.
    The limits carry physical ``limit_ke`` and ``limit_kd`` directly on ``SpatialTendons`` and need no per-step
    rewrite when ``dt`` changes."""
    plan = _plan(solver)
    if plan is None or plan.actuators is None:
        return
    t, act, device = plan.tendons, plan.actuators, solver.model.device
    ctrl = getattr(getattr(control, "mujoco", None), "ctrl", None)
    wp.launch(_write_actuators, len(plan.rows),
              inputs=[act.start, act.actuator, act.gear, act.gain, act.bias, act.limited, act.lower, act.upper,
                      act.damping, act.zeros if ctrl is None else ctrl],
              outputs=[t.drive, t.drive_target, t.force, t.damping], device=device)  # fmt: skip


def notify(solver: SolverUIPC, flags: ModelFlags | int) -> bool:
    """Whether the solve must be built again: when the tendons' paths, the shapes they name or the actuators that drive
    them have changed. New coefficients (``TENDON_PROPERTIES``), new body masses or joint armatures, which the limits'
    stiffness follows through the inverse weights (``BODY_INERTIAL_PROPERTIES``, ``JOINT_DOF_INERTIAL_PROPERTIES``,
    ``JOINT_DOF_PROPERTIES``), and the actuators' new gains, biases and control ranges (``ACTUATOR_PROPERTIES``) are
    written into the tendons in place."""
    watched = (
        ModelFlags.TENDON_PROPERTIES
        | ModelFlags.SHAPE_PROPERTIES
        | ModelFlags.BODY_INERTIAL_PROPERTIES
        | ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES
        | ModelFlags.JOINT_DOF_PROPERTIES
        | ModelFlags.ACTUATOR_PROPERTIES
    )
    if not flags & watched:
        return False
    state = solver._features.tendons
    if state.signature != _signature(solver.model):
        return True
    plan = state.plan
    if plan is None or plan.tendons is None:
        return False
    now = _make_plan(solver)
    now.tendons, now.x0 = plan.tendons, plan.x0  # the arrays captured steps read
    if plan.actuators is not None:
        plan.actuators.assign(now.actuators)
        now.actuators = plan.actuators
    _measure(solver, now)
    _assign(now)
    state.plan = now
    return False
