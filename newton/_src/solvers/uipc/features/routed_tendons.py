# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Newton's own tendons (:ref:`uipc-routed-tendons`): cables routed over anchors, pinholes and rollers
(:meth:`newton.ModelBuilder.add_tendon`), with capstan friction and dynamic routing.

SolverUIPC gives every tendon to libuipc-warp's routed tendons (``uipc_warp.ext.routed_tendons.RoutedTendons``), a term
of the step's energy: each span a spring that pulls only, of stiffness ``1 / compliance`` (``_COMPLIANCE_FLOOR`` for a
compliance below it, as SolverVBD has it), with its damping; the cable sliding through pinholes and rollers within the
step against capstan friction lagged at the step's start; the material that slides carried from span to span. The
friction's energy is smoothed over a millionth of the cable's stretch, and the term's Hessian is that energy's. A step's
friction acts on the cable's slide since the step's start, so the step's first Newton direction holds the cable fast at
every guide, and on a stiff cable it lies below the step tolerance even where the cable slides: a model with capstan
friction (``has_friction``) takes a second Newton direction in every step (``newton_min_iter``). A guide's
body is the scene's body of the same index, its offset and axis in the body's frame (that of the scene's affine body),
body -1 the world. A dynamic roller joins the route by Newton's test with the solver's ``tendon_activation_tol``.

The solver keeps the attributes SolverXPBD and SolverVBD give for the tendons' state and diagnostics, after every step
(and before the first, at the model's pose): ``tendon_segment_attachment_l`` and ``_r`` (the spans' tangent points in
the world), their ``_local`` points in the bodies' frames, ``tendon_segment_rest_length`` (the spans' material),
``tendon_segment_length``, ``tendon_segment_material_tension`` (``k max(e, 0)``) and
``tendon_segment_damping_tension`` (the damper's force), ``tendon_segment_active`` with its spans' guides
``tendon_segment_active_guide_l`` and ``_r``, ``tendon_segment_guide_l``, ``tendon_guide_active`` and
``tendon_total_cable`` (the cable's material and wrap when the solver was made). The tendons' history follows the
states, as with SolverXPBD: a step writes it to ``state_out`` (``tendon_segment_rest_length``, the attachments' local
points, ``tendon_guide_active``) and takes the history of ``state_in`` where it differs from what the solver wrote, the
tendons' initial state where ``state_in`` has none.

Refused: nothing of the tendons themselves. A tendon whose guides are all of the world has no term (nothing of it
moves): its material stays as made. The hooks are those of ``features`` (its docstring).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import warp as wp

from newton import ModelFlags, TendonGuideFlags, TendonGuideType

if TYPE_CHECKING:
    from newton import Control, Model, State

    from ..solver_uipc import SolverUIPC

# the stiffness of a span of compliance 0 (Newton's inextensible span, which XPBD solves as a constraint): SolverVBD's
# floor of the compliance [m/N]
_COMPLIANCE_FLOOR = 1.0e-8
_KINDS = {int(TendonGuideType.ANCHOR): "anchor", int(TendonGuideType.PINHOLE): "pinhole",
          int(TendonGuideType.ROLLER): "roller"}  # fmt: skip
# the model's arrays a route is made of; a change of them needs a new solver, as with SolverXPBD
_GEOMETRY = (
    "tendon_start",
    "tendon_world",
    "tendon_guide_body",
    "tendon_guide_type",
    "tendon_guide_radius",
    "tendon_guide_orientation",
    "tendon_guide_flags",
    "tendon_guide_offset",
    "tendon_guide_axis",
)


def _routes(model: Model) -> list:
    """The tendons as ``RoutedTendons`` takes them: per tendon its guides, in the bodies' frames."""
    start = model.tendon_start.numpy()
    body, kind = model.tendon_guide_body.numpy(), model.tendon_guide_type.numpy()
    radius, orient = model.tendon_guide_radius.numpy().astype(np.float64), model.tendon_guide_orientation.numpy()
    mu, flags = model.tendon_guide_mu.numpy().astype(np.float64), model.tendon_guide_flags.numpy()
    offset, axis = (
        model.tendon_guide_offset.numpy().astype(np.float64),
        model.tendon_guide_axis.numpy().astype(np.float64),
    )
    routes = []
    for t in range(model.tendon_count):
        route = []
        for g in range(int(start[t]), int(start[t + 1])):
            b, k = int(body[g]), _KINDS[int(kind[g])]
            if k == "anchor":
                route.append(("anchor", b, tuple(offset[g])))
            elif k == "pinhole":
                route.append(("pinhole", b, tuple(offset[g]), float(mu[g])))
            else:
                dynamic = bool(int(flags[g]) & int(TendonGuideFlags.DYNAMIC))
                route.append(("roller", b, tuple(offset[g]), tuple(axis[g]), float(radius[g]), int(orient[g]),
                              float(mu[g]), dynamic))  # fmt: skip
        routes.append(route)
    return routes


def _coefficients(model: Model) -> dict:
    """The spans' stiffness, damping and authored material, checked as SolverXPBD checks them."""
    out = {}
    n = model.tendon_segment_count
    for name, key in (("tendon_segment_compliance", "compliance"), ("tendon_segment_damping", "damping"),
                      ("tendon_segment_rest_length", "rest_length")):  # fmt: skip
        value = getattr(model, name).numpy().astype(np.float64)
        if value.shape != (n,) or not np.isfinite(value).all():
            raise ValueError(f"{name} must contain {n} finite values")
        if key != "rest_length" and (value < 0.0).any():
            raise ValueError(f"{name} must be non-negative")
        out[key] = value
    mu = model.tendon_guide_mu.numpy().astype(np.float64)
    if mu.shape != (model.tendon_guide_count,) or not np.isfinite(mu).all():
        raise ValueError(f"tendon_guide_mu must contain {model.tendon_guide_count} finite values")
    if (mu < 0.0).any():
        raise ValueError("tendon_guide_mu must be non-negative")
    out["mu"] = mu
    out["stiffness"] = 1.0 / np.maximum(out["compliance"], _COMPLIANCE_FLOOR)
    return out


def has_friction(model: Model) -> bool:
    """Whether a pinhole or roller inside a route (where the cable slides) has a ``mu`` other than 0: a model whose
    Newton loop takes a second direction in every step (``newton_min_iter``)."""
    if not model.tendon_count:
        return False
    start, kind = model.tendon_start.numpy(), model.tendon_guide_type.numpy()
    mu = model.tendon_guide_mu.numpy()
    inner = np.zeros(model.tendon_guide_count, bool)
    for t in range(model.tendon_count):
        inner[int(start[t]) + 1 : int(start[t + 1]) - 1] = True
    return bool(np.any(inner & (kind != int(TendonGuideType.ANCHOR)) & (mu != 0.0)))


def newton_min_iter(model: Model, config) -> int:
    """The least Newton iterations of a step of ``model`` under ``config`` (libuipc-warp's ``newton_min_iter``): for a
    model with capstan friction (``has_friction``) libuipc-warp's ``min_newton_iter``, which makes the loop take a second
    direction in every step (1, 2 with AL-IPC contact), else 0, libuipc's. A step's friction acts on the cable's slide
    since the step's start, so its first direction holds the cable fast at every guide; on a stiff cable that direction
    lies below the step tolerance even where the cable slides (two weights of 10 g and 30 g on a cable of 5e7 N/m over
    ``mu = 0.08``, which drop 0.12 m in 0.25 s, moved 6 mm), and the second, computed where every guide grips or slides
    as it does in the step, decides. libuipc-warp refuses an engine with less."""
    if not has_friction(model):
        return 0
    from uipc_warp.ext.routed_tendons import min_newton_iter  # noqa: PLC0415 (libuipc-warp is imported lazily)

    return min_newton_iter(config)


@dataclass
class _State:
    """What the module keeps of a solve (``solver._features.routed_tendons``): the routes and coefficients (``routes``,
    ``values``), every span's tendon and left guide and every guide's tendon on the device, the material and activity
    the solver last wrote to a state (``written_rest``, ``written_active``), the model's route arrays the solve was made
    of (``geometry``), whether it had friction (``has_friction``), and the ``RoutedTendons`` of the last engine made
    from the scene (``tendons``)."""

    routes: list
    values: dict
    seg_tendon: wp.array
    guide_tendon: wp.array
    written_rest: wp.array
    written_active: wp.array
    selected: wp.array
    geometry: dict
    friction: bool = False
    tendons: object = None
    x0: np.ndarray | None = None


def _state(solver: SolverUIPC) -> _State | None:
    return solver._features.routed_tendons


def build(solver: SolverUIPC, scene) -> None:
    """Plan the tendons (``_State``; None without one) and give the solver its tendon attributes."""
    model = solver.model
    solver._features.routed_tendons = None
    if not model.tendon_count:
        return
    dev = model.device
    start = model.tendon_start.numpy()
    seg_tendon = np.concatenate(
        [np.full(int(start[t + 1] - start[t] - 1), t, np.int32) for t in range(model.tendon_count)]
    )
    guide_tendon = np.concatenate(
        [np.full(int(start[t + 1] - start[t]), t, np.int32) for t in range(model.tendon_count)]
    )
    solver._features.routed_tendons = _State(
        routes=_routes(model),
        values=_coefficients(model),
        seg_tendon=wp.array(seg_tendon, dtype=wp.int32, device=dev),
        guide_tendon=wp.array(guide_tendon, dtype=wp.int32, device=dev),
        written_rest=wp.zeros(model.tendon_segment_count, dtype=float, device=dev),
        written_active=wp.zeros(model.tendon_guide_count, dtype=wp.bool, device=dev),
        selected=wp.zeros(model.tendon_count, dtype=wp.int32, device=dev),
        geometry={name: getattr(model, name).numpy().copy() for name in _GEOMETRY},
        friction=has_friction(model),
    )
    ns, ng = model.tendon_segment_count, model.tendon_guide_count
    with wp.ScopedDevice(dev):
        solver.tendon_segment_guide_l = wp.array(seg_tendon + np.arange(ns, dtype=np.int32), dtype=wp.int32)
        for name in ("tendon_segment_attachment_l", "tendon_segment_attachment_r", "tendon_segment_attachment_l_local",
                     "tendon_segment_attachment_r_local"):  # fmt: skip
            setattr(solver, name, wp.zeros(ns, dtype=wp.vec3))
        for name in ("tendon_segment_rest_length", "tendon_segment_length", "tendon_segment_material_tension",
                     "tendon_segment_damping_tension"):  # fmt: skip
            setattr(solver, name, wp.zeros(ns, dtype=float))
        solver.tendon_segment_active = wp.zeros(ns, dtype=wp.int32)
        solver.tendon_segment_active_guide_l = wp.zeros(ns, dtype=wp.int32)
        solver.tendon_segment_active_guide_r = wp.zeros(ns, dtype=wp.int32)
        solver.tendon_guide_active = wp.zeros(ng, dtype=wp.bool)
        solver.tendon_total_cable = wp.zeros(model.tendon_count, dtype=float)


def engine_inputs(solver: SolverUIPC, inputs: dict) -> None:
    """The tendons of an engine made from the scene (``RoutedTendons``), their groups appended to ``inputs``, made at
    the scene's positions (the model's pose), with the solver's attributes and the total cable."""
    state = _state(solver)
    if state is None:
        return
    from uipc_warp.ext.routed_tendons import RoutedTendons  # noqa: PLC0415 (libuipc-warp is imported lazily)

    model = solver.model
    v = state.values
    if state.x0 is None:
        state.x0 = np.asarray(inputs["x"], np.float64).reshape(-1, 3).copy()
    state.tendons = RoutedTendons(
        solver._scene.layout(),
        state.routes,
        model.device,
        x=state.x0,
        stiffness=v["stiffness"],
        damping=v["damping"],
        rest_length=v["rest_length"],
        activation_tol=solver.tendon_activation_tol,
    )
    inputs["elements"] += state.tendons.groups
    t = state.tendons
    _write_outputs(solver, None)
    # what the solver "wrote" before its first step: the state as made, which a state_in without history loads
    wp.copy(state.written_active, solver.tendon_guide_active)
    wp.copy(state.written_rest, solver.tendon_segment_rest_length)
    m = t.measure(state.x0)
    flags, kind = model.tendon_guide_flags.numpy(), model.tendon_guide_type.numpy()
    dynamic = (flags & int(TendonGuideFlags.DYNAMIC)) != 0
    wrap = np.where(dynamic, m["wrap"], np.abs(m["wrap"]))
    wrap = np.where((kind == int(TendonGuideType.ROLLER)) & m["active"], wrap, 0.0)
    start = model.tendon_start.numpy()
    seg_tendon = state.seg_tendon.numpy()
    segs = np.arange(model.tendon_segment_count)
    seg_on = m["active"][segs + seg_tendon]  # a span off the route starts at an inactive dynamic roller
    total = np.zeros(model.tendon_count)
    np.add.at(total, seg_tendon, np.where(seg_on, m["material"], 0.0))
    np.add.at(total, state.guide_tendon.numpy(), wrap)
    del start
    solver.tendon_total_cable.assign(total.astype(np.float32))


# ---------------------------------------------------------------- the step's history and outputs
@wp.kernel
def _load_history(
    initialized: wp.array[wp.bool],
    rest: wp.array[float],
    active: wp.array[wp.bool],
    local_l: wp.array[wp.vec3],
    local_r: wp.array[wp.vec3],
    written_rest: wp.array[float],
    written_active: wp.array[wp.bool],
    tendon_start: wp.array[wp.int32],
    material0: wp.array[wp.float64],
    active0: wp.array[wp.int32],
    pa0: wp.array[wp.vec3d],
    pb0: wp.array[wp.vec3d],
    material: wp.array[wp.float64],
    route_active: wp.array[wp.int32],
    pa: wp.array[wp.vec3d],
    pb: wp.array[wp.vec3d],
    history: wp.array[wp.int32],
):
    """Tendon ``t``'s state from ``state_in``: its material, its spans' tangent points in their bodies' frames and its
    activity where they differ from what the solver wrote, the tendon's initial state where ``state_in`` has no history
    of it (SolverXPBD's rule)."""
    t = wp.tid()
    g0 = tendon_start[t]
    g1 = tendon_start[t + 1]
    if not initialized[t]:
        for g in range(g0, g1):
            route_active[g] = active0[g]
        for j in range(g0 - t, g1 - t - 1):
            material[j] = material0[j]
            pa[j] = pa0[j]
            pb[j] = pb0[j]
        history[t] = 0
        return
    changed = int(0)
    for g in range(g0, g1):
        if active[g] != written_active[g]:
            changed = 1
    for j in range(g0 - t, g1 - t - 1):
        if rest[j] != written_rest[j]:
            changed = 1
    if changed != 0:
        for g in range(g0, g1):
            route_active[g] = wp.where(active[g], 1, 0)
        for j in range(g0 - t, g1 - t - 1):
            material[j] = wp.float64(rest[j])
            pa[j] = wp.vec3d(local_l[j])
            pb[j] = wp.vec3d(local_r[j])
        history[t] = 0


def prepare(solver: SolverUIPC, state_in: State, control: Control, dt: float) -> None:
    """The tendons' history of ``state_in`` (``_load_history``), on the device."""
    state = _state(solver)
    if state is None or state.tendons is None or state_in.tendon_segment_rest_length is None:
        return
    model, t = solver.model, state.tendons
    wp.launch(
        _load_history,
        model.tendon_count,
        inputs=[
            state_in._tendon_initialized, state_in.tendon_segment_rest_length, state_in.tendon_guide_active,
            state_in.tendon_segment_attachment_l_local, state_in.tendon_segment_attachment_r_local,
            state.written_rest, state.written_active, model.tendon_start, t.material0, t.active0,
            t.tangent_a_local0, t.tangent_b_local0,
        ],
        outputs=[t.material, t.active, t.tangent_a_local, t.tangent_b_local, t.history],
        device=model.device,
    )  # fmt: skip


@wp.kernel
def _segment_outputs(
    seg_tendon: wp.array[wp.int32],
    active: wp.array[wp.int32],
    tangent_a: wp.array[wp.vec3d],
    tangent_b: wp.array[wp.vec3d],
    local_a: wp.array[wp.vec3d],
    local_b: wp.array[wp.vec3d],
    length: wp.array[wp.float64],
    material: wp.array[wp.float64],
    elastic: wp.array[wp.float64],
    damping: wp.array[wp.float64],
    att_l: wp.array[wp.vec3],
    att_r: wp.array[wp.vec3],
    att_l_local: wp.array[wp.vec3],
    att_r_local: wp.array[wp.vec3],
    rest: wp.array[float],
    seg_length: wp.array[float],
    material_tension: wp.array[float],
    damping_tension: wp.array[float],
    seg_active: wp.array[wp.int32],
    guide_l: wp.array[wp.int32],
    guide_r: wp.array[wp.int32],
    written_rest: wp.array[float],
):
    """Span ``j``'s outputs in Newton's arrays: its tangent points (in the world and in the frames of its guides'
    bodies, the scene's affine bodies' frames, which are Newton's), material, length, tensions, and the guides it runs
    between (0 and its own guides for a span off the route, as SolverXPBD has them)."""
    j = wp.tid()
    t = seg_tendon[j]
    a = j + t
    b = a + 1
    on = active[a] != 0
    if on and active[b] == 0:
        b = b + 1
    zero = wp.vec3()
    pa = zero
    pb = zero
    la = zero
    lb = zero
    if on:
        pa = wp.vec3(tangent_a[j])
        pb = wp.vec3(tangent_b[j])
        la = wp.vec3(local_a[j])
        lb = wp.vec3(local_b[j])
    else:
        b = a + 1
    att_l[j] = pa
    att_r[j] = pb
    att_l_local[j] = la
    att_r_local[j] = lb
    rest[j] = float(material[j])
    written_rest[j] = float(material[j])
    seg_length[j] = float(length[j])
    material_tension[j] = float(elastic[j])
    damping_tension[j] = float(damping[j])
    seg_active[j] = wp.where(on, 1, 0)
    guide_l[j] = a
    guide_r[j] = b


@wp.kernel
def _guide_outputs(active: wp.array[wp.int32], guide_active: wp.array[wp.bool], written: wp.array[wp.bool]):
    g = wp.tid()
    a = active[g] != 0
    guide_active[g] = a
    written[g] = a


@wp.kernel
def _mark_initialized(initialized: wp.array[wp.bool]):
    initialized[wp.tid()] = True


def _write_outputs(solver: SolverUIPC, state_out: State | None) -> None:
    """The tendons' outputs into the solver's attributes and, with ``state_out``, its history (on the device)."""
    state = _state(solver)
    model, t = solver.model, state.tendons
    ns = model.tendon_segment_count
    wp.launch(
        _segment_outputs,
        ns,
        inputs=[
            state.seg_tendon, t.active, t.tangent_a, t.tangent_b, t.tangent_a_local, t.tangent_b_local, t.length,
            t.material, t.elastic_tension, t.damping_tension,
        ],
        outputs=[
            solver.tendon_segment_attachment_l, solver.tendon_segment_attachment_r,
            solver.tendon_segment_attachment_l_local, solver.tendon_segment_attachment_r_local,
            solver.tendon_segment_rest_length, solver.tendon_segment_length, solver.tendon_segment_material_tension,
            solver.tendon_segment_damping_tension, solver.tendon_segment_active, solver.tendon_segment_active_guide_l,
            solver.tendon_segment_active_guide_r, state.written_rest,
        ],
        device=model.device,
    )  # fmt: skip
    wp.launch(_guide_outputs, model.tendon_guide_count, inputs=[t.active],
              outputs=[solver.tendon_guide_active, state.written_active], device=model.device)  # fmt: skip
    if state_out is not None and state_out.tendon_segment_rest_length is not None:
        wp.copy(state_out.tendon_segment_rest_length, solver.tendon_segment_rest_length)
        wp.copy(state_out.tendon_segment_attachment_l_local, solver.tendon_segment_attachment_l_local)
        wp.copy(state_out.tendon_segment_attachment_r_local, solver.tendon_segment_attachment_r_local)
        wp.copy(state_out.tendon_guide_active, solver.tendon_guide_active)
        wp.launch(_mark_initialized, model.tendon_count, outputs=[state_out._tendon_initialized], device=model.device)
        state_out._tendon_rebaseline.zero_()


def finish(solver: SolverUIPC, state_out: State, observables) -> None:
    """The step's tendon outputs: the solver's attributes and ``state_out``'s history."""
    state = _state(solver)
    if state is None or state.tendons is None:
        return
    _write_outputs(solver, state_out)


# ---------------------------------------------------------------- reset and notifications
@wp.kernel
def _reset_routes(
    tendon_world: wp.array[wp.int32],
    world_mask: wp.array[wp.bool],
    world_count: int,
    every: int,
    tendon_start: wp.array[wp.int32],
    material0: wp.array[wp.float64],
    active0: wp.array[wp.int32],
    pa0: wp.array[wp.vec3d],
    pb0: wp.array[wp.vec3d],
    material: wp.array[wp.float64],
    active: wp.array[wp.int32],
    pa: wp.array[wp.vec3d],
    pb: wp.array[wp.vec3d],
    e_last: wp.array[wp.float64],
    history: wp.array[wp.int32],
    selected: wp.array[wp.int32],
):
    """Tendon ``t`` as made, where ``world_mask`` selects its world (every tendon with ``every``), with whether it was
    (``selected``)."""
    t = wp.tid()
    selected[t] = 0
    if every == 0:
        w = tendon_world[t]
        if w < 0:  # a global tendon: the mask's last entry
            w = world_count
        if not world_mask[w]:
            return
    selected[t] = 1
    for g in range(tendon_start[t], tendon_start[t + 1]):
        active[g] = active0[g]
    for j in range(tendon_start[t] - t, tendon_start[t + 1] - t - 1):
        material[j] = material0[j]
        pa[j] = pa0[j]
        pb[j] = pb0[j]
        e_last[j] = wp.float64(0.0)
    history[t] = 0


def reset(solver: SolverUIPC, world_mask: wp.array | None) -> None:
    """The tendons of the worlds ``world_mask`` selects (None: every tendon) as made, on the device; the solver's
    attributes with them (``reset_state`` writes the state's history)."""
    state = _state(solver)
    if state is None or state.tendons is None:
        return
    model, t = solver.model, state.tendons
    mask = world_mask if world_mask is not None else wp.zeros(1, dtype=wp.bool, device=model.device)
    wp.launch(
        _reset_routes,
        model.tendon_count,
        inputs=[model.tendon_world, mask, model.world_count, int(world_mask is None), model.tendon_start,
                t.material0, t.active0, t.tangent_a_local0, t.tangent_b_local0],
        outputs=[t.material, t.active, t.tangent_a_local, t.tangent_b_local, t.e_last, t.history, state.selected],
        device=model.device,
    )  # fmt: skip


@wp.kernel
def _reset_segments(
    seg_tendon: wp.array[wp.int32],
    selected: wp.array[wp.int32],
    material: wp.array[wp.float64],
    pa: wp.array[wp.vec3d],
    pb: wp.array[wp.vec3d],
    rest: wp.array[float],
    local_l: wp.array[wp.vec3],
    local_r: wp.array[wp.vec3],
    written: wp.array[float],
    attribute: wp.array[float],
):
    j = wp.tid()
    if selected[seg_tendon[j]] != 0:
        r = float(material[j])
        rest[j] = r
        local_l[j] = wp.vec3(pa[j])
        local_r[j] = wp.vec3(pb[j])
        written[j] = r
        attribute[j] = r


@wp.kernel
def _reset_guides(
    guide_tendon: wp.array[wp.int32],
    selected: wp.array[wp.int32],
    active: wp.array[wp.int32],
    state_active: wp.array[wp.bool],
    written: wp.array[wp.bool],
    attribute: wp.array[wp.bool],
    initialized: wp.array[wp.bool],
):
    g = wp.tid()
    t = guide_tendon[g]
    if selected[t] != 0:
        a = active[g] != 0
        state_active[g] = a
        written[g] = a
        attribute[g] = a
        initialized[t] = True


def reset_state(solver: SolverUIPC, state: State | None, world_mask: wp.array | None) -> None:
    """After ``reset``: the history ``state`` carries of the tendons reset, their state as made, as SolverXPBD's reset
    writes it (the other tendons' rows of ``state`` are kept), with the solver's attributes of their material and
    activity; on the device."""
    st = _state(solver)
    if st is None or st.tendons is None or state is None or state.tendon_segment_rest_length is None:
        return
    model, t = solver.model, st.tendons
    wp.launch(_reset_segments, model.tendon_segment_count,
              inputs=[st.seg_tendon, st.selected, t.material, t.tangent_a_local, t.tangent_b_local],
              outputs=[state.tendon_segment_rest_length, state.tendon_segment_attachment_l_local,
                       state.tendon_segment_attachment_r_local, st.written_rest, solver.tendon_segment_rest_length],
              device=model.device)  # fmt: skip
    wp.launch(_reset_guides, model.tendon_guide_count,
              inputs=[st.guide_tendon, st.selected, t.active],
              outputs=[state.tendon_guide_active, st.written_active, solver.tendon_guide_active,
                       state._tendon_initialized],
              device=model.device)  # fmt: skip


def notify(solver: SolverUIPC, flags: ModelFlags | int) -> bool:
    """``TENDON_PROPERTIES``: the spans' stiffness and damping and the guides' friction in place, the authored material
    as the state a reset restores (the tendons' history is kept, as with SolverXPBD); ``ValueError`` for a change of the
    routes or their geometry, which needs a new solver, and for coefficients SolverXPBD refuses. Builds the solve again
    where the routes gain or lose friction, which sets the least Newton iterations of a step (``newton_min_iter``)."""
    state = _state(solver)
    if state is None or not flags & ModelFlags.TENDON_PROPERTIES:
        return False
    model = solver.model
    for name, original in state.geometry.items():
        if not np.array_equal(getattr(model, name).numpy(), original):
            raise ValueError(f"Changing {name} requires reconstructing the tendon model and solver")
    values = _coefficients(model)
    t = state.tendons
    if t is not None:
        t.stiffness.assign(values["stiffness"])
        t.damping.assign(values["damping"])
        t.mu.assign(values["mu"])
        if not np.array_equal(values["rest_length"], state.values["rest_length"]):
            t.rebase(state.x0, values["rest_length"])
    state.values = values
    return has_friction(model) != state.friction
