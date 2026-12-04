# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Multi-world cross-feature parity, captured RL soak, heterogeneous worlds, and lifecycle tests for SolverUIPC.

* Independent worlds overlapping at the origin exercise D6 joints (linear and angular axes, limits, drives, velocity
  limits), static/kinetic friction, contact exclusions, Newton routed tendons with pinhole and roller capstan friction,
  and default isotropic stable Neo-Hookean cloth with triangle/tetrahedron activations and kinematic particle velocity
  preservation: every world follows the trajectory of the same world run alone without cross-world leakage.
* A 16-world captured CUDA graph soak runs 200 steps with periodic pseudorandom ``world_mask`` resets, mid-run single-world
  ground-penetration fault injection and ``world_mask`` recovery, and a tight-quota single-world overflow with in-place
  ``grow()`` and graph recapture for 50 further steps: untouched reference worlds match an independent control run, reset
  worlds reproduce the initial trajectory, no NaNs appear, and GPU mempool usage stays flat.
* Heterogeneous worlds (rigid box + revolute pendulum, cloth + sphere, soft tetrahedral cube) sharing a global ground
  plane match single-world runs and respect selective ``reset(world_mask)``.
* Multi-world domain randomization updates per-world body masses (``BODY_INERTIAL_PROPERTIES``) and per-world gravity
  (``MODEL_PROPERTIES``) in place inside a previously captured CUDA graph without recapture, and repeated
  create/step/destroy cycles keep Warp mempool usage bounded.
"""

import gc
import math
import unittest

import numpy as np
import warp as wp

import newton
from newton import Axis, TendonGuide, TendonGuideType
from newton.tests.uipc._fixtures import _PAIR_WIDTH, _TIGHT, _TIGHT_ROTATIONS, _box_body, _world_rows
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, requires

_G = 9.81
_D = newton.ModelBuilder.JointDofConfig


def _world_joint_slices(model, world_count):
    """Per-world slices ``(q_idx, qd_idx)`` into ``joint_q`` and ``joint_qd``."""
    jw = model.joint_world.numpy()
    q_start = model.joint_q_start.numpy()
    qd_start = model.joint_qd_start.numpy()
    out = []
    for k in range(world_count):
        joints = np.flatnonzero(jw == k)
        q_idx = (
            np.concatenate([np.arange(int(q_start[j]), int(q_start[j + 1])) for j in joints])
            if len(joints)
            else np.empty(0, np.int64)
        )
        qd_idx = (
            np.concatenate([np.arange(int(qd_start[j]), int(qd_start[j + 1])) for j in joints])
            if len(joints)
            else np.empty(0, np.int64)
        )
        out.append((q_idx, qd_idx))
    return out


def _world_iterations(solver):
    """Per-world Newton iteration counts from libuipc-warp's public ``frame_status``."""
    import uipc_warp.arrays  # noqa: PLC0415

    status = uipc_warp.arrays.frame_status(solver._engine)
    return [world.newton_iterations for world in status.worlds] or [status.newton_iterations]


def _assert_no_cross_world_contacts(test, solver, export):
    """Verify no contact term joins two distinct local subscenes; return count of world-global pairs."""
    export.update()
    sub = solver._scids
    plane_sub = solver._plane_scids
    with_global = 0
    for name, (vertices, _) in export.numpy().items():
        if not len(vertices):
            continue
        kind = name.split("+")[0]
        v = vertices[:, : _PAIR_WIDTH[kind]].astype(np.int64)
        pair_sub = np.stack([sub[v[:, 0]], plane_sub[v[:, 1]]], axis=1) if kind == "PH" else sub[v]
        local = np.where(pair_sub > 0, pair_sub, 0)
        high = local.max(axis=1)
        low = np.where(pair_sub > 0, pair_sub, high[:, None]).min(axis=1)
        test.assertEqual(int(np.sum(low != high)), 0, f"cross-world contact in {name}")
        with_global += int(np.sum((pair_sub == 0).any(axis=1) & (high > 0)))
    return with_global


def _assert_state_finite(test, state, msg=""):
    """Assert every populated state array is finite (no NaNs or Infs)."""
    for name in ("body_q", "body_qd", "particle_q", "particle_qd", "joint_q", "joint_qd"):
        arr = getattr(state, name, None)
        if arr is not None and arr.size > 0:
            vals = arr.numpy()
            test.assertTrue(bool(np.isfinite(vals).all()), f"non-finite {name} {msg}")


# ---------------------------------------------------------------- Test 1: multi-world cross-feature parity


def _d6_friction_exclusion_world():
    """One world with a 4-DOF D6 joint (limits, drives, velocity limits), a static/kinetic friction slider box, and a
    smaller collision-filtered box starting overlapping inside the slider."""
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.35, mu_static=0.65)
    world = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, -_G))
    # D6 link suspended at z = 0.45, well above the sliding boxes
    link = world.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.45), wp.quat_identity()))
    world.add_shape_box(link, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
    lin_cfg = {
        "target_ke": 80.0,
        "target_kd": 4.0,
        "damping": 0.15,
        "limit_lower": -0.08,
        "limit_upper": 0.08,
        "limit_ke": 500.0,
        "limit_kd": 2.0,
        "velocity_limit": 0.6,
    }
    ang_cfg = {
        "target_ke": 20.0,
        "target_kd": 1.2,
        "damping": 0.1,
        "limit_lower": -0.35,
        "limit_upper": 0.35,
        "limit_ke": 250.0,
        "limit_kd": 1.0,
        "velocity_limit": 1.2,
    }
    j = world.add_joint_d6(
        -1,
        link,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.45), wp.quat_identity()),
        linear_axes=[_D(axis=Axis.X, **lin_cfg), _D(axis=Axis.Y, **lin_cfg)],
        angular_axes=[_D(axis=Axis.Z, **ang_cfg), _D(axis=Axis.X, **ang_cfg)],
    )
    world.add_articulation([j])
    # Slider box (bottom at z = 0.012 > d_hat = 0.005) and a filtered box starting inside it
    slider = world.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.062), wp.quat_identity()))
    slider_shape = world.add_shape_box(slider, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
    ghost = world.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.072), wp.quat_identity()))
    ghost_shape = world.add_shape_box(ghost, hx=0.03, hy=0.03, hz=0.03, cfg=cfg)
    world.add_shape_collision_filter_pair(slider_shape, ghost_shape)
    return world


def _run_d6_friction_exclusions(test, device, specs):
    """Build and step ``len(specs)`` overlapping worlds of ``_d6_friction_exclusion_world``."""
    import uipc_warp.arrays  # noqa: PLC0415

    n = len(specs)
    ground_cfg = newton.ModelBuilder.ShapeConfig(mu=0.35, mu_static=0.65)
    scene = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, -_G))
    scene.add_ground_plane(cfg=ground_cfg)
    for _ in range(n):
        scene.add_world(_d6_friction_exclusion_world())
    model = scene.finalize(device=device)

    # Set per-world initial D6 joint coordinates and synchronize body_q via eval_fk
    jq = model.joint_q.numpy()
    j_slices = _world_joint_slices(model, n)
    for k, spec in enumerate(specs):
        q_idx = j_slices[k][0]
        jq[q_idx[:4]] = spec["q0"]
    model.joint_q.assign(jq)
    newton.eval_fk(model, model.joint_q, model.joint_qd, model)

    cfg = newton.solvers.SolverUIPC.Config(
        separate_worlds=True,
        contact_d_hat=0.005,
        contact_friction_epsilon=1.0e-3,
        **_TIGHT_ROTATIONS,
    )
    solver = newton.solvers.SolverUIPC(model, cfg)
    if n > 1:
        test.assertTrue(solver._independent)
    export = uipc_warp.arrays.ContactForces(solver._engine) if n > 1 else None

    control = model.control()
    target_q = np.zeros(model.joint_coord_count, np.float32)
    joint_f = np.zeros(model.joint_dof_count, np.float32)
    for k, spec in enumerate(specs):
        q_idx, qd_idx = j_slices[k]
        target_q[q_idx[:4]] = spec["target_q"]
        joint_f[qd_idx[:4]] = spec["joint_f"]
    control.joint_target_q.assign(target_q)
    control.joint_f.assign(joint_f)

    rows = _world_rows(model, n)
    masses = model.body_mass.numpy()
    slider_bodies = [int(b[1]) for _, b in rows]
    force_np = np.zeros((model.body_count, 6), np.float32)
    for k, spec in enumerate(specs):
        force_np[slider_bodies[k], 0] = spec["force_ratio"] * float(masses[slider_bodies[k]]) * _G

    s0, s1 = model.state(), model.state()
    dt, steps = 0.01, 45
    body_q_hist, body_qd_hist, joint_q_hist, joint_qd_hist, iters = [], [], [], [], []
    global_pairs = 0
    for step_idx in range(steps):
        if step_idx == 15:
            s0.body_f.assign(force_np)
            s1.body_f.assign(force_np)
        solver.step(s0, s1, control, None, dt)
        s0, s1 = s1, s0
        if export is not None:
            global_pairs += _assert_no_cross_world_contacts(test, solver, export)
        iters.append(_world_iterations(solver))
        bq, bqd = s0.body_q.numpy(), s0.body_qd.numpy()
        jq_now, jqd_now = s0.joint_q.numpy(), s0.joint_qd.numpy()
        body_q_hist.append([bq[b].copy() for _, b in rows])
        body_qd_hist.append([bqd[b].copy() for _, b in rows])
        joint_q_hist.append([jq_now[q_idx].copy() for q_idx, _ in j_slices])
        joint_qd_hist.append([jqd_now[qd_idx].copy() for _, qd_idx in j_slices])

    if n > 1:
        test.assertGreater(global_pairs, 0)
    return {
        "body_q": np.array(body_q_hist),
        "body_qd": np.array(body_qd_hist),
        "joint_q": np.array(joint_q_hist),
        "joint_qd": np.array(joint_qd_hist),
        "iterations": np.array(iters),
    }


def _routed_tendon_world(kind, mu):
    """One Atwood-machine world with capstan friction over pinholes, a fixed roller, or a hinged pulley."""
    world = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, -_G))
    base = world.add_body(xform=wp.transform(p=wp.vec3(0.0, 0.0, 2.0)), mass=0.0, is_kinematic=True)
    pulley = None
    if kind == "pulley":
        mass, half = 2.0, (0.1, 0.02, 0.1)
        inertia = (
            mass
            * np.diag([half[1] ** 2 + half[2] ** 2, half[0] ** 2 + half[2] ** 2, half[0] ** 2 + half[1] ** 2])
            / 3.0
        )
        pulley = world.add_link(xform=wp.transform(p=wp.vec3(0.0, 0.0, 1.5)), mass=mass, inertia=wp.mat33(inertia))
        world.add_shape_box(
            pulley, hx=half[0], hy=half[1], hz=half[2], cfg=newton.ModelBuilder.ShapeConfig(density=0.0)
        )
        hinge = world.add_joint_revolute(-1, pulley, axis=Axis.Y, parent_xform=wp.transform(p=wp.vec3(0.0, 0.0, 1.5)))
        world.add_articulation([hinge])

    def add_weight(x, mass):
        body = world.add_link(xform=wp.transform(p=wp.vec3(x, 0.0, 1.0)), mass=mass, inertia=wp.mat33(np.eye(3) * 0.01))
        world.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
        joint = world.add_joint_d6(
            parent=-1,
            child=body,
            linear_axes=[_D(axis=Axis.Z)],
            parent_xform=wp.transform(p=wp.vec3(x, 0.0, 1.0)),
        )
        world.add_articulation([joint])
        return body

    w1 = add_weight(-0.1, 1.0)
    w2 = add_weight(0.1, 3.0)
    span = {"compliance": 1.0e-5, "damping": 20.0, "rest_length": -1.0}
    route = [TendonGuide(body=w1, offset=(0.0, 0.0, 0.05))]
    if kind == "pinholes":
        route.append(
            TendonGuide(body=base, guide_type=TendonGuideType.PINHOLE, offset=(-0.1, 0.0, -0.5), mu=mu, **span)
        )
        route.append(TendonGuide(body=base, guide_type=TendonGuideType.PINHOLE, offset=(0.1, 0.0, -0.5), mu=mu, **span))
    elif kind == "roller":
        route.append(
            TendonGuide(
                body=base,
                guide_type=TendonGuideType.ROLLER,
                offset=(0.0, 0.0, -0.5),
                axis=(0.0, 1.0, 0.0),
                radius=0.1,
                orientation=1,
                mu=mu,
                **span,
            )
        )
    else:
        route.append(
            TendonGuide(
                body=pulley,
                guide_type=TendonGuideType.ROLLER,
                axis=(0.0, 1.0, 0.0),
                radius=0.1,
                orientation=1,
                mu=mu,
                **span,
            )
        )
    route.append(TendonGuide(body=w2, offset=(0.0, 0.0, 0.05), **span))
    world.add_tendon(route)
    return world


def _run_routed_tendons(test, device, specs):
    """Build and step ``len(specs)`` overlapping worlds of routed tendons with capstan friction."""
    import uipc_warp.arrays  # noqa: PLC0415

    n = len(specs)
    scene = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, -_G))
    scene.add_ground_plane()
    for kind, mu in specs:
        scene.add_world(_routed_tendon_world(kind, mu))
    model = scene.finalize(device=device)
    cfg = newton.solvers.SolverUIPC.Config(
        separate_worlds=True,
        contact_d_hat=0.005,
        integrator="bdf1",
        contact_constitution="ipc",
        **_TIGHT_ROTATIONS,
    )
    solver = newton.solvers.SolverUIPC(model, cfg)
    if n > 1:
        test.assertTrue(solver._independent)
    export = uipc_warp.arrays.ContactForces(solver._engine) if n > 1 else None

    rows = _world_rows(model, n)
    j_slices = _world_joint_slices(model, n)
    t_start = model.tendon_start.numpy()
    t_world = model.tendon_world.numpy()
    seg_slices = []
    for k in range(n):
        ts = np.flatnonzero(t_world == k)
        segs = np.concatenate([np.arange(int(t_start[t]) - t, int(t_start[t + 1]) - t - 1) for t in ts])
        seg_slices.append(segs)

    s0, s1 = model.state(), model.state()
    dt, steps = 0.01, 25
    body_q_hist = [[] for _ in range(n)]
    body_qd_hist = [[] for _ in range(n)]
    joint_q_hist = [[] for _ in range(n)]
    tension_hist = [[] for _ in range(n)]
    rest_hist = [[] for _ in range(n)]
    iters = []
    for _ in range(steps):
        solver.step(s0, s1, None, None, dt)
        s0, s1 = s1, s0
        if export is not None:
            _assert_no_cross_world_contacts(test, solver, export)
        iters.append(_world_iterations(solver))
        bq, bqd, jq = s0.body_q.numpy(), s0.body_qd.numpy(), s0.joint_q.numpy()
        ten = solver.tendon_segment_material_tension.numpy()
        rest = solver.tendon_segment_rest_length.numpy()
        for k in range(n):
            body_q_hist[k].append(bq[rows[k][1]].copy())
            body_qd_hist[k].append(bqd[rows[k][1]].copy())
            joint_q_hist[k].append(jq[j_slices[k][0]].copy())
            tension_hist[k].append(ten[seg_slices[k]].copy())
            rest_hist[k].append(rest[seg_slices[k]].copy())

    return {
        "body_q": [np.array(h) for h in body_q_hist],
        "body_qd": [np.array(h) for h in body_qd_hist],
        "joint_q": [np.array(h) for h in joint_q_hist],
        "tension": [np.array(h) for h in tension_hist],
        "rest_length": [np.array(h) for h in rest_hist],
        "iterations": np.array(iters),
    }


def _cloth_activation_kinematic_world(vel):
    """One world with a cloth patch (default isotropic StableNH membrane), a tetrahedral cube, and two kinematic
    particles (mass-0 and inactive flags=0) moving at ``vel``."""
    world = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, -_G))
    world.add_cloth_grid(
        pos=wp.vec3(-0.08, -0.08, 0.08),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0, 0.0, 0.0),
        dim_x=4,
        dim_y=4,
        cell_x=0.04,
        cell_y=0.04,
        mass=1.0e-3,
        tri_ke=150.0,
        tri_ka=300.0,
        tri_kd=0.05,
        edge_ke=1.0e-2,
        edge_kd=0.0,
        particle_radius=0.002,
    )
    world.add_soft_grid(
        pos=wp.vec3(0.22, -0.04, 0.08),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0, 0.0, 0.0),
        dim_x=2,
        dim_y=2,
        dim_z=2,
        cell_x=0.04,
        cell_y=0.04,
        cell_z=0.04,
        density=1000.0,
        k_mu=2.0e4,
        k_lambda=1.2e5,
        k_damp=10.0,
        particle_radius=0.002,
    )
    # Mass-0 and inactive (flags=0) kinematic particles well clear of the cloth and soft cube
    world.add_particle(wp.vec3(0.0, 0.25, 0.35), wp.vec3(*vel), 0.0, radius=0.01)
    world.add_particle(wp.vec3(0.15, 0.25, 0.35), wp.vec3(*vel), 1.0, radius=0.01, flags=0)
    return world


def _tri_area_sum(q, tris):
    return float(
        0.5 * np.linalg.norm(np.cross(q[tris[:, 1]] - q[tris[:, 0]], q[tris[:, 2]] - q[tris[:, 0]]), axis=1).sum()
    )


def _tet_volume_sum(q, tets):
    e = np.stack([q[tets[:, j]] - q[tets[:, 0]] for j in (1, 2, 3)], axis=2)
    return float(np.linalg.det(e).sum() / 6.0)


def _run_cloth_activations_kinematic(test, device, specs, integrator):
    """Build and step ``len(specs)`` overlapping cloth + soft cube + kinematic particle worlds."""
    import uipc_warp.arrays  # noqa: PLC0415

    n = len(specs)
    scene = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, -_G))
    scene.add_ground_plane()
    for spec in specs:
        scene.add_world(_cloth_activation_kinematic_world(spec["vel"]))
    model = scene.finalize(device=device)

    # Default cloth_strain_rate=None selects the isotropic stable Neo-Hookean membrane
    cfg = newton.solvers.SolverUIPC.Config(
        separate_worlds=True,
        integrator=integrator,
        contact_d_hat=0.005,
        **_TIGHT,
    )
    solver = newton.solvers.SolverUIPC(model, cfg)
    test.assertIsNone(solver.config.cloth_strain_rate)
    if n > 1:
        test.assertTrue(solver._independent)
    export = uipc_warp.arrays.ContactForces(solver._engine) if n > 1 else None

    rows = _world_rows(model, n)
    pw = model.particle_world.numpy()
    tris = model.tri_indices.numpy().reshape(-1, 3)
    tets = model.tet_indices.numpy().reshape(-1, 4)
    # Identify cloth triangles vs tetrahedral surface triangles (surface triangles must keep tri_activations == 0)
    tet_verts = set(np.unique(tets).tolist())
    is_cloth_tri = np.array([int(t[0]) not in tet_verts for t in tris], dtype=bool)
    tri_world = pw[tris[:, 0]]
    tet_world = pw[tets[:, 0]]

    cloth_tris_by_world = [np.flatnonzero(is_cloth_tri & (tri_world == k)) for k in range(n)]
    tets_by_world = [np.flatnonzero(tet_world == k) for k in range(n)]
    kin_zero = [int(p[-2]) for p, _ in rows]
    kin_inactive = [int(p[-1]) for p, _ in rows]

    control = model.control()
    tri_act = np.zeros(len(tris), np.float32)
    tet_act = np.zeros(len(tets), np.float32)

    def apply_activations(phase):
        tri_act.fill(0.0)
        tet_act.fill(0.0)
        for k, spec in enumerate(specs):
            tri_act[cloth_tris_by_world[k]] = spec["tri_act"][phase]
            tet_act[tets_by_world[k]] = spec["tet_act"][phase]
        control.tri_activations.assign(tri_act)
        control.tet_activations.assign(tet_act)

    s0, s1 = model.state(), model.state()
    q_init = model.particle_q.numpy().copy()
    dt, steps = 0.01, 30
    apply_activations(0)

    pq_hist, pqd_hist, iters = [], [], []
    global_pairs = 0
    for step_idx in range(steps):
        if step_idx == 15:
            apply_activations(1)
        q_in = s0.particle_q.numpy()
        qd_in = s0.particle_qd.numpy()
        for k, spec in enumerate(specs):
            u = np.asarray(spec["vel"], np.float32)
            for p_idx in (kin_zero[k], kin_inactive[k]):
                q_in[p_idx] = q_init[p_idx] + step_idx * dt * u
                qd_in[p_idx] = u
        s0.particle_q.assign(q_in)
        s0.particle_qd.assign(qd_in)

        solver.step(s0, s1, control, None, dt)
        s0, s1 = s1, s0
        if export is not None:
            global_pairs += _assert_no_cross_world_contacts(test, solver, export)
        iters.append(_world_iterations(solver))
        pq, pqd = s0.particle_q.numpy(), s0.particle_qd.numpy()
        for k, spec in enumerate(specs):
            u = np.asarray(spec["vel"], np.float32)
            np.testing.assert_allclose(pqd[kin_zero[k]], u, rtol=0.0, atol=1e-6)
            np.testing.assert_allclose(pqd[kin_inactive[k]], u, rtol=0.0, atol=1e-6)
        pq_hist.append([pq[p].copy() for p, _ in rows])
        pqd_hist.append([pqd[p].copy() for p, _ in rows])

    if n > 1:
        test.assertGreater(global_pairs, 0)

    q_end = s0.particle_q.numpy().astype(np.float64)
    q_start = q_init.astype(np.float64)
    area_ratios = [
        _tri_area_sum(q_end, tris[cloth_tris_by_world[k]]) / _tri_area_sum(q_start, tris[cloth_tris_by_world[k]])
        for k in range(n)
    ]
    vol_ratios = [
        _tet_volume_sum(q_end, tets[tets_by_world[k]]) / _tet_volume_sum(q_start, tets[tets_by_world[k]])
        for k in range(n)
    ]
    return {
        "particle_q": np.array(pq_hist),
        "particle_qd": np.array(pqd_hist),
        "iterations": np.array(iters),
        "area_ratios": np.array(area_ratios),
        "vol_ratios": np.array(vol_ratios),
    }


def test_independent_worlds_new_060_features_match_single_world(test, device):
    """Verify 4 independent overlapping worlds match single-world runs across new cross-feature combinations.

    All 4 worlds are placed at the origin (overlapping in space) with ``separate_worlds=True``:
    (a) D6 joints (linear and angular axes, limits, drives, velocity limits) + static/kinetic friction + contact
        exclusions (filtered body pairs);
    (b) Newton routed tendons with pinhole and roller capstan friction;
    (c) Default isotropic StableNH cloth + ``Control.tri_activations`` / ``tet_activations`` + fixed/kinematic particle
        velocity preservation under BDF1 and BDF2.
    """
    with test.subTest("d6_friction_exclusions"):
        specs = (
            {
                "q0": [0.02, -0.02, 0.10, -0.10],
                "target_q": [0.14, -0.12, 0.50, -0.45],
                "joint_f": [12.0, -8.0, 1.2, -0.8],
                "force_ratio": 0.48,  # between mu=0.35 and mu_static=0.65: sticks
            },
            {
                "q0": [-0.04, 0.03, -0.20, 0.15],
                "target_q": [-0.05, 0.04, -0.20, 0.25],
                "joint_f": [-15.0, 10.0, -1.5, 1.0],
                "force_ratio": 0.85,  # above mu_static=0.65: slides in +x
            },
            {
                "q0": [0.05, 0.04, 0.25, -0.20],
                "target_q": [0.12, 0.12, -0.50, 0.50],
                "joint_f": [18.0, 14.0, 1.8, 1.2],
                "force_ratio": -0.50,  # between mu and mu_static: sticks
            },
            {
                "q0": [-0.02, -0.05, -0.15, 0.25],
                "target_q": [-0.14, 0.02, 0.30, -0.50],
                "joint_f": [-10.0, -14.0, -1.0, -1.6],
                "force_ratio": -0.90,  # above mu_static=0.65: slides in -x
            },
        )
        multi = _run_d6_friction_exclusions(test, device, specs)
        for k, spec in enumerate(specs):
            alone = _run_d6_friction_exclusions(test, device, (spec,))
            np.testing.assert_array_equal(multi["iterations"][:, k], alone["iterations"][:, 0], f"world {k}")
            np.testing.assert_allclose(multi["body_q"][:, k], alone["body_q"][:, 0], rtol=0.0, atol=1e-6)
            np.testing.assert_allclose(multi["body_qd"][:, k], alone["body_qd"][:, 0], rtol=0.0, atol=1e-5)
            np.testing.assert_allclose(multi["joint_q"][:, k], alone["joint_q"][:, 0], rtol=0.0, atol=1e-6)
            np.testing.assert_allclose(multi["joint_qd"][:, k], alone["joint_qd"][:, 0], rtol=0.0, atol=1e-5)
        # Physics checks: filtered ghost box passes through slider onto ground; static sticks, kinetic slides
        slider_x = multi["body_q"][:, :, 1, 0]
        slider_z = multi["body_q"][-1, :, 1, 2]
        ghost_z = multi["body_q"][-1, :, 2, 2]
        test.assertTrue(bool(np.all((slider_z > 0.05) & (slider_z < 0.055))))
        test.assertTrue(bool(np.all((ghost_z > 0.03) & (ghost_z < 0.035))))
        test.assertLess(abs(float(slider_x[-1, 0] - slider_x[15, 0])), 2.0e-3)
        test.assertLess(abs(float(slider_x[-1, 2] - slider_x[15, 2])), 2.0e-3)
        test.assertGreater(float(slider_x[-1, 1] - slider_x[15, 1]), 0.08)
        test.assertLess(float(slider_x[-1, 3] - slider_x[15, 3]), -0.10)
        test.assertGreater(float(np.ptp(multi["joint_q"][-1, :, :4], axis=0).min()), 0.05)

    with test.subTest("routed_tendons_capstan_friction"):
        tendon_specs = (
            ("pinholes", 0.15),  # slides through two pinholes with capstan friction
            ("roller", 0.20),  # slides over fixed roller at exp(0.2 * pi)
            ("roller", 0.50),  # sticks over fixed roller (exp(0.5 * pi) > 3)
            ("pulley", 5.00),  # turns hinged pulley without slip
        )
        multi = _run_routed_tendons(test, device, tendon_specs)
        for k, spec in enumerate(tendon_specs):
            alone = _run_routed_tendons(test, device, (spec,))
            np.testing.assert_array_equal(multi["iterations"][:, k], alone["iterations"][:, 0], f"world {k}")
            np.testing.assert_allclose(multi["body_q"][k], alone["body_q"][0], rtol=0.0, atol=1e-6)
            np.testing.assert_allclose(multi["body_qd"][k], alone["body_qd"][0], rtol=0.0, atol=1e-5)
            np.testing.assert_allclose(multi["joint_q"][k], alone["joint_q"][0], rtol=0.0, atol=1e-6)
            np.testing.assert_allclose(multi["rest_length"][k], alone["rest_length"][0], rtol=0.0, atol=1e-6)
            np.testing.assert_allclose(multi["tension"][k], alone["tension"][0], rtol=1e-4, atol=1e-4)
        # Physics checks: pinholes and mu=0.2 roller slide, mu=0.5 roller holds, pulley turns
        test.assertGreater(float(multi["body_q"][0][-1, 1, 2] - 1.0), 0.05)
        test.assertGreater(float(multi["body_q"][1][-1, 1, 2] - 1.0), 0.03)
        t_roller = multi["tension"][1][-1]
        test.assertAlmostEqual(float(t_roller[1] / t_roller[0]) / math.exp(0.2 * math.pi), 1.0, delta=1e-2)
        z_stick = multi["body_q"][2][:, 1, 2]
        test.assertLess(float(np.abs(np.diff(z_stick[10:]) / 0.01).max()), 2.0e-4)
        pulley_quat = multi["body_q"][3][-1, 1, 3:7]
        pulley_angle = abs(float(2.0 * np.arctan2(pulley_quat[1], pulley_quat[3])))
        test.assertGreater(pulley_angle, 0.5)

    for integrator in ("bdf1", "bdf2"):
        with test.subTest(f"cloth_stablenh_activations_kinematic_vel_{integrator}"):
            cloth_specs = (
                {"tri_act": (0.00, 0.12), "tet_act": (0.12, -0.04), "vel": (0.4, -0.2, 0.1)},
                {"tri_act": (0.15, -0.06), "tet_act": (-0.06, 0.14), "vel": (-0.3, 0.5, 0.2)},
                {"tri_act": (-0.08, 0.14), "tet_act": (0.00, 0.10), "vel": (0.2, 0.3, -0.1)},
                {"tri_act": (0.20, -0.02), "tet_act": (0.18, -0.08), "vel": (-0.5, -0.4, 0.15)},
            )
            multi = _run_cloth_activations_kinematic(test, device, cloth_specs, integrator)
            for k, spec in enumerate(cloth_specs):
                alone = _run_cloth_activations_kinematic(test, device, (spec,), integrator)
                np.testing.assert_array_equal(multi["iterations"][:, k], alone["iterations"][:, 0], f"world {k}")
                np.testing.assert_allclose(multi["particle_q"][:, k], alone["particle_q"][:, 0], rtol=0.0, atol=1e-6)
                np.testing.assert_allclose(multi["particle_qd"][:, k], alone["particle_qd"][:, 0], rtol=0.0, atol=1e-5)
            # Distinct activations visibly change cloth area and tet volume across worlds
            test.assertGreater(float(np.ptp(multi["area_ratios"])), 0.05)
            test.assertGreater(float(np.ptp(multi["vol_ratios"])), 0.05)


# ---------------------------------------------------------------- Test 2: RL CUDA graph long-run soak


def _rl_soak_world(z_shift, with_static_platform):
    """One RL world: a 2-link articulated chain dropping onto the ground, a separate sliding box (over the static
    platform when ``with_static_platform`` is True), and a free particle."""
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.4)
    world = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, -_G))

    # 2-link articulated chain: free root link + revolute child link, adjacent links collision-filtered
    link0 = world.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.14 + z_shift), wp.quat_identity()))
    s0 = world.add_shape_box(link0, hx=0.05, hy=0.04, hz=0.04, cfg=cfg)
    link1 = world.add_link(xform=wp.transform(wp.vec3(0.12, 0.0, 0.14 + z_shift), wp.quat_identity()))
    s1 = world.add_shape_box(link1, hx=0.05, hy=0.025, hz=0.025, cfg=cfg)
    world.add_shape_collision_filter_pair(s0, s1)

    j_free = world.add_joint_free(link0)
    j_rev = world.add_joint_revolute(
        link0,
        link1,
        axis=Axis.Y,
        parent_xform=wp.transform(wp.vec3(0.06, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.06, 0.0, 0.0), wp.quat_identity()),
        target_ke=15.0,
        target_kd=0.8,
        damping=0.1,
    )
    world.add_articulation([j_free, j_rev])

    # Tilt root link slightly about Y and bend revolute joint so the chain swings as it drops onto the ground
    tilt = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.25)
    q_free = world.joint_q_start[j_free]
    world.joint_q[q_free : q_free + 7] = [0.0, 0.0, 0.14 + z_shift, tilt[0], tilt[1], tilt[2], tilt[3]]
    world.joint_q[world.joint_q_start[j_rev]] = 0.30

    # Separate sliding box (2 cm above the static platform at z = 0.08 when enabled, so step 0 has no mesh contact)
    box_z = (0.14 if with_static_platform else 0.09) + z_shift
    box = _box_body(world, (-0.25, 0.0, box_z), (0.04, 0.04, 0.04))
    world.body_qd[box] = (0.35, 0.0, 0.0, 0.0, 0.0, 0.0)
    qd_box = world.joint_qd_start[-1]
    world.joint_qd[qd_box : qd_box + 6] = [0.35, 0.0, 0.0, 0.0, 0.0, 0.0]

    world.add_particle(wp.vec3(0.0, 0.25, 0.08 + z_shift), wp.vec3(0.0, 0.0, 0.0), 0.05, radius=0.01)
    return world


def _rl_soak_model(device, n_worlds, with_static_platform=False):
    """Build ``n_worlds`` independent RL worlds overlapping in XY over a global ground plane (and optional static
    platform)."""
    scene = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, -_G))
    scene.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.4))
    if with_static_platform:
        scene.add_shape_box(
            -1,
            xform=wp.transform(wp.vec3(-0.25, 0.0, 0.04), wp.quat_identity()),
            hx=0.12,
            hy=0.12,
            hz=0.04,
            cfg=newton.ModelBuilder.ShapeConfig(mu=0.4),
        )
    for w in range(n_worlds):
        # Distinct heights for worlds 0 and 1 and staggered across worlds, while all worlds overlap in XY
        z_shift = 0.004 * (w % 4) + (0.02 if w == 1 else 0.0)
        scene.add_world(_rl_soak_world(z_shift, with_static_platform))
    model = scene.finalize(device=device)
    newton.eval_fk(model, model.joint_q, model.joint_qd, model)
    return model


def _capture_step(device, solver, s0, s1, control, dt, observables):
    """Capture a single ``solver.step`` into a CUDA graph."""
    with wp.ScopedCapture(device=device) as cap:
        solver.step(s0, s1, control, None, dt, observables=observables)
    return cap.graph


def _slice_world_state(state, rows, w):
    """Return ``(body_q, body_qd, particle_q, particle_qd)`` numpy copies for world ``w``."""
    p, b = rows[w]
    return (
        state.body_q.numpy()[b].copy(),
        state.body_qd.numpy()[b].copy(),
        state.particle_q.numpy()[p].copy(),
        state.particle_qd.numpy()[p].copy(),
    )


def test_captured_rl_soak_resets_failure_and_grow(test, device):
    """Run a 16-world captured CUDA graph soak with resets, fault recovery, memory stability, and in-place grow.

    Phase 1 (200 captured steps):
    * Every 20 steps, reset a deterministic subset of worlds (excluding untouched reference worlds 0 and 1) via
      ``solver.reset(s0, world_mask=mask)``.
    * At step 60, inject a ground-penetration fault into world 5; confirm only world 5 sets ``FAILED``, world 5 stays
      at its step-start state, and worlds 0 and 1 stay bit-for-bit identical to a separate untouched reference run;
      then reset world 5 via ``world_mask`` and confirm clean recovery.
    * Verify zero NaNs, reset worlds reproduce the initial trajectory, and GPU mempool usage does not grow linearly.

    Phase 2 (overflow, in-place ``grow()`` and recapture):
    * Restrict world 7's active contact quota to 1 pair on a 16-world scene with mesh-mesh contacts; confirm only world
      7 overflows while untouched worlds step on, ``check_status(grow=True)`` grows the engine in place, and
      recapturing continues cleanly for 50 further steps (including post-grow resets) without affecting untouched
      worlds.
    """
    n_worlds = 16
    dt = 0.01
    kinds = {newton.solvers.SolverUIPC.ObservableKind.STATUS}
    failed = int(newton.solvers.SolverUIPC.StatusBits.FAILED)
    overflow = int(newton.solvers.SolverUIPC.StatusBits.OVERFLOW)
    cfg = newton.solvers.SolverUIPC.Config(separate_worlds=True, contact_d_hat=0.005)

    with test.subTest("soak_200_steps_resets_and_fault_recovery"):
        steps = 200
        model = _rl_soak_model(device, n_worlds, with_static_platform=False)
        rows = _world_rows(model, n_worlds)
        control = model.control()

        # Reference untouched run: step 0 eager + 200 captured steps (clean_traj[k] is state after k steps)
        clean = newton.solvers.SolverUIPC(model, cfg)
        test.assertTrue(clean._independent)
        clean_obs = clean.observables(kinds)
        c0, c1 = model.state(), model.state()
        clean_body_q = [c0.body_q.numpy().copy()]
        clean_body_qd = [c0.body_qd.numpy().copy()]
        clean_particle_q = [c0.particle_q.numpy().copy()]
        clean_particle_qd = [c0.particle_qd.numpy().copy()]

        clean.step(c0, c1, control, None, dt, observables=clean_obs)
        test.assertFalse(clean.check_status(clean_obs))
        c0.assign(c1)
        clean_body_q.append(c0.body_q.numpy().copy())
        clean_body_qd.append(c0.body_qd.numpy().copy())
        clean_particle_q.append(c0.particle_q.numpy().copy())
        clean_particle_qd.append(c0.particle_qd.numpy().copy())

        clean_graph = _capture_step(device, clean, c0, c1, control, dt, clean_obs)
        for _ in range(steps):
            wp.capture_launch(clean_graph)
            test.assertFalse(clean.check_status(clean_obs))
            c0.assign(c1)
            clean_body_q.append(c0.body_q.numpy().copy())
            clean_body_qd.append(c0.body_qd.numpy().copy())
            clean_particle_q.append(c0.particle_q.numpy().copy())
            clean_particle_qd.append(c0.particle_qd.numpy().copy())

        # Soak run: same initial warm-up + 200 captured steps with resets every 20 steps and fault at step 60
        soak = newton.solvers.SolverUIPC(model, cfg)
        soak_obs = soak.observables(kinds)
        s0, s1 = model.state(), model.state()
        soak.step(s0, s1, control, None, dt, observables=soak_obs)
        test.assertFalse(soak.check_status(soak_obs))
        s0.assign(s1)
        soak_graph = _capture_step(device, soak, s0, s1, control, dt, soak_obs)

        mask_np = np.zeros(n_worlds + 1, dtype=bool)
        mask_wp = wp.zeros(n_worlds + 1, dtype=wp.bool, device=device)
        rng = np.random.default_rng(2026)
        age = [1] * n_worlds  # number of steps taken since each world's last reset
        reset_counts = np.zeros(n_worlds, dtype=np.int32)
        mem_samples = []
        track_mem = wp.is_mempool_enabled(device)

        fault_world = 5
        fault_particle = int(rows[fault_world][0][0])

        for t in range(1, steps + 1):
            if t % 20 == 0 and t != 60:
                subset = rng.choice(np.arange(2, n_worlds), size=5, replace=False)
                mask_np[:] = False
                mask_np[subset] = True
                mask_wp.assign(mask_np)
                soak.reset(s0, world_mask=mask_wp)
                for w in subset:
                    age[int(w)] = 0
                    reset_counts[int(w)] += 1

            pre_fault_w5 = None
            if t == 60:
                pq = s0.particle_q.numpy()
                pq[fault_particle, 2] = -0.02  # ground penetration fault in world 5 only
                s0.particle_q.assign(pq)
                pre_fault_w5 = _slice_world_state(s0, rows, fault_world)

            wp.capture_launch(soak_graph)

            if t == 60:
                words = soak_obs.status.numpy()
                test.assertTrue(bool(words[fault_world] & failed), f"expected fault in world 5, got {words}")
                test.assertEqual(
                    [int(words[w] & failed) for w in range(n_worlds + 1) if w != fault_world],
                    [0] * n_worlds,
                )
                with test.assertRaisesRegex(RuntimeError, r"world 5"):
                    soak.check_status(soak_obs)
                # World 5 stays at its step-start state bit-for-bit
                for got, start in zip(_slice_world_state(s1, rows, fault_world), pre_fault_w5, strict=True):
                    np.testing.assert_array_equal(got, start)
                # Untouched reference worlds 0 and 1 stay identical to the clean run (particles bit-for-bit;
                # multi-body chains to float64 atomic-add rounding, < 1e-6)
                for ref_w in (0, 1):
                    p, b = rows[ref_w]
                    np.testing.assert_allclose(s1.body_q.numpy()[b], clean_body_q[t + 1][b], rtol=0.0, atol=1e-6)
                    np.testing.assert_allclose(s1.body_qd.numpy()[b], clean_body_qd[t + 1][b], rtol=0.0, atol=1e-5)
                    np.testing.assert_array_equal(s1.particle_q.numpy()[p], clean_particle_q[t + 1][p])
                    np.testing.assert_array_equal(s1.particle_qd.numpy()[p], clean_particle_qd[t + 1][p])
                s0.assign(s1)
                # Recover world 5 via world_mask reset without recapturing the graph
                mask_np[:] = False
                mask_np[fault_world] = True
                mask_wp.assign(mask_np)
                soak.reset(s0, world_mask=mask_wp)
                age[fault_world] = 0
                reset_counts[fault_world] += 1
                for w in range(n_worlds):
                    if w != fault_world:
                        age[w] += 1
            else:
                test.assertFalse(soak.check_status(soak_obs))
                np.testing.assert_array_equal(soak_obs.status.numpy(), 0)
                s0.assign(s1)
                for w in range(n_worlds):
                    age[w] += 1
                _assert_state_finite(test, s0, f"step {t}")

                # Untouched reference worlds 0 and 1 match the untouched reference run (particles bit-for-bit;
                # multi-body chains within GPU float64 atomic-add rounding)
                bq_now, bqd_now = s0.body_q.numpy(), s0.body_qd.numpy()
                pq_now, pqd_now = s0.particle_q.numpy(), s0.particle_qd.numpy()
                for ref_w in (0, 1):
                    p, b = rows[ref_w]
                    np.testing.assert_allclose(
                        bq_now[b],
                        clean_body_q[t + 1][b],
                        rtol=0.0,
                        atol=1e-6,
                        err_msg=f"step {t}, world {ref_w} body_q",
                    )
                    np.testing.assert_allclose(
                        bqd_now[b],
                        clean_body_qd[t + 1][b],
                        rtol=0.0,
                        atol=1e-5,
                        err_msg=f"step {t}, world {ref_w} body_qd",
                    )
                    np.testing.assert_array_equal(
                        pq_now[p], clean_particle_q[t + 1][p], f"step {t}, world {ref_w} particle_q"
                    )
                    np.testing.assert_array_equal(
                        pqd_now[p], clean_particle_qd[t + 1][p], f"step {t}, world {ref_w} particle_qd"
                    )

                # Periodically verify reset worlds (and recovered world 5) reproduce the initial trajectory cleanly
                if t % 10 == 0 or t in (61, 65, 79):
                    for w in range(2, n_worlds):
                        p, b = rows[w]
                        ref_step = age[w]
                        np.testing.assert_allclose(
                            bq_now[b], clean_body_q[ref_step][b], rtol=0.0, atol=1e-6, err_msg=f"step {t} world {w}"
                        )
                        np.testing.assert_allclose(
                            pq_now[p],
                            clean_particle_q[ref_step][p],
                            rtol=0.0,
                            atol=1e-6,
                            err_msg=f"step {t} world {w}",
                        )

            if track_mem and t % 20 == 0:
                wp.synchronize_device(device)
                mem_samples.append(wp.get_mempool_used_mem_current(device))

        test.assertEqual(int(reset_counts[0]), 0)
        test.assertEqual(int(reset_counts[1]), 0)
        test.assertGreater(int(reset_counts[2:].min()), 0)
        if mem_samples:
            # No linear GPU memory growth over the 200 captured steps
            test.assertLessEqual(max(mem_samples) - min(mem_samples), 256 * 1024, f"mempool samples: {mem_samples}")

    with test.subTest("overflow_grow_in_place_and_recapture"):
        post_grow_steps = 50
        max_total_steps = 120
        overflow_world = 7
        model = _rl_soak_model(device, n_worlds, with_static_platform=True)
        rows = _world_rows(model, n_worlds)
        control = model.control()

        plain = newton.solvers.SolverUIPC(model, cfg)
        solver = newton.solvers.SolverUIPC(model, cfg)
        quota = [0] * n_worlds
        quota[overflow_world] = 1
        solver._make_engine({"active": dict.fromkeys(("PP", "PE", "PT", "EE"), quota)})
        engine_before = solver._engine

        plain_obs, obs = plain.observables(kinds), solver.observables(kinds)
        p0, p1, s0, s1 = (model.state() for _ in range(4))

        # Step 0 warm-up: the boxes start 2 cm above the static platform so step 0 has no mesh-mesh contacts yet
        plain.step(p0, p1, control, None, dt, observables=plain_obs)
        solver.step(s0, s1, control, None, dt, observables=obs)
        test.assertFalse(plain.check_status(plain_obs))
        test.assertFalse(solver.check_status(obs))
        p0.assign(p1)
        s0.assign(s1)

        plain_graph = _capture_step(device, plain, p0, p1, control, dt, plain_obs)
        graph = _capture_step(device, solver, s0, s1, control, dt, obs)

        mask_wp = wp.zeros(n_worlds + 1, dtype=wp.bool, device=device)
        grown = 0
        clean_after_grow = 0
        reset_done = False

        for step_idx in range(1, max_total_steps + 1):
            if grown > 0 and clean_after_grow == 20 and not reset_done:
                mask_np = np.zeros(n_worlds + 1, dtype=bool)
                mask_np[[8, 9, 10]] = True
                mask_wp.assign(mask_np)
                solver.reset(s0, world_mask=mask_wp)
                reset_done = True

            wp.capture_launch(plain_graph)
            wp.capture_launch(graph)
            test.assertFalse(plain.check_status(plain_obs))

            words = obs.status.numpy()
            if np.any(words & overflow):
                test.assertEqual(
                    [bool(w & overflow) for w in words], [w == overflow_world for w in range(n_worlds + 1)]
                )
                # Overflowing world stays at step-start state bit-for-bit
                for got, start in zip(
                    _slice_world_state(s1, rows, overflow_world),
                    _slice_world_state(s0, rows, overflow_world),
                    strict=True,
                ):
                    np.testing.assert_array_equal(got, start)
                # Untouched reference worlds advanced cleanly and match plain
                for ref_w in (0, 1):
                    p, b = rows[ref_w]
                    np.testing.assert_allclose(s1.body_q.numpy()[b], p1.body_q.numpy()[b], rtol=0.0, atol=1e-6)
                    np.testing.assert_allclose(s1.particle_q.numpy()[p], p1.particle_q.numpy()[p], rtol=0.0, atol=1e-6)
                if grown == 0:
                    with test.assertRaisesRegex(RuntimeError, r"OVERFLOW"):
                        solver.check_status(obs)
                test.assertTrue(solver.check_status(obs, grow=True))
                test.assertIs(solver._engine, engine_before)  # grown in place
                grown += 1
                clean_after_grow = 0
                graph = _capture_step(device, solver, s0, s1, control, dt, obs)
                wp.capture_launch(graph)
                test.assertFalse(solver.check_status(obs))
            else:
                test.assertFalse(solver.check_status(obs))
                if grown > 0:
                    clean_after_grow += 1

            p0.assign(p1)
            s0.assign(s1)
            _assert_state_finite(test, s0, f"grow phase step {step_idx}")

            # Untouched worlds 0 and 1 (and grown world 7) match the independent plain control run within rounding
            check_worlds = (0, 1, overflow_world) if reset_done else range(n_worlds)
            bq_s, bq_p = s0.body_q.numpy(), p0.body_q.numpy()
            pq_s, pq_p = s0.particle_q.numpy(), p0.particle_q.numpy()
            for w in check_worlds:
                p, b = rows[w]
                np.testing.assert_allclose(bq_s[b], bq_p[b], rtol=0.0, atol=1e-6, err_msg=f"step {step_idx} world {w}")
                np.testing.assert_allclose(pq_s[p], pq_p[p], rtol=0.0, atol=1e-6, err_msg=f"step {step_idx} world {w}")

            if grown > 0 and clean_after_grow >= post_grow_steps:
                break

        test.assertGreater(grown, 0)
        test.assertGreaterEqual(clean_after_grow, post_grow_steps)
        test.assertTrue(reset_done)
        test.assertIs(solver._engine, engine_before)


# ---------------------------------------------------------------- Test 3: heterogeneous worlds with shared ground


def _heterogeneous_world(kind):
    """Build one of three distinct world archetypes centered over the origin."""
    world = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, -_G))
    if kind == "rigid_pendulum":
        box = _box_body(world, (0.0, 0.0, 0.10), (0.05, 0.05, 0.05))
        world.body_qd[box] = (0.2, 0.0, 0.0, 0.0, 0.0, 0.0)
        qd_box = world.joint_qd_start[-1]
        world.joint_qd[qd_box : qd_box + 6] = [0.2, 0.0, 0.0, 0.0, 0.0, 0.0]
        link = world.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.30), wp.quat_identity()))
        world.add_shape_box(link, hx=0.04, hy=0.04, hz=0.04)
        j = world.add_joint_revolute(
            -1,
            link,
            axis=Axis.Y,
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.45), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.15), wp.quat_identity()),
            target_ke=5.0,
            target_kd=0.3,
            damping=0.1,
        )
        world.add_articulation([j])
        world.joint_q[world.joint_q_start[j]] = 0.6
    elif kind == "cloth_sphere":
        world.add_cloth_grid(
            pos=wp.vec3(-0.08, -0.08, 0.06),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0, 0.0, 0.0),
            dim_x=4,
            dim_y=4,
            cell_x=0.04,
            cell_y=0.04,
            mass=1.0e-3,
            tri_ke=150.0,
            tri_ka=300.0,
            tri_kd=0.05,
            edge_ke=1.0e-2,
            edge_kd=0.0,
            particle_radius=0.002,
        )
        sphere = world.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.25), wp.quat_identity()))
        world.add_shape_sphere(sphere, radius=0.04)
    else:
        world.add_soft_grid(
            pos=wp.vec3(-0.05, -0.05, 0.08),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0, 0.0, 0.0),
            dim_x=2,
            dim_y=2,
            dim_z=2,
            cell_x=0.05,
            cell_y=0.05,
            cell_z=0.05,
            density=1000.0,
            k_mu=3.4e4,
            k_lambda=1.6e5,
            k_damp=10.0,
        )
    return world


def _build_heterogeneous_model(device, kinds):
    """Combine ``kinds`` overlapping at the origin over a shared global ground plane."""
    scene = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, -_G))
    scene.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.4))
    for kind in kinds:
        scene.add_world(_heterogeneous_world(kind))
    model = scene.finalize(device=device)
    if model.joint_count:
        newton.eval_fk(model, model.joint_q, model.joint_qd, model)
    return model


def test_heterogeneous_worlds_with_shared_ground(test, device):
    """Verify heterogeneous worlds over a shared ground plane match single-world runs and support selective reset.

    World 0 holds a dynamic box + revolute pendulum, world 1 holds a cloth sheet + falling sphere, and world 2 holds a
    soft tetrahedral cube, all overlapping at the origin over a global ground plane (``world=-1``). Every world matches
    running alone to rounding tolerance with zero cross-world contacts, and ``reset(world_mask)`` resets only the
    selected world while untouched worlds continue unaffected.
    """
    import uipc_warp.arrays  # noqa: PLC0415

    kinds = ("rigid_pendulum", "cloth_sphere", "soft_cube")
    dt, steps = 0.01, 30
    cfg = newton.solvers.SolverUIPC.Config(separate_worlds=True, contact_d_hat=0.005, **_TIGHT_ROTATIONS)

    def run_scene(world_kinds):
        model = _build_heterogeneous_model(device, world_kinds)
        n = len(world_kinds)
        solver = newton.solvers.SolverUIPC(model, cfg)
        if n > 1:
            test.assertTrue(solver._independent)
        export = uipc_warp.arrays.ContactForces(solver._engine) if n > 1 else None
        rows = _world_rows(model, n)
        j_slices = _world_joint_slices(model, n)
        s0, s1 = model.state(), model.state()
        control = model.control()
        bq_h = [[] for _ in range(n)]
        bqd_h = [[] for _ in range(n)]
        pq_h = [[] for _ in range(n)]
        pqd_h = [[] for _ in range(n)]
        jq_h = [[] for _ in range(n)]
        iters = []
        global_pairs = 0
        for _ in range(steps):
            solver.step(s0, s1, control, None, dt)
            s0, s1 = s1, s0
            if export is not None:
                global_pairs += _assert_no_cross_world_contacts(test, solver, export)
            iters.append(_world_iterations(solver))
            bq = s0.body_q.numpy() if model.body_count else np.empty((0, 7), np.float32)
            bqd = s0.body_qd.numpy() if model.body_count else np.empty((0, 6), np.float32)
            pq = s0.particle_q.numpy() if model.particle_count else np.empty((0, 3), np.float32)
            pqd = s0.particle_qd.numpy() if model.particle_count else np.empty((0, 3), np.float32)
            jq = s0.joint_q.numpy() if model.joint_coord_count else np.empty(0, np.float32)
            for k in range(n):
                p, b = rows[k]
                bq_h[k].append(bq[b].copy())
                bqd_h[k].append(bqd[b].copy())
                pq_h[k].append(pq[p].copy())
                pqd_h[k].append(pqd[p].copy())
                jq_h[k].append(jq[j_slices[k][0]].copy())
        if n > 1:
            test.assertGreater(global_pairs, 0)
        return {
            "body_q": [np.array(h) for h in bq_h],
            "body_qd": [np.array(h) for h in bqd_h],
            "particle_q": [np.array(h) for h in pq_h],
            "particle_qd": [np.array(h) for h in pqd_h],
            "joint_q": [np.array(h) for h in jq_h],
            "iterations": np.array(iters),
        }

    with test.subTest("single_world_parity"):
        multi = run_scene(kinds)
        for k, kind in enumerate(kinds):
            alone = run_scene((kind,))
            np.testing.assert_array_equal(multi["iterations"][:, k], alone["iterations"][:, 0], f"world {k} ({kind})")
            if multi["body_q"][k].size:
                np.testing.assert_allclose(multi["body_q"][k], alone["body_q"][0], rtol=0.0, atol=1e-6)
                np.testing.assert_allclose(multi["body_qd"][k], alone["body_qd"][0], rtol=0.0, atol=1e-5)
            if multi["particle_q"][k].size:
                np.testing.assert_allclose(multi["particle_q"][k], alone["particle_q"][0], rtol=0.0, atol=1e-6)
                np.testing.assert_allclose(multi["particle_qd"][k], alone["particle_qd"][0], rtol=0.0, atol=1e-5)
            if multi["joint_q"][k].size:
                np.testing.assert_allclose(multi["joint_q"][k], alone["joint_q"][0], rtol=0.0, atol=1e-6)

    with test.subTest("selective_world_mask_reset"):
        model = _build_heterogeneous_model(device, kinds)
        rows = _world_rows(model, len(kinds))
        control = model.control()

        # Untouched reference snapshots at steps 10, 15, and 30
        ref = newton.solvers.SolverUIPC(model, cfg)
        r0, r1 = model.state(), model.state()
        ref_snaps = {}
        for step_idx in range(1, steps + 1):
            ref.step(r0, r1, control, None, dt)
            r0, r1 = r1, r0
            if step_idx in (10, 15, steps):
                ref_snaps[step_idx] = (r0.body_q.numpy().copy(), r0.particle_q.numpy().copy())

        # Selective resets: reset world 1 (cloth+sphere) at step 15, world 2 (soft cube) at step 20; world 0 untouched
        rst = newton.solvers.SolverUIPC(model, cfg)
        s0, s1 = model.state(), model.state()
        for step_idx in range(steps):
            if step_idx == 15:
                rst.reset(s0, world_mask=wp.array([False, True, False, False], dtype=wp.bool, device=device))
            elif step_idx == 20:
                rst.reset(s0, world_mask=wp.array([False, False, True, False], dtype=wp.bool, device=device))
            rst.step(s0, s1, control, None, dt)
            s0, s1 = s1, s0

        bq_end, pq_end = s0.body_q.numpy(), s0.particle_q.numpy()
        # World 0 untouched -> matches step 30
        _, b0 = rows[0]
        np.testing.assert_allclose(bq_end[b0], ref_snaps[30][0][b0], rtol=0.0, atol=1e-6)
        # World 1 reset at step 15 -> matches step 15 and differs from step 30
        p1, b1 = rows[1]
        np.testing.assert_allclose(bq_end[b1], ref_snaps[15][0][b1], rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(pq_end[p1], ref_snaps[15][1][p1], rtol=0.0, atol=1e-6)
        test.assertGreater(float(np.abs(bq_end[b1, 2] - ref_snaps[30][0][b1, 2]).max()), 1.0e-2)
        # World 2 reset at step 20 -> matches step 10 and differs from step 30
        p2, _ = rows[2]
        np.testing.assert_allclose(pq_end[p2], ref_snaps[10][1][p2], rtol=0.0, atol=1e-6)
        test.assertGreater(float(np.abs(pq_end[p2, 2] - ref_snaps[30][1][p2, 2]).max()), 1.0e-2)


# ---------------------------------------------------------------- Test 4: domain randomization + lifecycle stability


def _domain_rand_model(device, n_worlds=4):
    """``n_worlds`` independent worlds, each with a free box (mass 1 kg) and a revolute pendulum link."""
    scene = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, -_G))
    scene.add_ground_plane()
    for _ in range(n_worlds):
        world = newton.ModelBuilder(up_axis=Axis.Z, gravity=(0.0, 0.0, -_G))
        _box_body(world, (0.0, 0.0, 1.5), (0.05, 0.05, 0.05))
        link = world.add_link(xform=wp.transform(wp.vec3(0.0, 0.50, 1.35), wp.quat_identity()))
        world.add_shape_box(link, hx=0.04, hy=0.04, hz=0.04)
        j = world.add_joint_revolute(
            -1,
            link,
            axis=Axis.Y,
            parent_xform=wp.transform(wp.vec3(0.0, 0.50, 1.50), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.15), wp.quat_identity()),
            target_ke=10.0,
            target_kd=0.5,
            damping=0.1,
        )
        world.add_articulation([j])
        world.joint_q[world.joint_q_start[j]] = 0.4
        scene.add_world(world)
    model = scene.finalize(device=device)
    newton.eval_fk(model, model.joint_q, model.joint_qd, model)
    return model


def _scale_body_inertia(model, bodies, factor):
    """Scale mass and inertia (and their inverses) of ``bodies`` in place."""
    for name, scale in (
        ("body_mass", factor),
        ("body_inertia", factor),
        ("body_inv_mass", 1.0 / factor),
        ("body_inv_inertia", 1.0 / factor),
    ):
        arr = getattr(model, name)
        vals = arr.numpy().copy()
        vals[bodies] *= scale
        arr.assign(vals)


def test_multiworld_domain_randomization_and_lifecycle(test, device):
    """Verify in-place mass and gravity randomization inside a captured CUDA graph and solver lifecycle memory stability.

    * In-place ``notify_model_changed(BODY_INERTIAL_PROPERTIES)`` (per-world mass/inertia change) and
      ``notify_model_changed(MODEL_PROPERTIES)`` (per-world gravity change) keep the engine in place and take effect on
      replays of a previously captured CUDA graph without recapture, matching a fresh solver on the modified model.
    * Creating, stepping (captured), and destroying ``SolverUIPC`` across 5 cycles after warm-up does not grow Warp
      mempool used memory unboundedly.
    """
    dt = 0.01
    kinds = {newton.solvers.SolverUIPC.ObservableKind.STATUS}

    with test.subTest("domain_randomization_in_place_captured"):
        n_worlds = 4
        model = _domain_rand_model(device, n_worlds)
        rows = _world_rows(model, n_worlds)
        cfg = newton.solvers.SolverUIPC.Config(separate_worlds=True, contact_d_hat=0.005, **_TIGHT_ROTATIONS)

        solver = newton.solvers.SolverUIPC(model, cfg)
        test.assertTrue(solver._independent)
        engine_before = solver._engine
        obs = solver.observables(kinds)
        control = model.control()

        # Apply constant +10 N horizontal force to each world's free box so mass scaling directly changes x acceleration
        force_np = np.zeros((model.body_count, 6), np.float32)
        free_boxes = [int(b[0]) for _, b in rows]
        force_np[free_boxes, 0] = 10.0

        s0, s1 = model.state(), model.state()
        s0.body_f.assign(force_np)
        s1.body_f.assign(force_np)

        # Warm up 1 eager step, then capture ONE CUDA graph reused across both domain-randomization updates
        solver.step(s0, s1, control, None, dt, observables=obs)
        test.assertFalse(solver.check_status(obs))
        s0.assign(s1)
        s0.body_f.assign(force_np)
        graph = _capture_step(device, solver, s0, s1, control, dt, obs)

        for _ in range(10):
            wp.capture_launch(graph)
            test.assertFalse(solver.check_status(obs))
            s0.assign(s1)
            s0.body_f.assign(force_np)

        state_mid = model.state()
        state_mid.assign(s0)
        x_before_mass = s0.body_q.numpy()[free_boxes, 0].copy()

        # 1) Per-world mass/inertia randomization (world 1 -> 4x heavier, world 3 -> 0.5x lighter) WITHOUT recapture
        _scale_body_inertia(model, rows[1][1], 4.0)
        _scale_body_inertia(model, rows[3][1], 0.5)
        solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
        test.assertIs(solver._engine, engine_before)

        for _ in range(15):
            wp.capture_launch(graph)
            test.assertFalse(solver.check_status(obs))
            s0.assign(s1)
            s0.body_f.assign(force_np)

        # Compare against a fresh solver built on the updated model starting from state_mid
        fresh_mass = newton.solvers.SolverUIPC(model, cfg)
        f0, f1 = model.state(), model.state()
        f0.assign(state_mid)
        f0.body_f.assign(force_np)
        f1.body_f.assign(force_np)
        for _ in range(15):
            fresh_mass.step(f0, f1, control, None, dt)
            f0, f1 = f1, f0
        np.testing.assert_allclose(s0.body_q.numpy(), f0.body_q.numpy(), rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(s0.body_qd.numpy(), f0.body_qd.numpy(), rtol=0.0, atol=1e-5)

        dx_mass = s0.body_q.numpy()[free_boxes, 0] - x_before_mass
        test.assertAlmostEqual(float(dx_mass[2]), float(dx_mass[0]), delta=1e-6)  # untouched world 2 matches world 0
        test.assertLess(float(dx_mass[1]), float(dx_mass[0]) - 0.05)  # 4x heavier accelerated less
        test.assertGreater(float(dx_mass[3]), float(dx_mass[0]) + 0.05)  # 0.5x lighter accelerated more

        # 2) Per-world gravity randomization (world 2 -> -2 m/s^2, world 3 -> -15 m/s^2) WITHOUT recapture
        state_mid2 = model.state()
        state_mid2.assign(s0)
        z_before_grav = s0.body_q.numpy()[free_boxes, 2].copy()

        model.set_gravity((0.0, 0.0, -2.0), world=2)
        model.set_gravity((0.0, 0.0, -15.0), world=3)
        solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)
        test.assertIs(solver._engine, engine_before)

        for _ in range(15):
            wp.capture_launch(graph)
            test.assertFalse(solver.check_status(obs))
            s0.assign(s1)
            s0.body_f.assign(force_np)

        fresh_grav = newton.solvers.SolverUIPC(model, cfg)
        f0, f1 = model.state(), model.state()
        f0.assign(state_mid2)
        f0.body_f.assign(force_np)
        f1.body_f.assign(force_np)
        for _ in range(15):
            fresh_grav.step(f0, f1, control, None, dt)
            f0, f1 = f1, f0
        np.testing.assert_allclose(s0.body_q.numpy(), f0.body_q.numpy(), rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(s0.body_qd.numpy(), f0.body_qd.numpy(), rtol=0.0, atol=1e-5)

        dz_grav = s0.body_q.numpy()[free_boxes, 2] - z_before_grav
        test.assertAlmostEqual(float(dz_grav[1]), float(dz_grav[0]), delta=1e-6)  # worlds 0 & 1 keep -9.81
        test.assertGreater(float(dz_grav[2]), float(dz_grav[0]) + 0.05)  # world 2 (-2) fell less
        test.assertLess(float(dz_grav[3]), float(dz_grav[0]) - 0.04)  # world 3 (-15) fell more

    with test.subTest("solver_lifecycle_mempool_stability"):
        track_mem = wp.is_mempool_enabled(device)
        cfg = newton.solvers.SolverUIPC.Config(separate_worlds=True, contact_d_hat=0.005)

        def run_one_cycle():
            model = _rl_soak_model(device, n_worlds=8, with_static_platform=False)
            solver = newton.solvers.SolverUIPC(model, cfg)
            obs = solver.observables(kinds)
            control = model.control()
            s0, s1 = model.state(), model.state()
            solver.step(s0, s1, control, None, dt, observables=obs)
            test.assertFalse(solver.check_status(obs))
            s0.assign(s1)
            graph = _capture_step(device, solver, s0, s1, control, dt, obs)
            for _ in range(10):
                wp.capture_launch(graph)
                test.assertFalse(solver.check_status(obs))
                s0.assign(s1)
            wp.synchronize_device(device)
            alive = wp.get_mempool_used_mem_current(device) if track_mem else 0
            del graph, obs, control, s0, s1, solver, model
            gc.collect()
            wp.synchronize_device(device)
            after = wp.get_mempool_used_mem_current(device) if track_mem else 0
            return alive, after

        # One warm-up cycle so static Warp caches are populated before measuring 5 lifecycle cycles
        run_one_cycle()
        alive_samples, after_samples = [], []
        for _ in range(5):
            alive, after = run_one_cycle()
            alive_samples.append(alive)
            after_samples.append(after)

        if track_mem:
            test.assertGreater(min(alive_samples), max(after_samples))
            test.assertLessEqual(
                max(after_samples) - min(after_samples),
                1024 * 1024,
                f"mempool grew across lifecycle cycles: {after_samples}",
            )


@requires("uipc_warp")
class TestSolverUIPCRLSoak(unittest.TestCase):
    """Multi-world cross-feature parity, captured RL soak, heterogeneous worlds, and lifecycle stability."""


devices = get_cuda_test_devices()
for name, func in (
    (
        "test_independent_worlds_new_060_features_match_single_world",
        test_independent_worlds_new_060_features_match_single_world,
    ),
    (
        "test_captured_rl_soak_resets_failure_and_grow",
        test_captured_rl_soak_resets_failure_and_grow,
    ),
    (
        "test_heterogeneous_worlds_with_shared_ground",
        test_heterogeneous_worlds_with_shared_ground,
    ),
    (
        "test_multiworld_domain_randomization_and_lifecycle",
        test_multiworld_domain_randomization_and_lifecycle,
    ),
):
    add_function_test(TestSolverUIPCRLSoak, name, func, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
