# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Coupled-solver proxy feedback, kept status bits, and device step-restart helpers for :class:`SolverUIPC`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import warp as wp

from . import observables as observables_module
from .contacts import _CONTACT_ROW_BLOCK, _contact_records
from .kernels_contacts import _proxy_particle_forces, _proxy_wrenches
from .kernels_state import _keep_status

if TYPE_CHECKING:
    from newton import State

    from .solver_uipc import SolverUIPC


def check_proxies(solver: SolverUIPC) -> None:
    """``NotImplementedError`` for options a coupled solver's proxies cannot take (:ref:`uipc-coupling`): BDF2, whose
    history a proxy's state written by the coupler at every step would reset, and AL-IPC, which has no contact forces
    to harvest proxy feedback from."""
    if solver._config.integrator == "bdf2":
        raise NotImplementedError(
            "SolverUIPC: integrator='bdf2' is not offered to an entry of a coupled solver with proxies. The coupler "
            "writes a proxy's state at every step, so that the step would start a proxy's BDF2 history anew every "
            "time; use integrator='bdf1'."
        )
    if solver._config.contact_constitution == "al-ipc":
        raise NotImplementedError(
            "SolverUIPC: contact_constitution='al-ipc' is not offered to an entry of a coupled solver with proxies: "
            "the proxies' feedback is the force of the step's contact terms on them, which AL-IPC does not export."
        )


def begin_step(solver: SolverUIPC) -> None:
    """Apply any pending coupled-solver restart or save before a step loads ``state_in``."""
    if not solver._restarts:
        return
    if solver._restore_pending:
        restore_step(solver)
    elif solver._save_pending:
        save_step(solver)
    solver._save_pending = solver._restore_pending = False


def harvest_proxy_wrenches(
    solver: SolverUIPC,
    body_local_to_proxy_global: wp.array[int],
    out_body_f: wp.array[wp.spatial_vector],
    state_out: State,
) -> None:
    """Zero ``out_body_f`` and accumulate end-of-step contact forces and torques onto proxy bodies."""
    out_body_f.zero_()
    if solver._engine is None or not solver._proxy_body.any() or body_local_to_proxy_global.shape[0] == 0:
        return
    records, threads = _contact_records(solver), solver._contact_export.threads
    wp.launch(
        _proxy_wrenches,
        threads,
        inputs=[
            records.vertices,
            records.forces,
            records.levers,
            records.counts,
            records.segment_offsets,
            threads,
            solver._engine.vm.x,
            solver._vertex_body,
            body_local_to_proxy_global,
            state_out.body_q,
            solver.model.body_com,
        ],
        outputs=[out_body_f],
        block_dim=_CONTACT_ROW_BLOCK,
        device=solver.model.device,
    )


def harvest_proxy_particle_forces(
    solver: SolverUIPC,
    particle_local_to_proxy_global: wp.array[int],
    out_particle_f: wp.array[wp.vec3],
) -> None:
    """Zero ``out_particle_f`` and accumulate end-of-step contact forces onto proxy particles."""
    out_particle_f.zero_()
    if solver._engine is None or not solver._proxy_particle.any() or particle_local_to_proxy_global.shape[0] == 0:
        return
    records, threads = _contact_records(solver), solver._contact_export.threads
    wp.launch(
        _proxy_particle_forces,
        threads,
        inputs=[
            records.vertices,
            records.forces,
            records.counts,
            records.segment_offsets,
            threads,
            solver.model.particle_count,
            particle_local_to_proxy_global,
        ],
        outputs=[out_particle_f],
        block_dim=_CONTACT_ROW_BLOCK,
        device=solver.model.device,
    )


def kept_words(solver: SolverUIPC) -> int:
    """Status words kept by a coupled-solver entry: one per world plus global for independent worlds, else one."""
    return solver.model.world_count + 1 if solver._independent else 1


def allocate_kept_status(solver: SolverUIPC) -> None:
    """Allocate sticky and per-step status buffers for a coupled-solver entry (outside graph capture)."""
    device = solver.model.device
    n = kept_words(solver)
    solver._sticky_status = wp.zeros(n, dtype=wp.int32, device=device)
    solver._step_status = wp.zeros(n, dtype=wp.int32, device=device)


def keep_status(solver: SolverUIPC) -> None:
    """OR the most recent step's status bits into the coupled entry's sticky status buffer."""
    if solver._sticky_status is None:
        return
    if solver._independent:
        solver._step_status.zero_()
        observables_module.write_world_status(solver, solver._step_status, None)
    else:
        solver._uipc_warp.arrays.write_frame_status(solver._engine, solver._step_status)
    wp.launch(
        _keep_status,
        solver._step_status.shape[0],
        inputs=[solver._step_status],
        outputs=[solver._sticky_status],
        device=solver.model.device,
    )


def allocate_restart(solver: SolverUIPC) -> None:
    """Allocate device copies of frame start and solver-carried state for coupled iteration restarts."""
    solver._carried = []
    if solver._engine is None:
        return
    solver._engine.enable_frame_restart()
    carried = [] if solver._sticky_status is None else [solver._sticky_status]
    if solver.model.body_count:
        carried += [solver._body_q_written, solver._body_qd_written, solver._body_hold]
    if solver.model.particle_count:
        carried.append(solver._particle_hold)
    if solver._aim_group is not None:
        carried.append(solver._aim_group.q_aim)
    if solver._aim_particle_group is not None:
        carried.append(solver._aim_particle_group.aim)
    if solver.model.joint_count:
        carried.append(solver._joints.q_written)
    if solver._gravity_last is not None:
        carried.append(solver._gravity_last)
    solver._carried = [(a, wp.clone(a)) for a in carried if a.size]


def save_step(solver: SolverUIPC) -> None:
    """Copy the engine frame start and carried solver arrays into the restart buffers on device."""
    solver._engine.save_frame_start()
    for live, kept in solver._carried:
        wp.copy(kept, live)


def restore_step(solver: SolverUIPC) -> None:
    """Restore the engine frame start and carried solver arrays from the restart buffers on device."""
    solver._engine.restore_frame_start()
    for live, kept in solver._carried:
        wp.copy(live, kept)
