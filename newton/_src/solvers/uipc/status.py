# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Step status checking, failure reporting, and warning formatting for :class:`SolverUIPC`."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np

from newton import NewtonWarning
from newton.solvers import SolverBase

from . import observables as observables_module
from .config import _MAX_REGROWS
from .start_check import _written_failure

if TYPE_CHECKING:
    from .solver_uipc import SolverUIPC


def _failed_worlds_from_words(solver: SolverUIPC, words: np.ndarray) -> dict[int, int]:
    """Extract ``{world_entry: status_word}`` for every entry in ``words`` with any ``StatusBits.FAILED`` bit set."""
    failed = int(solver.StatusBits.FAILED)
    return {int(k): int(words[k]) for k in np.flatnonzero(words & failed)}


def _format_nonfinite(solver: SolverUIPC) -> tuple[int, str]:
    """Read the engine's non-finite report and return ``(newton_iter, detail)``."""
    report = solver._engine.nonfinite_report()
    detail = report.get("message") or ", ".join(f"{k}={v}" for k, v in report.items() if k != "kind")
    return report["newton"], detail


def failed_alone(solver: SolverUIPC, status) -> bool:
    """Whether a failed step failed in some independent worlds alone (``status``: the step's ``frame_status``):
    libuipc-warp's frame of worlds puts a world that fails on a value libuipc asserts on (a non-finite value, a CCD
    fraction that is not positive, a pair at or inside its thickness) back at its frame start, and the others take
    their step. An exhausted traversal is every world's, the traversal being shared; an overflow fails only the
    world over its quota of the contact lists, but an eager step grows that quota and solves the step again, so
    one that is left after the last enlargement is the solver's failure, as without independent worlds."""
    return (
        solver._independent
        and len(solver._status_entries) > 1
        and not (status.overflowed or status.traversal_exhausted)
    )


def world_failure(solver: SolverUIPC, failed: dict[int, int]) -> str:
    """Why a step failed in some of the independent worlds (``failed_worlds``), and what ``state_out`` holds; with
    the pair of the first world whose start ``state_in`` put in contact (``_written_failure``)."""
    written = written_report(solver)
    return (
        f"SolverUIPC: the step failed in {len(failed)} of its {len(solver._status_entries)} worlds, "
        f"{name_worlds(solver, failed)}. Those worlds are back at their state at the step's start, with their "
        "friction discarded and their BDF2 history started anew, and every other world took the step: state_out "
        "holds both. Surfaces must start apart (outside their contact thickness), and the state must stay finite."
        + ("" if written is None else f" Before the step ran, {_written_failure(solver, written)}.")
    )


def written_report(solver: SolverUIPC) -> dict | None:
    """The report of the start check of the last step (libuipc-warp's ``StartCheck``): the pair of the positions it
    took from ``state_in`` that failed it, or None (synchronizes)."""
    return None if solver._start_check is None else solver._start_check.report()


def name_worlds(solver: SolverUIPC, failed: dict[int, int]) -> str:
    """``failed`` (bits by world entry) as ``world 1 on THICKNESS_VIOLATED and world 3 on ...``, the first eight."""
    failed_mask = int(solver.StatusBits.FAILED)
    names = [
        ("the global world" if k == solver.model.world_count else f"world {k}")
        + " on "
        + bit_names(solver, failed[k] & failed_mask)
        for k in sorted(failed)
    ]
    if len(names) > 8:
        names = [*names[:8], f"{len(names) - 8} more"]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def failure(solver: SolverUIPC, status) -> str:
    """Why a step failed, with what libuipc would print, or the pair of its start that ``state_in`` put in
    contact (``_written_failure``)."""
    if status.overflowed:
        return f"SolverUIPC: the contact lists still overflow after {_MAX_REGROWS} enlargements."
    if status.traversal_exhausted:
        return "SolverUIPC: a BVH traversal ran out of its node budget, so contact candidates are missing."
    written = written_report(solver)
    if written is not None:
        return (
            f"SolverUIPC: the step failed on THICKNESS_VIOLATED before it ran: {_written_failure(solver, written)}. "
            "The barrier needs surfaces apart, by more than their contact thickness, at the start of every step, "
            "and a state written between steps, such as a reset, is checked as the first step's is."
        )
    newton_iter, detail = _format_nonfinite(solver)
    name = bit_names(solver, 1 << status.nonfinite)
    return (
        f"SolverUIPC: the step failed on {name} in Newton iteration {newton_iter}: {detail}. "
        "Surfaces must start apart (outside their contact thickness), and the state must stay finite."
    )


def failed_worlds(solver: SolverUIPC) -> dict[int, int]:
    """With independent worlds, after a step that is not captured: the status bits of every world whose step
    failed, by world (reads every world's word back; one synchronization)."""
    solver._world_words.zero_()
    observables_module.write_world_status(solver, solver._world_words, None)
    return _failed_worlds_from_words(solver, solver._world_words.numpy())


def check_status(solver: SolverUIPC, observables: SolverBase.Observables | None = None, *, grow: bool = False) -> bool:
    """Decode step status bits from ``observables`` (or coupled sticky status), raising on failure and warning on
    iteration limits. See :meth:`SolverUIPC.check_status` for the public contract."""
    if solver.model.device.is_capturing:
        raise RuntimeError("SolverUIPC.check_status() reads from the device; call it outside graph capture.")
    if solver._engine is None and not solver._empty:  # building the solve again with longer lists failed (_regrow)
        raise RuntimeError(solver._lost)
    residual = ""
    if observables is None and solver._sticky_status is not None:  # an entry of a coupled solver: its kept bits
        words = solver._sticky_status.numpy()
        solver._sticky_status.zero_()
    elif observables is None or not observables.is_requested(solver.ObservableKind.STATUS):
        raise ValueError(
            "SolverUIPC.check_status() needs observables with ObservableKind.STATUS requested, or none for an "
            "entry of a coupled solver."
        )
    else:
        words = observables.status.numpy()
        if observables.is_requested(SolverBase.ObservableKind.SOLVER_RESIDUAL):
            residual = f" (residual {float(observables.solver_residual.numpy().max()):.3g}, at most 1 when converged)"
    word = int(np.bitwise_or.reduce(words))
    known = int(solver.StatusBits.KNOWN)
    bits = solver.StatusBits(word & known)
    if bits & solver.StatusBits.OVERFLOW and grow:
        solver.grow()
        return True
    failed = bits & solver.StatusBits.FAILED
    if failed:
        causes = []
        if failed & solver.StatusBits.OVERFLOW:
            causes.append(
                "A contact list overflowed and the step ran without some contact pairs: call grow() (or "
                "check_status(..., grow=True)), restore the state the steps started from, capture again and repeat "
                "them."
            )
        if failed & (solver.StatusBits.THICKNESS_VIOLATED | solver.StatusBits.INVALID_CCD_STEP):
            causes.append(
                "A contact pair started at or inside its contact thickness, as surfaces in touching contact or "
                "intersecting do (in a state written between steps, for example): surfaces must start apart."
            )
        if failed & (
            solver.StatusBits.NONFINITE_ENERGY
            | solver.StatusBits.NONFINITE_PCG_INIT
            | solver.StatusBits.NONFINITE_PCG_ITER
        ):
            causes.append("The solve met a non-finite value: the state, the forces and the parameters must be finite.")
        if failed & solver.StatusBits.TRAVERSAL_EXHAUSTED:
            causes.append("A BVH traversal ran out of its node budget, so contact candidates are missing.")
        if failed & solver.StatusBits.INVALID_STITCH:
            causes.append(
                "A stitch's stiffness or rest length written since the last step is not finite or is negative: "
                "attachments, springs and distance joints need finite, non-negative values."
            )
        if solver._independent:  # every world its own bits: the worlds that failed, the others took their step
            worlds = _failed_worlds_from_words(solver, words)
            which = name_worlds(solver, worlds)
            if len(worlds) < len(solver._status_entries):
                subject = f"in {which}{residual}; the result of those worlds must not be used, the other worlds"
                subject += " took their step"
            else:
                subject = f"in every world ({which}){residual}; its result must not be used"
            written = written_report(solver)
            if written is not None:
                causes.append(f"The last step failed before it ran: {_written_failure(solver, written)}.")
            raise RuntimeError(f"SolverUIPC: a step failed {subject}. " + " ".join(causes))
        last = solver._uipc_warp.arrays.frame_status(solver._engine)
        written = written_report(solver)
        if written is not None:
            causes.append(f"The last step failed before it ran: {_written_failure(solver, written)}.")
        elif last.nonfinite and failed & solver.StatusBits(1 << last.nonfinite):
            newton_iter, detail = _format_nonfinite(solver)
            causes.append(f"The last step failed in Newton iteration {newton_iter}: {detail}.")
        names = bit_names(solver, int(failed))
        raise RuntimeError(
            f"SolverUIPC: a step failed on {names}{residual}; its result must not be used. " + " ".join(causes)
        )
    limits = []
    if bits & solver.StatusBits.NEWTON_LIMIT:
        limits.append(f"the Newton loop stopped at newton_max_iterations without converging{residual}")
    if bits & solver.StatusBits.LINE_SEARCH_LIMIT:
        limits.append("a line search ran out of its line_search_max_iterations trials")
    if bits & solver.StatusBits.PCG_LIMIT:
        limits.append("a linear solve stopped at its iteration limit")
    if word & ~known:
        limits.append(f"libuipc-warp set {bit_names(solver, word & ~known)}, which StatusBits do not name")
    if limits:
        warnings.warn(f"SolverUIPC: {' and '.join(limits)}; this does not fail the step.", NewtonWarning, stacklevel=3)
    return False


def bit_names(solver: SolverUIPC, bits: int) -> str:
    """``bits`` of a status mask by name: ``StatusBits``' names, and libuipc-warp's (its ``FrameStatusFlags``) for
    the bits of a later libuipc-warp, or ``1 << k``."""
    names = {int(flag): flag.name for flag in solver._uipc_warp.arrays.FrameStatusFlags}
    names.update({int(bit): bit.name for bit in solver.StatusBits})
    return "|".join(names.get(1 << k, f"1 << {k}") for k in range(bits.bit_length()) if bits >> k & 1)
