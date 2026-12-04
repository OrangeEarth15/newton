# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Triangle and tetrahedron activations (:attr:`~newton.Control.tri_activations`,
:attr:`~newton.Control.tet_activations`), as libuipc-warp's rest scales (see :ref:`uipc-activations`).

Newton's SolverXPBD takes an activation ``a`` of a tetrahedron into its volume constraint ``J - 1 + a``, and
SolverSemiImplicit and SolverFeatherstone into the volume term of a tetrahedron and the area term of a triangle,
``k_lambda / 2 (J - alpha + a)^2``: the activation lowers the volume or area the element tends to by ``a``. A free
triangle of SolverSemiImplicit rests at ``1 - a`` times its rest area, a free tetrahedron of its materials within
a few tenths of a percent of ``1 - a`` times its rest volume. SolverUIPC gives the element that rest shape:
libuipc-warp's rest scale ``s``, with which the element takes its energy at ``F / s``, is ``(1 - a)^(1/3)`` for a
tetrahedron and ``(1 - a)^(1/2)`` for a cloth triangle, so that the element rests without stress at ``1 - a`` times
its rest volume or area (active strain). It writes them from the step's control at every step, on the device.

The scene gives the tetrahedra and the cloth their rest scales when it lays them out (``scene``); this module keeps
the rows they were laid out from (``build``), finds the scales of every engine (``engine_inputs``) and writes them
(``prepare``). It refuses what has no rest shape to scale to: an activation of 1 or more, which would take the
element's volume or area to 0 or below, and an activation of a triangle on a tetrahedral body, which has no membrane in
the solve (``check_model`` when the solver is built, ``check_control`` in a step that is not captured).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import warp as wp

from ..scene import _own_elements
from .damping import _cloth

if TYPE_CHECKING:
    from newton import Control, Model, State

    from ..solver_uipc import SolverUIPC


@dataclass
class _Kind:
    """The rest scales of one kind of element: the model row of every engine element, and the scales of the current
    engine."""

    rows: wp.array  # (n,) int32: the row of tet_activations (tri_activations) of every engine element
    power: float  # the rest scale is (1 - a)^power: 1/3 for a tetrahedron, 1/2 for a triangle
    scale: wp.array | None = None  # (n,) float64: the engine's rest scales


@dataclass
class _State:
    """The rest scales of a solve: tetrahedra and cloth triangles, None for a kind the solve does not have; and what
    ``check_control`` reads back."""

    tets: _Kind | None
    tris: _Kind | None
    surface: wp.array  # the rows of the triangles on a tetrahedral body
    found: wp.array  # (2,) int32: an activation of a surface triangle other than 0, an activation of 1 or more


@wp.kernel
def _write_scales(
    rows: wp.array[wp.int32], activations: wp.array[wp.float32], power: wp.float64, scale: wp.array[wp.float64]
):
    """The rest scale ``(1 - a)^power`` of every element of a kind; not finite for ``a >= 1``."""
    e = wp.tid()
    scale[e] = wp.pow(wp.float64(1.0) - wp.float64(activations[rows[e]]), power)


@wp.kernel
def _flag_activations(
    rows: wp.array[wp.int32], activations: wp.array[wp.float32], surface: int, found: wp.array[wp.int32]
):
    """``found[0]`` for an activation other than 0 of a row of ``rows`` (``surface``: the triangles on a tetrahedral
    body), ``found[1]`` for an activation of 1 or more or one that is not finite (the elements the solve scales)."""
    a = activations[rows[wp.tid()]]
    if surface != 0:
        if a != 0.0:
            found[0] = 1
    elif not (a < 1.0):
        found[1] = 1


def element_rows(model: Model) -> tuple[np.ndarray, np.ndarray]:
    """The elastic tetrahedra and the cloth triangles of the solve as the scene lays them out: the solver's own
    tetrahedra with elasticity (``k_mu != 0`` or ``k_lambda != 0``), and its own triangles that are not on one of its
    tetrahedra (``damping._cloth``), as rows of ``tet_indices`` and ``tri_indices``."""
    own_tets = _own_elements(model)[1]
    if own_tets.any():
        mat = model.tet_materials.numpy().reshape(-1, 3)
        own_tets = own_tets & ((mat[:, 0] != 0.0) | (mat[:, 1] != 0.0))
    return np.flatnonzero(own_tets), _cloth(model)[0]


def surface_rows(model: Model) -> np.ndarray:
    """The solver's own triangles that are on one of its tetrahedra, which are no membrane in the solve, as rows of
    ``tri_indices``: their activations act on nothing, and the solver refuses one that is not 0."""
    return np.setdiff1d(np.flatnonzero(_own_elements(model)[0]), _cloth(model)[0])


def _refusal(name: str, row: int, value: float, surface: bool) -> str:
    """The message of a refused activation: ``value`` at ``row`` of the array ``name``."""
    if surface:
        return (
            f"SolverUIPC: {name}[{row}] is {value!r}, of a triangle on a tetrahedral body; set it to 0, or activate "
            "the tetrahedra (tet_activations). SolverUIPC gives the triangles of a tetrahedral body no membrane, so "
            "their activations would act on nothing."
        )
    return (
        f"SolverUIPC: {name}[{row}] is {value!r}; make it below 1. An activation a scales the element's rest volume "
        "(area) by 1 - a, which must stay positive."
    )


def _first_refused(values: np.ndarray, surface: bool) -> int | None:
    """The first of ``values`` (activations of one kind) that the solve refuses, or None."""
    bad = np.flatnonzero(values != 0.0) if surface else np.flatnonzero(~(values < 1.0))
    return int(bad[0]) if len(bad) else None


def check_model(model: Model) -> None:
    """``NotImplementedError`` for an activation of the model (the control of a step given none) that the solve
    cannot take: one other than 0 of a triangle on a tetrahedral body, one of 1 or more of the others."""
    tets, tris = element_rows(model)
    for name, activations, rows, surface in (
        ("model.tri_activations", model.tri_activations, surface_rows(model), True),
        ("model.tet_activations", model.tet_activations, tets, False),
        ("model.tri_activations", model.tri_activations, tris, False),
    ):
        if activations is None or not len(rows):
            continue
        values = activations.numpy()
        k = _first_refused(values[rows], surface)
        if k is not None:
            raise NotImplementedError(_refusal(name, int(rows[k]), float(values[rows[k]]), surface))


def check_control(solver: SolverUIPC, control: Control) -> None:
    """A step that is not captured: ``NotImplementedError`` for an activation of ``control`` that the solve cannot take
    (``check_model``; a kernel per kind and one read-back of two words). A captured step cannot raise; the rest scale
    of an activation of 1 or more is not finite, and the step fails on it (:ref:`uipc-status`)."""
    state = solver._features.activations
    if state is None:
        return
    launches = [
        ("tri_activations", state.surface, control.tri_activations, True),
        ("tet_activations", None if state.tets is None else state.tets.rows, control.tet_activations, False),
        ("tri_activations", None if state.tris is None else state.tris.rows, control.tri_activations, False),
    ]
    launches = [item for item in launches if item[1] is not None and item[1].shape[0] and item[2] is not None]
    if not launches:
        return
    state.found.zero_()
    for _, rows, activations, surface in launches:
        wp.launch(
            _flag_activations,
            rows.shape[0],
            inputs=[rows, activations, int(surface)],
            outputs=[state.found],
            device=solver.model.device,
        )
    if not state.found.numpy().any():
        return
    for name, rows, activations, surface in launches:
        index, values = rows.numpy(), activations.numpy()
        k = _first_refused(values[index], surface)
        if k is not None:
            row = int(index[k])
            raise NotImplementedError(_refusal(f"the step's control.{name}", row, float(values[row]), surface))


# ---------------------------------------------------------------- hooks
def build(solver: SolverUIPC, scene) -> None:
    """The rows of the elements the scene gave a rest scale, and of the triangles on a tetrahedral body."""
    model, device = solver.model, solver.model.device
    tets, tris = element_rows(model)
    if solver._parts.elastic_tet_rows is not None:
        tets = solver._parts.elastic_tet_rows
    if solver._parts.cloth_tri_rows is not None:
        tris = solver._parts.cloth_tri_rows
    kinds = [
        None if not len(rows) else _Kind(wp.array(rows.astype(np.int32), dtype=wp.int32, device=device), power)
        for rows, power in ((tets, 1.0 / 3.0), (tris, 0.5))
    ]
    surface = wp.array(surface_rows(model).astype(np.int32), dtype=wp.int32, device=device)
    solver._features.activations = _State(*kinds, surface, wp.zeros(2, dtype=wp.int32, device=device))


def engine_inputs(solver: SolverUIPC, inputs: dict) -> None:
    """The rest scales of an engine made from the scene."""
    state = solver._features.activations
    if state is None or (state.tets is None and state.tris is None):
        return
    found = solver._uipc_warp.arrays.rest_scales(inputs["elements"])
    for kind, scale in ((state.tets, found.tetrahedra), (state.tris, found.triangles)):
        if kind is not None:
            if scale is None or scale.shape[0] != kind.rows.shape[0]:
                raise RuntimeError("SolverUIPC: the engine's rest scales are not those of the scene's elements.")
            kind.scale = scale


def prepare(solver: SolverUIPC, state_in: State, control: Control, dt: float) -> None:
    """The step's rest scales from ``control``, on the device."""
    if solver._features.activations is not None:
        _write(solver, control)


def _write(solver: SolverUIPC, control: Control) -> None:
    """Every rest scale from the activations of ``control``; 1 where it holds none."""
    state, device = solver._features.activations, solver.model.device
    for kind, activations in ((state.tets, control.tet_activations), (state.tris, control.tri_activations)):
        if kind is None or kind.scale is None:
            continue
        if activations is None:
            kind.scale.fill_(1.0)
            continue
        wp.launch(
            _write_scales,
            kind.rows.shape[0],
            inputs=[kind.rows, activations, wp.float64(kind.power)],
            outputs=[kind.scale],
            device=device,
        )
