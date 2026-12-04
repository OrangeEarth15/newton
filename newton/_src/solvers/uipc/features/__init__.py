# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""SolverUIPC's features beyond libuipc's own, one module each, and the points at which the solver calls them.

A feature is Newton input that libuipc has no term for. Each module extends one of the solver's core modules, whose
content it completes with libuipc-warp's extensions:

- ``damping``: the damping of springs, particle-body attachments, triangles, tetrahedra and bending edges, and drag and
  lift; extends ``scene``, which lays out those elements;
- ``d6``: revolute, prismatic and D6 joints of any axes (universal joints among them), with the terms of their degrees
  of freedom, and the terms of free joints' translations; extends ``joints``, which gives it those joints;
- ``joint_terms``: mimic joints and MuJoCo's fixed tendons, as terms on the d6 module's joint coordinates; extends
  ``joints``;
- ``distance``: distance joints with a range, and what distance joints do not take; extends ``joints``, which offers
  it those joints;
- ``ball``: the drives, springs, damping, armature, friction, limits and velocity limits of ball joints and of free
  joints' rotations; extends ``joints``;
- ``rods``: rod joints; extends ``joints``, which offers it the rod joints;
- ``tendons``: MuJoCo's spatial tendons, paths between the bodies' sites; extends ``joints``, as terms between bodies;
- ``routed_tendons``: Newton's own tendons, cables routed over anchors, pinholes and rollers; extends ``joints``, as
  terms between bodies, and gives the solver the tendon attributes and state history of SolverXPBD and SolverVBD;
- ``surface_velocity``: the surface velocity of a mesh, which friction measures slip against; extends ``contacts``;
- ``contact_damping``: a viscous force on the normal motion of surfaces in contact; extends ``contacts``;
- ``activations``: the activations of tetrahedra and cloth triangles, as rest scales; extends ``scene``, which gives
  those elements their rest scales;
- ``equality``: MuJoCo's CONNECT and WELD equality rows that no loop joint holds, as spherical and fixed joints;
  extends ``joints``, after whose rows it adds its own.

A module holds what SolverUIPC does with its feature, and what it refuses of it.

The solver calls every module that defines a hook, in the order of ``FEATURES``, at these points; every hook is
optional, and a module without it has nothing to do there:

- ``check(model, options, at)``: raise ``NotImplementedError`` for what the module refuses of ``model`` at the check
  ``at`` names, among the solver's own checks: ``"tendons"`` (after the body variants, before the muscles),
  ``"constraints"`` (before MuJoCo's equality rows), ``"joints"`` (after the joints' own checks), ``"springs"`` and
  ``"attachments"`` (before the other checks of springs and of particle-body attachments) and ``"shapes"`` (the last
  check of the model), when the solver is built and when it builds its solve again; the constraints and the attachments
  also when ``notify_model_changed`` reports ``CONSTRAINT_PROPERTIES``; and ``"options"``, among the checks of the
  constructor's options. ``options`` is ``FeatureOptions``.
- ``joint_refusal(category, dofs)``: what the module refuses of the joints' degrees of freedom in ``category``, as
  ``(dof, message)`` for the first such degree of freedom, or None. ``joints._check_joints`` asks for the categories
  ``"friction"``, then ``"armature"``, ``"drive"``, ``"limit"`` and ``"velocity"``, among its own checks, and raises the refusal of
  the lowest degree of freedom of all modules. ``dofs`` is ``joints._JointDofs``: per degree of freedom its joint and
  the type that joint maps onto, the model's per-DOF arrays, and the message of a refusal.
- ``build(solver, scene)``: when the solve is built, after the solver has laid its own content out in ``scene``
  (libuipc-warp's ``ArrayScene``) and before the scene's layout and the engine are made from it.
- ``engine_inputs(solver, inputs)``: when an engine is made from the scene, with the engine's keyword arguments (the
  dict that ``ArrayScene.engine_inputs`` returns, the solver's external forces appended to ``inputs["elements"]``)
  before the engine is made from them: a module adds its element groups to ``inputs["elements"]`` and its extensions to
  ``inputs["extensions"]``. ``SimEngine.grow()`` keeps them in place when contact lists overflow.
- ``prepare(solver, state_in, control, dt)``: in every step, after the solver has written the step's inputs (external
  forces, joint terms, stitch and body stiffness) and before the frame is enqueued; inside a graph capture too, so a
  module only enqueues device work there. ``solver._observables`` is then the observables container the step was
  given (None for none).
- ``finish(solver, state_out, observables)``: in every step whose ``state_out`` is written (a step that fails in some
  independent worlds alone among them), after ``state_out`` and the observables.
- ``notify(solver, flags)``: in ``notify_model_changed``, after the solver's own checks, when they do not build the
  solve again already: returns whether the solve must be built again, and otherwise writes what it takes in place.
- ``masses_changed(solver, mass)``: in ``notify_model_changed`` with ``BODY_INERTIAL_PROPERTIES`` that does not build
  the solve again, with the new masses of the scene's affine bodies (Newton's bodies', then the world's 0): a module
  whose penalties scale with the masses of the bodies they join makes them anew (libuipc-warp's ``set_body_masses``).
- ``reset(solver, world_mask)``: in ``SolverUIPC.reset`` once the solve is built, with its ``world_mask``, for a module
  that keeps a state across steps; on the device only, since a reset may be captured.
- ``reset_state(solver, state, world_mask)``: after every module's ``reset``, with the state the reset was given, for a
  module whose state a ``State`` carries (the routed tendons' history); on the device only.
- ``parent_terms(solver, engine)``: when ``BODY_PARENT_F`` reads the joints' terms of ``engine`` (``observables``): a
  module whose element groups are terms of a joint returns them, as ``(group, the joint of every element)`` pairs
  (-1 for an element of no joint).

A module keeps what it needs from one hook to the next in its field of ``solver._features`` (``FeatureState``), which
its ``build`` sets; nothing else of the module lives on the solver, but for the public attributes Newton's other solvers
give for the same input (the routed tendons' ``tendon_*`` arrays).

The d6 module is also offered the D6 joints of an axis (``d6.take_d6``), the distance module the distance joints with
a range (``distance.take_distance``), and the rods module the rod joints (``rods.take_rods``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import (
    activations,
    ball,
    contact_damping,
    d6,
    damping,
    distance,
    equality,
    joint_terms,
    rods,
    routed_tendons,
    surface_velocity,
    tendons,
)

if TYPE_CHECKING:
    import warp as wp

    from newton import Control, Model, ModelFlags, State
    from newton.solvers import SolverBase

    from ..joints import _JointDofs
    from ..solver_uipc import SolverUIPC

# the feature modules, in the order the solver calls them
FEATURES = (
    damping,
    tendons,
    routed_tendons,
    d6,  # before joint_terms, whose terms read its group
    joint_terms,
    distance,
    ball,
    rods,
    surface_velocity,
    contact_damping,
    activations,
    equality,
)


@dataclass
class FeatureState:
    """What the feature modules keep of a solver (``SolverUIPC._features``), one field per module: None until the
    module's ``build`` makes it, and for a module with nothing to keep in that solve."""

    damping: damping._Plan | None = None
    tendons: tendons._State | None = None
    routed_tendons: routed_tendons._State | None = None
    d6: d6._State | None = None
    joint_terms: joint_terms._State | None = None
    distance: distance._Ranges | None = None
    ball: ball._State | None = None
    rods: rods._State | None = None
    surface_velocity: surface_velocity._Belts | None = None
    contact_damping: contact_damping._Damping | None = None
    activations: activations._State | None = None
    equality: equality._State | None = None


@dataclass(frozen=True)
class FeatureOptions:
    """The constructor options of :class:`~newton.solvers.SolverUIPC` that the feature modules' checks read."""

    contact_damping: float | str | None = None


def _hooks(name: str) -> list:
    """The modules' hook ``name``, of the modules that define it, in the order of ``FEATURES``."""
    return [hook for feature in FEATURES if (hook := getattr(feature, name, None)) is not None]


def check(model: Model, options: FeatureOptions, at: str) -> None:
    """Every module's refusals of ``model`` at the check ``at``, in the order of ``FEATURES``."""
    for hook in _hooks("check"):
        hook(model, options, at)


def joint_refusal(category: str, dofs: _JointDofs) -> tuple[int, str] | None:
    """Of the modules' refusals of the joints' degrees of freedom in ``category``, the one of the lowest degree of
    freedom, as ``(dof, message)``, or None."""
    found = [refusal for hook in _hooks("joint_refusal") if (refusal := hook(category, dofs)) is not None]
    return min(found, key=lambda refusal: refusal[0]) if found else None


def build(solver: SolverUIPC, scene) -> None:
    """Every module's work when the solve is built (``scene``: the solver's ``ArrayScene``)."""
    for hook in _hooks("build"):
        hook(solver, scene)


def engine_inputs(solver: SolverUIPC, inputs: dict) -> None:
    """Every module's additions to the inputs of an engine made from the scene."""
    for hook in _hooks("engine_inputs"):
        hook(solver, inputs)


def prepare(solver: SolverUIPC, state_in: State, control: Control, dt: float) -> None:
    """Every module's work of a step before its frame is enqueued."""
    for hook in _hooks("prepare"):
        hook(solver, state_in, control, dt)


def finish(solver: SolverUIPC, state_out: State, observables: SolverBase.Observables | None) -> None:
    """Every module's work of a step after ``state_out`` and the observables are written."""
    for hook in _hooks("finish"):
        hook(solver, state_out, observables)


def notify(solver: SolverUIPC, flags: ModelFlags | int) -> bool:
    """Every module's response to ``notify_model_changed(flags)``: whether one of them needs the solve built again. The
    modules after the first that does are not asked, since the solve built again takes the model as it is."""
    return any(hook(solver, flags) for hook in _hooks("notify"))


def masses_changed(solver: SolverUIPC, mass) -> None:
    """Every module's penalties that scale with the masses of the bodies they join, made anew for the masses ``mass``
    of the scene's affine bodies (``joints._masses_changed``)."""
    for hook in _hooks("masses_changed"):
        hook(solver, mass)


def reset(solver: SolverUIPC, world_mask: wp.array | None) -> None:
    """The work of the modules that keep a state across steps in ``SolverUIPC.reset(state, world_mask)``."""
    for hook in _hooks("reset"):
        hook(solver, world_mask)


def reset_state(solver: SolverUIPC, state: State | None, world_mask: wp.array | None) -> None:
    """The work of the modules whose state a ``State`` carries, after ``reset``, with the state the reset was given."""
    for hook in _hooks("reset_state"):
        hook(solver, state, world_mask)


def parent_terms(solver: SolverUIPC, engine) -> list:
    """Every module's joint terms of ``engine`` for ``BODY_PARENT_F``, as ``(element group, the joint of every
    element)`` pairs, in the order of ``FEATURES``."""
    return [term for hook in _hooks("parent_terms") for term in hook(solver, engine)]
