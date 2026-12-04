# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Configuration validation, version bounds, and default Newton tolerances for :class:`SolverUIPC`."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np

from . import features

if TYPE_CHECKING:
    from newton import Model

# The libuipc-warp versions SolverUIPC takes, in PEP 440 order (_version_key): from the release _UIPC_WARP_MINIMUM, whose
# development builds sort before it and are refused, up to, and not including, _UIPC_WARP_BELOW, the first development
# build of the next minor release. A later extension that SolverUIPC calls raises _UIPC_WARP_MINIMUM to the 0.6 release
# that has it. libuipc-warp is 0.x, where a minor release may change its interface incompatibly (0.6.0 did), so the next
# one is refused until SolverUIPC is tested with it. And how to install the newest release that SolverUIPC is tested
# with, as every hint and the guide (docs/solvers/uipc.rst) give it, since libuipc-warp's main branch moves on to the
# next minor release: move both to a later 0.6 tag once it is tested.
_UIPC_WARP_MINIMUM = "0.6.0"
_UIPC_WARP_BELOW = "0.7.0.dev0"
_UIPC_WARP_INSTALL = "pip install git+https://github.com/OrangeEarth15/libuipc-warp@v0.6.0"
# grow-and-redo attempts of an eager step whose contact lists keep overflowing, as libuipc-warp's FrameRunner
_MAX_REGROWS = 8
# libuipc's strength ratio of a joint (the default of its joints' apply_to): the default joint_strength_ratio
_JOINT_STRENGTH_RATIO = 100.0
# the default barrier stiffness kappa [Pa], and libuipc's strength ratio of a soft transform constraint, the default
# kinematic_strength_ratio
_KAPPA = 1.0e9
_KINEMATIC_STRENGTH_RATIO = 100.0
# the d_hat [m] at which a contact pair takes the barrier stiffness kappa: libuipc-warp's gap barrier, whose stiffness a
# pair of another d_hat takes scaled by (_KAPPA_D_HAT / d_hat)^3, so that a load rests at one share of d_hat whatever
# d_hat and the contact thickness are (see The barrier distance d_hat in Newton's UIPC solver guide); None: libuipc's
# barrier with kappa as it is, which adaptive_kappa, libuipc's stiffness policy for that barrier, takes
_KAPPA_D_HAT = 0.01
# the default friction_relags under integrator="bdf2": the most re-lags of a step's friction; a step stops at the first
# that converges at once, after one or two on Newton's sliding boxes (docs/solvers/uipc.rst > "Friction lagged again")
_BDF2_FRICTION_RELAGS = 4

# the Newton loop's defaults (_default_tolerances): steps solved to their tolerance, without libuipc's semi-implicit
# exit, the velocity tolerance at _FRICTION_TOLERANCE times the friction's smoothing speed eps_velocity, at most
# libuipc's 0.05 m/s, and the rotation tolerance at libuipc's ratio to it (0.1 1/s to 0.05 m/s); and for an entry of a
# coupled solver with proxies converged steps, at which the feedback of an impact stays within 1% of the converged one in
# the measured scenes (docs/solvers/uipc.rst > "Tolerances", "Coupling")
_VELOCITY_TOL_MAX = 0.05
_TRANSRATE_PER_VELOCITY = 2.0
_PROXY_TOLERANCES = {"newton_velocity_tol": 5.0e-4, "newton_transrate_tol": 1.0e-3, "semi_implicit": False}
# the PCG's relative tolerance on r^T z: libuipc's 1e-3 leaves the motion of a part much stiffer than it is heavy, such
# as light cloth, short of the Newton step, so that the part loses momentum (docs/solvers/uipc.rst > "Tolerances")
_LINEAR_TOL_RATE = 1.0e-6
# the Newton tolerances, as a fraction of eps_velocity, that every model takes by default (_default_tolerances), and a
# model with friction on its joints or tendons for the rotation too (_newton_tolerances): the largest at which a joint
# under 1.5 times its friction slides at (f - F) / I to 1% whatever
# its axis. Newton's steps inside the smoothing band are short, the first about f / (2 F) eps_velocity, the smallest
# about sqrt(f / F - 1) eps_velocity, and the test takes a step's largest component, 1 / sqrt(3) of it for an axis along
# a diagonal: measured, 1.5 F slides up to 0.7 eps_velocity along a coordinate axis and up to 0.4 along the diagonal. A
# load nearer the friction needs less (1.2 F slides up to 0.45 and 0.25, 1.1 F up to 0.3 and 0.1).
_FRICTION_TOLERANCE = 0.4
# AL-IPC's decay of the weight of a pair that has opened: the paper's 0.9 (Zheng, Luo and Li), under which a stack of
# boxes comes to rest, where libuipc's default 0.3 drops the pair within three outer updates (docs/solvers/uipc.rst >
# "AL-IPC contact")
_AL_DECAY_FACTOR = 0.9
# the counters of libuipc-warp's frame_stats() that SolverUIPC.frame_stats() returns, the ones it documents
_FRAME_STATS = ("newton_iterations", "pcg_iterations", "line_search_trials", "converged")


# PEP 440's order of a release's pre-releases and development builds: X.devN < XaN < XbN < XrcN < X
_PRE_RELEASE_RANK = {".dev": 0, "a": 1, "b": 2, "rc": 3, None: 4}


def _version_key(version: str) -> tuple[int, ...]:
    """``version`` as a key in PEP 440 order, as Newton's tests compare Warp's versions (``0.5.0.dev0`` before
    ``0.5.0``, ``0.5.1.dev0`` after it): the release numbers, padded to three, then the rank and the number of a
    pre-release or development suffix; what follows them, such as a local label, is ignored. A version without
    release numbers sorts first."""
    match = re.match(r"(\d+(?:\.\d+)*)(?:(\.dev|a|b|rc)(\d+))?", version)
    if match is None:
        return ()
    release, pre, number = match.groups()
    numbers = (*(int(part) for part in release.split(".")), 0, 0)[:3]
    return (*numbers, _PRE_RELEASE_RANK[pre], int(number or 0))


def _default_tolerances(proxies: bool, eps_velocity: float) -> dict:
    """The Newton loop's defaults (docs/solvers/uipc.rst > "Tolerances"): ``newton_velocity_tol`` at
    ``_FRICTION_TOLERANCE`` times ``eps_velocity``, at most ``_VELOCITY_TOL_MAX``, ``newton_transrate_tol`` at
    ``_TRANSRATE_PER_VELOCITY`` times it, and no semi-implicit exit; for an entry of a coupled solver with proxies
    ``_PROXY_TOLERANCES``. The friction is smoothed below ``eps_velocity`` and stiff there, so Newton's updates within
    that band are short: a loop that may end above ``_FRICTION_TOLERANCE`` times it leaves a sliding or sticking contact
    undecided, as it does a joint's friction (``_newton_tolerances``). libuipc's 0.05 m/s with its exit, which ends a
    step after six Newton iterations, left Newton's softbody_gift 14 cm from the converged run after a second and
    cloth_hanging 7.6 mm after two, and a box sliding against friction 3% short; at ``eps_velocity`` itself a cloth on a
    box that jumps up crumpled, as it does neither in converged steps nor here."""
    if proxies:
        return dict(_PROXY_TOLERANCES)
    velocity = min(_FRICTION_TOLERANCE * float(eps_velocity), _VELOCITY_TOL_MAX)
    return {
        "newton_velocity_tol": velocity,
        "newton_transrate_tol": _TRANSRATE_PER_VELOCITY * velocity,
        "semi_implicit": False,
    }


def _newton_tolerances(
    model: Model, given: dict[str, float | None], defaults: dict, eps_velocity: float
) -> tuple[dict[str, float], list[str]]:
    """The Newton tolerances of a solve of ``model``, the one place that decides their defaults, and those of the given
    ones that are too loose for its friction, as ``"name value"``.

    A tolerance the caller gave (not None in ``given``) is kept whatever its value. One left unset takes its value in
    ``defaults`` (``_default_tolerances``), at most
    ``_FRICTION_TOLERANCE`` times ``eps_velocity`` for a model with friction on any joint or tendon
    (``features.joint_terms.has_friction``). libuipc's Newton loop ends when its step is below the tolerance, and within
    its smoothing band the friction is so stiff that Newton's steps there are short, the first from rest about
    ``f / (2 F)`` times ``eps_velocity`` for a load ``f`` above the friction ``F``: at the default tolerances the loop
    would end inside the band, and a joint loaded beyond its friction would creep instead of sliding. A given tolerance
    above the bound is returned among the loose ones. (The capstan friction of Newton's own tendons is smoothed far
    below any tolerance and takes a second Newton direction instead: ``features.routed_tendons.newton_min_iter``.)"""
    friction = features.joint_terms.has_friction(model)
    bound = _FRICTION_TOLERANCE * eps_velocity
    values, loose = {}, []
    for name in ("newton_velocity_tol", "newton_transrate_tol"):
        value = given[name]
        if value is None:
            value = min(defaults[name], bound) if friction else defaults[name]
        elif friction and value > bound:
            loose.append(f"{name.replace('_tol', '_tolerance')} {value:g}")
        values[name] = value
    return values, loose


def _list_limit_message(error, grown: bool) -> str:
    """What makes a contact list longer than libuipc-warp can hold (its ``ContactListLimit`` ``error``), in the terms of
    SolverUIPC's inputs: the number of contact primitives the shapes are laid out as and how many of them come close,
    and, for lists grown after a step that overflowed (``grown``), bodies whose affine maps left the rotations."""
    kind = {"PP": "point-point", "PE": "point-edge", "EE": "edge-edge", "PT": "point-triangle"}.get(error.list, "")
    when = "the lists grown after a step that overflowed would need" if grown else "the model's contact lists need"
    cause = (
        " A step's lists also grow when bodies lose their shape: a body whose affine map strays far from a rotation, "
        "which the default body_stiffness allows where it lowers libuipc's stiffness, sweeps over everything near it; "
        "pass body_stiffness=1e8, libuipc's stiffness, where rods are twisted or loaded hard."
        if grown
        else ""
    )
    return (
        f"SolverUIPC: {when} {error.pairs} {kind} candidate pairs in one list, more than the {error.limit} (2^28) a "
        "list of libuipc-warp holds. The candidates grow with the triangles and edges the shapes are laid out as and "
        "with how many of them come within d_hat of each other: give mesh shapes fewer triangles and cylinders, cones "
        "and ellipsoids fewer body_shape_segments, keep spheres and capsules at their centres "
        f"(body_rounded_shapes='exact', the default), or pass a smaller contact_d_hat.{cause}"
    )


def _check_choice(name: str, value: str, accepted: tuple) -> None:
    """``ValueError`` unless ``value`` is one of ``accepted``, the values of libuipc's config key that ``name`` sets."""
    if value not in accepted:
        raise ValueError(f"SolverUIPC: {name} must be one of {', '.join(map(repr, accepted))}, got {value!r}.")


def validate_config(cfg) -> None:
    """Validate every field of a ``SolverUIPC.Config`` and check cross-field consistency."""
    for name, accepted in (
        ("contact_constitution", ("ipc", "al-ipc")),
        ("integrator", ("bdf1", "bdf2")),
        ("body_rounded_shapes", ("exact", "mesh")),
        ("pcg_preconditioner", ("diag", "mas")),
    ):
        _check_choice(name, getattr(cfg, name), accepted)
    if cfg.kinematic_motion is not None:
        _check_choice("kinematic_motion", cfg.kinematic_motion, ("jump", "aim"))
    eps = cfg.contact_friction_epsilon
    if not (np.isfinite(eps) and eps > 0.0):
        raise ValueError(f"SolverUIPC: contact_friction_epsilon must be finite and positive, got {eps}.")
    thick = cfg.contact_mesh_thickness
    if isinstance(thick, str):
        if thick != "radius":
            raise ValueError(
                f"SolverUIPC: contact_mesh_thickness must be 'radius' or a finite non-negative number, got {thick!r}."
            )
    elif not (np.isfinite(thick) and thick >= 0.0):
        raise ValueError(f"SolverUIPC: contact_mesh_thickness must be finite and not negative, got {thick}.")
    if not isinstance(cfg.contact_mesh_self_collision, bool):
        raise ValueError(
            f"SolverUIPC: contact_mesh_self_collision must be a bool, got {cfg.contact_mesh_self_collision!r}."
        )
    if cfg.cloth_strain_rate is not None and not (np.isfinite(cfg.cloth_strain_rate) and cfg.cloth_strain_rate >= 0.0):
        raise ValueError(f"SolverUIPC: cloth_strain_rate must be finite and not negative, got {cfg.cloth_strain_rate}.")
    for name in (
        "joint_strength_ratio",
        "kinematic_strength_ratio",
    ):
        value = getattr(cfg, name)
        if not (np.isfinite(value) and value >= 0.0):
            raise ValueError(f"SolverUIPC: {name} must be finite and not negative, got {value}.")
    for name in ("contact_kappa", "contact_d_hat", "body_stiffness", "newton_velocity_tolerance",
                 "newton_transrate_tolerance"):  # fmt: skip
        value = getattr(cfg, name)
        if value is not None and not (np.isfinite(value) and value > 0.0):
            raise ValueError(f"SolverUIPC: {name} must be None or finite and positive, got {value}.")
    for name, least in (
        ("body_shape_segments", 3),
        ("newton_max_iterations", 1),
        ("newton_semi_implicit_k_min", 0),
        ("line_search_max_iterations", 1),
    ):
        value = getattr(cfg, name)
        if not (np.isfinite(value) and value >= least and value == int(value)):
            raise ValueError(f"SolverUIPC: {name} must be a whole number of at least {least}, got {value}.")
    relags = cfg.contact_friction_relags
    if relags is not None and not (np.isfinite(relags) and relags >= 0 and relags == int(relags)):
        raise ValueError(
            f"SolverUIPC: contact_friction_relags must be None or a whole number of at least 0, got {relags}."
        )
    if not (np.isfinite(cfg.pcg_tolerance) and cfg.pcg_tolerance > 0.0):
        raise ValueError(f"SolverUIPC: pcg_tolerance must be finite and positive, got {cfg.pcg_tolerance}.")
    if not (np.isfinite(cfg.tendon_activation_tol) and 0.0 <= cfg.tendon_activation_tol < 1.0):
        raise ValueError(
            "SolverUIPC: tendon_activation_tol must be between 0 (inclusive) and 1 (exclusive), "
            f"got {cfg.tendon_activation_tol}."
        )
    if cfg.contact_constitution == "al-ipc":
        if cfg.contact_kappa != _KAPPA:
            raise ValueError(
                "SolverUIPC: contact_kappa sets the stiffness of the barrier, which contact_constitution='al-ipc' "
                f"does not use; leave it at its default {_KAPPA:g}, got {cfg.contact_kappa}."
            )
        if relags:
            raise ValueError(
                "SolverUIPC: contact_friction_relags lags the barrier's friction again, which "
                f"contact_constitution='al-ipc' does not use; leave it at None or 0, got {relags}."
            )
    if cfg.kinematic_strength_ratio != _KINEMATIC_STRENGTH_RATIO and cfg.kinematic_motion == "jump":
        raise ValueError(
            "SolverUIPC: kinematic_strength_ratio sets the strength of the aims of kinematic_motion='aim', which "
            f"kinematic_motion='jump' does not use; leave it at its default {_KINEMATIC_STRENGTH_RATIO:g}, got "
            f"{cfg.kinematic_strength_ratio}."
        )
