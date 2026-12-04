# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared MuJoCo ``solref`` / ``solimp`` limit conversion and articulation inertia helpers for tendon features."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

import newton

if TYPE_CHECKING:
    from newton import Model

# MuJoCo's defaults for tendon_solref_limit (timeconst, dampratio) and force-space mode enum
_DEFAULT_SOLREF = (0.02, 1.0)
_SOLREF_FORCE_SPACE = 0


def eval_fk_and_mass_matrix(model: Model) -> tuple[newton.State, np.ndarray]:
    """Evaluate forward kinematics and the joint-space mass matrix (including armature) at ``model.joint_q``."""
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    H = newton.eval_mass_matrix(model, state).numpy().astype(np.float64)
    return state, H


def solref_to_gains(T: float, zeta: float, d_max: float, invweight: float) -> tuple[float, float]:
    """Convert MuJoCo ``(T, zeta)``, ``d_max`` (``solimp[1]``) and ``invweight`` to force-space ``(ke, kd)``."""
    w = invweight * (1.0 - float(d_max))
    if w <= 0.0:
        return 0.0, 0.0
    return 1.0 / (T * T * zeta * zeta * w), 2.0 / (T * w)
