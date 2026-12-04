# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Incremental Potential Contact (IPC) solver backed by libuipc-warp."""

from __future__ import annotations

import gc
import logging
import re
import warnings
from dataclasses import dataclass, replace
from enum import IntFlag
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import warp as wp
from newton.solvers.experimental.coupled import CouplingInterface

from newton import Contacts, Control, Model, ModelBuilder, ModelFlags, NewtonWarning, State, StateFlags
from newton.solvers import SolverBase

from . import coupling as coupling_module
from . import features
from . import notify as notify_module
from . import observables as observables_module
from . import status as status_module
from .config import (
    _AL_DECAY_FACTOR,
    _BDF2_FRICTION_RELAGS,
    _FRAME_STATS,
    _FRICTION_TOLERANCE,
    _JOINT_STRENGTH_RATIO,
    _KAPPA,
    _KAPPA_D_HAT,
    _KINEMATIC_STRENGTH_RATIO,
    _LINEAR_TOL_RATE,
    _MAX_REGROWS,
    _UIPC_WARP_BELOW,
    _UIPC_WARP_INSTALL,
    _UIPC_WARP_MINIMUM,
    _default_tolerances,
    _list_limit_message,
    _newton_tolerances,
    _version_key,
    validate_config,
)
from .contacts import (
    _check_al_ipc,
    _contact_elements,
    _Export,
    _make_contact_export,
    _refuse_contact_rows,
    _unread_materials,
    _write_contacts,
)
from .joints import (
    _add_joints,
    _distance_penalties,
    _joint_inputs_now,
    _JointOptions,
    _Joints,
    _masses_changed,
    _plan_distance_joints,
    _write_joint_controls,
)
from .kernels_forces import (
    _joint_wrenches,
    _particle_accelerations,
    _write_body_wrenches,
)
from .kernels_state import (
    _aim_kinematic_bodies,
    _aim_kinematic_particles,
    _any_selected,
    _count_step,
    _finish_stored_bodies,
    _gravity_changed,
    _load_bodies,
    _load_particles,
    _place_where,
    _release_held,
    _reset_joints,
    _reset_rows,
    _store_joints,
    _store_particles,
    _subscenes_selected,
)
from .notify import _check_supported
from .scene import (
    _BODY_KAPPA,
    _BODY_TURN,
    _BODY_TURN_MARGIN,
    _D_HAT,
    _ROD_STIFFNESS_RATIO,
    _add_cloth,
    _add_particles_and_tets,
    _add_shapes_and_bodies,
    _add_springs,
    _add_stitches,
    _aiming_particles,
    _attachment_penalties,
    _check_independent_content,
    _collect_planes,
    _default_kinematic_motion,
    _element_inputs_now,
    _Parts,
    _plan_attachments,
    _proxy_bodies,
    _proxy_particles,
    _scene_inputs_now,
    _set_d_hats,
    _Shapes,
    _subscene_of_shape,
    _world_gravity,
    _Worlds,
    _write_stitch_stiffness,
)
from .start_check import (
    _check_start,
    _measure_start,
    _separate_start,
    _solids,
    _start_d_hat_caps,
    _start_shift_arrays,
)

# typing.override from Python 3.12, typing_extensions' on Python 3.11, else no check, as Newton takes it
if TYPE_CHECKING:
    from typing_extensions import override
else:
    try:
        from typing import override
    except ImportError:
        try:
            from typing_extensions import override
        except ImportError:

            def override(method, /):
                return method


logger = logging.getLogger(__name__)


def _has_contact(layout) -> bool:
    """Whether the engine of a scene laid out as ``layout`` (an ``ArrayLayout``) has contact: its contact primitives are
    the finite-element vertices (particles, cloth and tetrahedra) and the surface vertices of the colliding shapes of the
    bodies and the obstacles, and without any of them the half planes have nothing to meet either."""
    bodies, obstacles = layout.body_vertex_offsets, layout.obstacle_offsets
    return bool(layout.n_fem or bodies[-1] > bodies[0] or obstacles[-1] > obstacles[0])


class SolverUIPC(SolverBase, CouplingInterface):
    """Incremental Potential Contact solver for soft bodies, cloth and rigid bodies.

    .. experimental::

        :class:`SolverUIPC`, its constructor options and its behavior may change without the normal deprecation
        period.

    Wraps the `libuipc-warp <https://github.com/OrangeEarth15/libuipc-warp>`_ engine,
    a Warp implementation of libuipc, through its array interface (no libuipc
    build is needed). Each :meth:`step` is one implicit time step, by default
    of implicit Euler (BDF1): a Newton iteration with a backtracking line
    search, a block-Jacobi PCG linear solve, barrier contact and continuous
    collision detection. ``integrator="bdf2"``,
    ``contact_constitution="al-ipc"`` and ``pcg_preconditioner="mas"`` take
    libuipc's BDF2, its augmented-Lagrangian contact and its MAS
    preconditioner instead. The rotation of a rigid body is integrated as a
    rigid body's. The Newton
    loop, the PCG loop and the line search run on the device under
    ``wp.capture_while``, so a step never synchronizes with the host when it
    is captured in a CUDA graph.

    The UIPC solver page, :doc:`/solvers/uipc`, describes how the solver takes
    every input of Newton's model, state and control. In short:

    - Particles, tetrahedra, cloth, springs and particle-body attachments
      are libuipc's finite elements and stitches (:ref:`uipc-model-content`).
    - Rigid bodies are libuipc's affine bodies, their shapes triangulated, a
      sphere or capsule its centre with its radius as contact thickness
      (:ref:`uipc-rigid-bodies`).
    - Contact acts between the pairs that Newton's collision settings let
      collide (:ref:`uipc-contact`).
    - Joints, rod joints and tendons are energies of the implicit step, joints
      penalties rather than hard constraints (:ref:`uipc-joints`); Newton's own
      tendons slide over their pinholes and rollers against capstan friction
      (:ref:`uipc-routed-tendons`).
    - Kinematic particles and bodies follow the poses of ``state_in``
      (:ref:`uipc-kinematic-bodies`).
    - Every world is solved as it would be alone, or all of them as one solve
      (:ref:`uipc-worlds`).

    What libuipc has no form for raises :class:`NotImplementedError` when the
    solver is constructed (:ref:`uipc-refused`), and so does a model on the CPU;
    :ref:`uipc-not-read` lists the inputs the solver does not read. The
    ``contacts`` argument of :meth:`step` is not read: the solver detects its
    own contacts. Surfaces that cross each other, or that start at or inside
    their contact thickness, are moved apart when the solver is built, by the
    smallest translations of the parts that move as one, with a warning; what
    no such move parts raises :class:`ValueError`, and a state written between
    steps that puts surfaces so fails the step (:ref:`uipc-start`).

    A step that is not captured checks how its solve ended: when a contact list
    overflowed it enlarges the lists and solves the step again, and when the
    step failed it raises :class:`RuntimeError`. A captured step cannot do
    either: request :attr:`SolverUIPC.ObservableKind.STATUS` with
    :meth:`observables`, pass the container to :meth:`step` and call
    :meth:`check_status` after every replay (:ref:`uipc-status`). The solver
    keeps positions and velocities in float64 and takes from ``state_in`` only
    what differs from what it wrote (:ref:`uipc-state`). With
    ``SolverBase.ObservableKind.CONTACT_F`` a step writes its own contacts and
    their forces into the step's :class:`~newton.Contacts`
    (:ref:`uipc-contact-output`), and the solver is an entry of Newton's coupled
    solvers (:ref:`uipc-coupling`).

    This solver requires the optional ``libuipc-warp`` package, 0.6.0 or a later 0.6 release (``import uipc_warp``).

    Args:
        model: The model to simulate.
        config: The solver's options (:class:`SolverUIPC.Config`), ``None`` for the defaults. The solver keeps a copy;
            :attr:`config` gives the values a solve takes.

    Note:
        A step ends once the Newton update moves no vertex by more than
        ``newton_velocity_tolerance * dt``: lower the tolerance where a body
        should gain less velocity per step (:ref:`uipc-tolerances`). A
        resting contact settles just inside ``d_hat``, which by default
        stays below the small features each part can touch and below the
        gaps of the start (:ref:`uipc-d-hat`). The barrier needs a gap at the
        start (:ref:`uipc-start`).
    """

    class ObservableKind(SolverBase.ObservableKind):
        """Standard and UIPC-specific observable kinds.

        Inherits all standard names from :class:`SolverBase.ObservableKind`.

        .. experimental::
        """

        STATUS = "status"
        """Per-world bitmask of :class:`SolverUIPC.StatusBits` for the most recent step."""

    @dataclass(eq=False)
    class Observables(SolverBase.Observables):
        """Standard and UIPC-specific observable arrays.

        .. experimental::
        """

        status: wp.array[wp.int32] | None = SolverBase.Observables.field(
            dtype=wp.int32, frequency=Model.AttributeFrequency.WORLD
        )
        """Per-world :class:`SolverUIPC.StatusBits` of the latest step, shape ``(world_count + 1,)``.

        With independent worlds (several worlds, the default) every world that holds unknowns gets its own mask, and
        the final entry, global world ``-1``, stays zero. With one world, or ``separate_worlds=False``, every world that owns
        particles or bodies gets the mask of the one solve, the final entry too when global particles or bodies are
        in it. Other entries stay zero.
        """

    class StatusBits(IntFlag):
        """Bits of the per-world ``Observables.status`` mask: how the solve of the step ended.

        The step failed, and its result must not be used, when a bit of :attr:`SolverUIPC.StatusBits.FAILED` is set. The three
        iteration limits are not failures, and neither is a bit of a later libuipc-warp outside
        :attr:`SolverUIPC.StatusBits.KNOWN`.
        """

        OVERFLOW = 1 << 0
        """A contact list overflowed and dropped pairs: the step ran without them. With independent worlds a world
        asked for more than its quota of the lists: the bit is in that world's entry alone, and that world is back at
        its state at the step's start. Set from then on until the lists are enlarged (:meth:`SolverUIPC.grow`, or an
        eager step)."""

        NONFINITE_ENERGY = 1 << 1
        """The line search met a non-finite energy."""

        NONFINITE_PCG_INIT = 1 << 2
        """The linear solve started from a non-finite residual."""

        NONFINITE_PCG_ITER = 1 << 3
        """The linear solve produced a non-finite residual."""

        INVALID_CCD_STEP = 1 << 4
        """Continuous collision detection admitted no step (a fraction that is not positive), as for a vertex
        that starts at or inside its contact thickness from a plane. Also set when a move written since the last
        step, a kinematic jump or a coupled solver's new proxy pose, meets a surface; the step then does not run
        (:ref:`uipc-kinematic-bodies`)."""

        THICKNESS_VIOLATED = 1 << 5
        """A contact pair started at or inside its contact thickness (surfaces in touching contact or
        intersecting). Also set when the positions a step takes from ``state_in`` without a sweep, as after a reset,
        put surfaces through each other or at or inside their contact thickness; the step then does not run
        (:ref:`uipc-start`)."""

        TRAVERSAL_EXHAUSTED = 1 << 6
        """A BVH traversal ran out of its node budget: contact candidates are missing."""

        LINE_SEARCH_LIMIT = 1 << 7
        """A line search ran out of its ``line_search_max_iterations`` trials."""

        NEWTON_LIMIT = 1 << 8
        """The Newton loop ran to ``newton_max_iterations`` without converging."""

        PCG_LIMIT = 1 << 9
        """A linear solve stopped at its iteration limit before it reached its tolerance; the Newton iteration went
        on from that solve's result, as libuipc's does."""

        INVALID_STITCH = 1 << 10
        """A stitch's stiffness or rest length written since the last step, through an attachment, a spring or a
        distance joint, is not finite or is negative; the step did not run."""

        FAILED = (
            OVERFLOW
            | NONFINITE_ENERGY
            | NONFINITE_PCG_INIT
            | NONFINITE_PCG_ITER
            | INVALID_CCD_STEP
            | THICKNESS_VIOLATED
            | TRAVERSAL_EXHAUSTED
            | INVALID_STITCH
        )
        """The bits of a failed step."""

        KNOWN = FAILED | LINE_SEARCH_LIMIT | NEWTON_LIMIT | PCG_LIMIT
        """Every bit this class names. A later libuipc-warp may set bits above them in the status mask (its
        ``FrameStatusFlags``): such a bit does not fail the step, and :meth:`SolverUIPC.check_status` warns, naming it
        as libuipc-warp does."""

    SUPPORTED_OBSERVABLES = frozenset({*observables_module.KINDS, ObservableKind.STATUS})

    # libuipc-warp, imported by the first solver
    _uipc_warp: ClassVar = None

    @dataclass
    class Config:
        """The options of :class:`SolverUIPC`, grouped by the prefix of their names: ``contact_*`` for the barrier and
        friction, ``body_*`` for rigid bodies and their shapes, ``kinematic_*`` for kinematic bodies and particles,
        ``joint_*`` for joints, ``newton_*``, ``line_search_*`` and ``pcg_*`` for the solve of a step.

        Build one, change its fields and pass it to the solver: ``SolverUIPC(model, SolverUIPC.Config(integrator="bdf2"))``.
        Its checks run when it is built and again when the solver is: :meth:`validate`. The solver keeps a copy, and
        :attr:`SolverUIPC.config` gives the values a solve takes, with what ``None`` resolves to there.

        .. experimental::
        """

        contact_constitution: str = "ipc"
        """``"ipc"``, barrier contact, or ``"al-ipc"``, libuipc's augmented-Lagrangian contact (see
        :ref:`uipc-al-ipc`)."""

        contact_kappa: float | None = _KAPPA
        """Barrier stiffness [Pa] of a contact pair whose ``d_hat`` is 1 cm; a pair of another ``d_hat`` takes it times
        ``(0.01 / d_hat)**3`` (``d_hat`` in metres), so that its force at a given share of ``d_hat`` is the same for
        every ``d_hat`` and contact thickness (see :ref:`uipc-d-hat`). ``None`` takes the lower bound of libuipc's
        scene-adaptive range, which follows each step's ``dt``, libuipc's default; with independent worlds every
        world's own range, that of the world alone (see :ref:`uipc-contact`). AL-IPC refuses any value but the
        default."""

        contact_d_hat: float | None = None
        """Barrier activation distance [m] of every shape and particle. ``None`` gives each its own: libuipc's 0.01 m, or
        less where it or what it can touch is small, and below the gaps at which it starts from what it can touch (see
        :ref:`uipc-d-hat`). A given value is kept, with a warning where parts start inside it."""

        contact_mesh_thickness: float | str = 0.0
        """Contact thickness [m] of the vertices of cloth and tetrahedra; free particles take their radius and shapes
        their margin (see :ref:`uipc-contact`). ``"radius"`` takes each connected cloth or soft body's
        :attr:`~newton.Model.particle_radius`, capped at a quarter of its shortest rest edge so non-adjacent faces do
        not overlap at rest. Per-part overrides may be authored via ``uipc:contact_mesh_thickness``
        (:meth:`SolverUIPC.register_custom_attributes`)."""

        contact_mesh_self_collision: bool = True
        """Whether connected cloth and tetrahedral meshes collide with themselves (see :ref:`uipc-contact`). ``False``
        disables self-contact on meshes while keeping mesh-to-mesh and mesh-to-shape contact. Per-part overrides may be
        authored via ``uipc:contact_mesh_self_collision`` (:meth:`SolverUIPC.register_custom_attributes`)."""

        contact_friction_epsilon: float = 0.01
        """Friction smoothing velocity [m/s], libuipc's ``eps_velocity``: below it static friction is a stiff spring."""

        contact_friction_relags: int | None = None
        """The most times a step whose Newton loop converged takes its friction again at its end and solves on, until
        one iteration with the new friction converges, so that friction takes the step's own normal forces (IPC's lagged
        iterations, see :ref:`uipc-friction-relags`). 0 is libuipc's friction, lagged at the step's start. ``None`` is 0
        under implicit Euler and 4 under ``integrator="bdf2"``, which hardly damps what the lag leaves. AL-IPC refuses
        any value but ``None`` and 0."""

        contact_damping: float | str | None = None
        """A damping of the motion of surfaces in contact along their normal, so that impacts lose energy (see
        :ref:`uipc-contact-damping`). ``None`` adds none, the contact's barrier and friction being its only forces; a
        number is every contact pair's coefficient [N s/m]; ``"material"`` takes
        :attr:`~newton.Model.shape_material_kd` and :attr:`~newton.Model.soft_contact_kd` as
        :class:`~newton.solvers.SolverVBD` combines them. AL-IPC refuses any value but ``None``."""

        body_stiffness: float | None = None
        """Orthogonality stiffness :math:`\\kappa` of rigid bodies [Pa] (libuipc's affine-body stiffness), taken as given
        at every step. ``None`` takes libuipc's 1e8 Pa, lowered for a body that turns in a step as far as the first
        Newton iteration needs to take four times that turn, at most 0.1 rad, in full; a body at rest keeps 1e8 Pa (see
        :ref:`uipc-rigid-bodies`)."""

        body_shape_segments: int = 24
        """Segments around a cylinder, cone or ellipsoid when it is triangulated, and around a sphere or capsule with
        ``body_rounded_shapes="mesh"``."""

        body_rounded_shapes: str = "exact"
        """How spheres and capsules collide: ``"exact"``, a sphere as its centre point and a capsule as its centre
        segment, each with its radius as contact thickness, which is the exact shape; or ``"mesh"``, triangulated with
        ``body_shape_segments`` as the other curved shapes (see :ref:`uipc-rounded-shapes`)."""

        kinematic_motion: str | None = None
        """How a kinematic body or particle follows ``state_in``: ``"aim"`` moves it inside the step toward the
        prescribed pose, so that contact and friction act on its motion, and ``"jump"`` writes the pose before the step,
        failing the step when the jump meets a surface. ``None`` picks ``"aim"`` on the barrier pipeline when every
        such body can aim, and ``"jump"`` otherwise (under AL-IPC, for such a body of the global world with independent
        worlds, or for one with a singular inertia); :attr:`SolverUIPC.config` gives the choice (see
        :ref:`uipc-kinematic-bodies`)."""

        kinematic_strength_ratio: float = _KINEMATIC_STRENGTH_RATIO
        """The strength ratio of the aims of ``kinematic_motion="aim"`` (libuipc's soft transform and position
        constraints). ``kinematic_motion="jump"``, and a solve that takes the jump, refuse a value other than the
        default."""

        joint_strength_ratio: float = _JOINT_STRENGTH_RATIO
        """Penalty of the joints relative to the mass of the dynamic bodies they join (libuipc's ``strength_ratio``; see
        :ref:`uipc-joints`)."""

        joint_velocity_limits: bool = True
        """Bound every degree of freedom's speed by its :attr:`~newton.Model.joint_velocity_limit` (see
        :ref:`uipc-joints`); with ``False`` the limits are not read."""

        tendon_activation_tol: float = 2.0e-3
        """Relative radius gap that an inactive dynamic roller of a tendon must cross before it joins the route, as
        for SolverXPBD and SolverVBD (see :ref:`uipc-routed-tendons`), in ``[0, 1)``."""

        cloth_strain_rate: float | None = None
        """Cloth membrane model and Baraff-Witkin strain-limiting coefficient :math:`\\eta`. ``None`` (the default) uses
        the isotropic stable Neo-Hookean membrane matching :class:`~newton.solvers.SolverVBD`, except on triangles whose
        per-triangle custom attribute ``uipc:cloth_strain_rate`` (:meth:`SolverUIPC.register_custom_attributes`) is
        positive, which use the strain-limiting Baraff-Witkin membrane with that :math:`\\eta`. A non-negative number
        selects the Baraff-Witkin membrane for all cloth triangles with that :math:`\\eta` (0 for quadratic, 100 for
        libuipc's default)."""

        integrator: str = "bdf1"
        """``"bdf1"`` (implicit Euler) or ``"bdf2"`` (see :ref:`uipc-bdf2`). Under either, the rotation of a rigid body
        is integrated as a rigid body's (see :ref:`uipc-rigid-bodies`)."""

        newton_max_iterations: int = 1024
        """Maximum Newton iterations per step."""

        newton_velocity_tolerance: float | None = None
        """Newton convergence tolerance on ``max |dx| / dt`` [m/s]. ``None``: 0.4 ``contact_friction_epsilon``, 4e-3 by
        default, at most libuipc's 0.05, so that a contact or a joint loaded near its friction slides or sticks as the
        friction says (see :ref:`uipc-tolerances`), or 5e-4 for an entry of a coupled solver with proxies (see
        :ref:`uipc-coupling`)."""

        newton_transrate_tolerance: float | None = None
        """Newton convergence tolerance on ``max |dA| / dt`` of rigid bodies [1/s]. ``None``: twice the default
        ``newton_velocity_tolerance`` per metre, libuipc's ratio (8e-3 by default), or 1e-3 with proxies, at most 0.4
        ``contact_friction_epsilon`` with friction on any joint or tendon (see :ref:`uipc-joint-terms`)."""

        newton_semi_implicit: bool | None = None
        """libuipc's semi-implicit early exit after ``newton_semi_implicit_k_min`` iterations of full feasible steps.
        ``None``: off, so that every step ends on its tolerance, but on, as in libuipc, under
        ``contact_constitution="al-ipc"`` (see :ref:`uipc-tolerances`). Under AL-IPC, whose step has no Newton
        tolerance, it enables the delay of AL-IPC's progress weight instead: without contact a step takes
        ``newton_semi_implicit_k_min`` Newton iterations, and one when ``False`` (see :ref:`uipc-al-ipc`)."""

        newton_semi_implicit_k_min: int = 6
        """Newton iterations before the semi-implicit exit applies."""

        line_search_max_iterations: int = 32
        """Maximum backtracking trials per Newton iteration."""

        pcg_tolerance: float = _LINEAR_TOL_RATE
        """Relative PCG tolerance on ``r^T M^-1 r``. The default, 1e-6, is tighter than libuipc's 1e-3, with which a
        part much stiffer than it is heavy, such as light cloth, loses momentum (see :ref:`uipc-tolerances`)."""

        pcg_preconditioner: str = "diag"
        """``"diag"`` (block diagonal) or ``"mas"`` for particles, cloth and tetrahedra (see :ref:`uipc-mas`)."""

        separate_worlds: bool = True
        """Solve every world apart from the others, as it would be alone, as :class:`~newton.solvers.SolverMuJoCo`'s
        ``separate_worlds`` does; with ``False`` the content of all worlds is one solve in which no world collides with
        another (see :ref:`uipc-worlds`)."""

        def __post_init__(self):
            self.validate()

        def validate(self) -> None:
            """Check every field and the fields against each other: ``ValueError`` for a value out of range or not one
            of a field's choices, and for a value other than the default of a field that the other fields leave unread
            (AL-IPC's barrier stiffness and friction, a jump's strength ratio)."""
            validate_config(self)

    def __init__(self, model: Model, config: SolverUIPC.Config | None = None):
        if not model.device.is_cuda:
            raise NotImplementedError(
                f"SolverUIPC: the model is on {model.device}; finalize it on a CUDA device. libuipc-warp runs on CUDA "
                "devices only."
            )
        super().__init__(model)
        config = self.Config() if config is None else replace(config)  # __post_init__ runs validate()
        self._options = config
        self.tendon_activation_tol = float(config.tendon_activation_tol)
        self._coupled_worlds = not config.separate_worlds
        self._joint_options = _JointOptions(velocity_limit=bool(config.joint_velocity_limits))
        self._feature_options = features.FeatureOptions(contact_damping=config.contact_damping)
        _check_supported(model, self._joint_options, self._feature_options)
        # the coefficients the solver does not read that it warned of, by name: each once per solver
        self._unread_warned: set[str] = set()
        self._warn_of_unread(materials=True, tendons=True, stacklevel=3)
        features.check(model, self._feature_options, "options")
        constitution, integrator = config.contact_constitution, config.integrator
        eps_velocity = config.contact_friction_epsilon
        friction_relags = config.contact_friction_relags
        if friction_relags is None:  # docs/solvers/uipc.rst > "Friction lagged again"
            friction_relags = _BDF2_FRICTION_RELAGS if integrator == "bdf2" and constitution == "ipc" else 0
        self._friction_relags = int(friction_relags)
        uipc_warp = self._import_uipc_warp()
        # an entry of a coupled solver with proxies takes converged steps unless told otherwise: a proxy's feedback is
        # the force of the step's contact terms at its end (docs/solvers/uipc.rst > "Coupling")
        proxies = _proxy_bodies(model).any() or _proxy_particles(model).any()
        self._tolerance_defaults = _default_tolerances(proxies, eps_velocity)
        # the Newton tolerances the caller gave (None: the default of _newton_tolerances, which every build decides
        # again, since it follows the model's friction)
        self._tolerances_given = {
            "newton_velocity_tol": config.newton_velocity_tolerance,
            "newton_transrate_tol": config.newton_transrate_tolerance,
        }
        self._defaults_lowered = False  # whether the last build lowered a default for friction (_set_newton_tolerances)
        tolerances, _ = _newton_tolerances(model, self._tolerances_given, self._tolerance_defaults, eps_velocity)
        semi_implicit = config.newton_semi_implicit
        if semi_implicit is None:
            # AL-IPC's step ends on its own progress weight, which the semi-implicit option delays by K_min Newton
            # iterations: libuipc's default there (docs/solvers/uipc.rst > "AL-IPC contact")
            semi_implicit = True if constitution == "al-ipc" else self._tolerance_defaults["semi_implicit"]
        self._d_hat_given = config.contact_d_hat is not None
        al = {"al_decay_factor": _AL_DECAY_FACTOR} if constitution == "al-ipc" else {}
        self._config = uipc_warp.SimConfig(
            kappa=config.contact_kappa,
            d_hat=_D_HAT if config.contact_d_hat is None else config.contact_d_hat,
            newton_max_iter=int(config.newton_max_iterations),
            **tolerances,
            linear_tol_rate=config.pcg_tolerance,
            line_search_max_iter=int(config.line_search_max_iterations),
            semi_implicit=bool(semi_implicit),
            semi_implicit_k_min=int(config.newton_semi_implicit_k_min),
            eps_velocity=eps_velocity,
            integrator=integrator,
            contact_constitution=constitution,
            fem_preconditioner=config.pcg_preconditioner,
            **al,
        )
        # a BDF2 history starts with an implicit Euler step: at the first step, and at every step from a state the
        # solver did not write (docs/solvers/uipc.rst > "BDF2")
        options = {"bdf2_start": "bdf1"} if integrator == "bdf2" else {}
        # the moves of kinematic bodies and particles between steps, and of a coupled solver's proxies, are swept from
        # where the last step left them: the barrier's step sweeps them at its start and fails on one that meets a
        # surface (docs/solvers/uipc.rst > "Kinematic bodies"), where its engine has contact (_make_engine); AL-IPC's
        # collision-free sweeps carry the kinematic bodies along and push what they meet (docs/solvers/uipc.rst >
        # "AL-IPC contact")
        self._al_sweep = constitution == "al-ipc"
        options["al_sweep_kinematic" if self._al_sweep else "sweep_kinematic"] = True
        # the rigid bodies' rotation as a rigid body's flight, under either integrator (docs/solvers/uipc.rst > "Rigid
        # bodies")
        options["affine_rotation"] = "rigid"
        if (
            self._friction_relags
        ):  # friction lagged again within a step (docs/solvers/uipc.rst > "Friction lagged again")
            options["friction_relags"] = self._friction_relags
        self._engine_options = options  # EngineOptions' arguments, which _make_engine gives every engine
        # contact_kappa=None: libuipc's stiffness policy of the scene, its range's lower bound at every dt
        self._adaptive_kappa = config.contact_kappa is None
        self._thickness = (
            config.contact_mesh_thickness
            if isinstance(config.contact_mesh_thickness, str)
            else float(config.contact_mesh_thickness)
        )
        self._mesh_self_collision = bool(config.contact_mesh_self_collision)
        self._cloth_strain_rate = None if config.cloth_strain_rate is None else float(config.cloth_strain_rate)
        self._body_kappa = None if config.body_stiffness is None else float(config.body_stiffness)
        self._joint_strength_ratio = float(config.joint_strength_ratio)
        self._shape_segments = int(config.body_shape_segments)
        self._rounded_shapes = config.body_rounded_shapes
        # kinematic_motion as given (None: the solver picks it, _resolve_kinematic_motion), and as the solve takes it
        self._kinematic_motion_given = config.kinematic_motion
        self._kinematic_motion = None
        self._aims = False
        self._kinematic_strength_ratio = float(config.kinematic_strength_ratio)
        self._dt = self._config.dt  # of the last step, which grow() solves again
        self._observables = None  # the observables container of the last step (None: none), which prepare reads
        # what the core modules lay out of the model for the steps, the notifications and the feature modules: the
        # scene's parts and the joints, new records for every solve _build_engine builds
        self._parts: _Parts | None = None
        self._joints: _Joints | None = None
        # what the feature modules keep from one hook to the next, one field per module (features.FeatureState)
        self._features = features.FeatureState()
        # what BODY_PARENT_F and BODY_QDD keep, made by the first container that requests one (observables)
        self._body_observables = None
        self._engine = None
        # a model without particles and bodies, which has no solve and whose steps write nothing
        self._empty = model.particle_count == 0 and model.body_count == 0
        # why the solver has no solve, when enlarging the contact lists failed (_regrow): its steps raise this until
        # notify_model_changed builds the solve again
        self._lost = None
        # several local worlds (_Worlds), solved apart from each other unless separate_worlds=False (_build_engine)
        self._worlds = None
        self._independent = False
        self._body_poses = None  # libuipc-warp's BodyPoses: rigid poses and twists from the affine bodies
        self._body_wrench = None  # libuipc-warp's ExternalWrench: external forces and torques on dynamic bodies
        self._turn_stiffness = None  # libuipc-warp's TurnStiffness: default per-turn body stiffness extension
        self._default_control = None  # the Control of a step given none, built once (_control_of_model)
        # CONTACT_F: whether a container requested it, and libuipc-warp's ContactForces of the engine then with what the
        # contact rows read (allocated with the request and with every engine built after it, outside any capture); and
        # for a coupled solver's proxies, whose feedback reads the same records
        self._contact_output = False
        self._contact_export: _Export | None = None
        # libuipc-warp's StartCheck of the engine, which checks the positions a step takes from state_in without a sweep
        # (_make_engine; None for an engine without contact), and its ContactExclusions (None without excluded pairs)
        self._start_check = self._contact_exclusions = None
        # the steps taken, counted on the device (a captured step counts at every replay), which the contact export's
        # records follow (contacts._contact_records)
        self._step_count = wp.zeros(1, dtype=wp.int64, device=model.device)
        # an entry of a coupled solver (coupling_notify_iteration_restarts): the status bits of its steps since
        # check_status() last read them, and the scratch word of one step's bits
        self._sticky_status = self._step_status = None
        # an entry of a coupler that restarts its steps (coupling_notify_iteration_restarts): the start of a coupled step
        # kept on the device, saved by the step after the coupler wrote the input state and restored by the step after
        # a restart's notification (_save_step, _restore_step); the (array, copy) of what the solver carries from step
        # to step (_allocate_restart)
        self._restarts = False
        self._save_pending = self._restore_pending = False
        self._carried = []
        # integrator="bdf2": the gravity of the steps and of the step before, on the device (_build_engine)
        self._gravity_now = self._gravity_last = None
        # the bounds that the gaps of the start put on the default d_hat, per shape and per particle, and the moves that
        # part the surfaces of the start, per body and per particle (_build_engine)
        self._d_hat_caps = None
        self._start_shift = None
        # the first step checks the bodies whose start the caller writes, on the device
        _check_start(self, self._build_engine())

    @override
    @classmethod
    def register_custom_attributes(cls, builder: ModelBuilder) -> None:
        """Register SolverUIPC custom model attributes under the ``uipc`` namespace.

        Declares:
          - ``uipc:cloth_strain_rate`` (per triangle, ``float32``, default ``0.0``): per-triangle Baraff-Witkin
            strain-limiting coefficient :math:`\\eta`. Triangles with a positive value use the strain-limiting
            Baraff-Witkin membrane with that :math:`\\eta`; triangles at ``0.0`` use the solver's default isotropic
            stable Neo-Hookean membrane (or Baraff-Witkin when :attr:`Config.cloth_strain_rate` is set).
          - ``uipc:contact_mesh_thickness`` (per particle, ``float32``, default ``-1.0``): per-part contact thickness
            [m] for cloth and tetrahedral meshes. Negative ``-1.0`` inherits :attr:`Config.contact_mesh_thickness`;
            non-negative values override it (all vertices of a contact triangle must agree).
          - ``uipc:contact_mesh_self_collision`` (per particle, ``int32``, default ``-1``): per-part self-collision
            toggle for cloth and tetrahedral meshes (``-1`` inherits :attr:`Config.contact_mesh_self_collision`,
            ``0`` disables self-contact for that mesh, ``1`` enables it).
        """
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="cloth_strain_rate",
                frequency=Model.AttributeFrequency.TRIANGLE,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="uipc",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="contact_mesh_thickness",
                frequency=Model.AttributeFrequency.PARTICLE,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=-1.0,
                namespace="uipc",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="contact_mesh_self_collision",
                frequency=Model.AttributeFrequency.PARTICLE,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=-1,
                namespace="uipc",
            )
        )

    @property
    def supported_observables(self) -> frozenset[str]:
        """``STATUS``, ``SOLVER_RESIDUAL``, ``CONTACT_F``, ``BODY_PARENT_F`` and ``BODY_QDD``; with
        ``contact_constitution="al-ipc"`` ``CONTACT_F`` is not offered, since AL-IPC's contact is an active set with
        multipliers, not the barrier and friction terms the contact output exports."""
        return observables_module.supported(self)

    @override
    def observables(
        self, kinds, *, contacts: Contacts | None = None, requires_grad: bool | None = None
    ) -> SolverUIPC.Observables:
        """Allocate solver observables (see :meth:`SolverBase.observables`).

        With ``CONTACT_F`` requested this also allocates what a step needs to write the solver's own contacts into the
        step's :class:`~newton.Contacts` (see :ref:`uipc-contact-output`): libuipc-warp's records of every slot of the
        solver's contact lists, about 64 bytes per slot, kept from then on and allocated again when the solve is built
        again. ``contacts`` sizes ``contact_f``; any capacity is taken, the rows past it are dropped
        (:meth:`get_max_contact_count` and :meth:`get_max_soft_contact_count` give the capacities that drop none).
        Allocate before graph capture.
        """
        observables = super().observables(kinds, contacts=contacts, requires_grad=requires_grad)
        if observables.is_requested(SolverBase.ObservableKind.CONTACT_F) and not self._contact_output:
            self._contact_output = True
            _make_contact_export(self)
        observables_module.allocate(self, observables)  # what the body observables need of the kinds requested
        return observables

    def _contact_term_capacity(self) -> int:
        """The most contact terms a step can export: every slot of the engine's contact lists (libuipc-warp's
        ``ContactForces.segment_capacities``)."""
        if self._engine is None:
            return 0
        return int(self._uipc_warp.arrays.ContactForces.segment_capacities(self._engine).sum())

    def get_max_contact_count(self) -> int:
        """The rigid rows a step with ``CONTACT_F`` can write: the size of ``rigid_contact_max`` that drops none.

        Every contact term between two shapes is a row (see :ref:`uipc-contact-output`), so this is the number of slots
        of the solver's contact lists, active and friction terms together, or 0 when fewer than two shapes collide. It
        is a worst case, several times the rows a step usually writes; a smaller buffer is taken, and the rows past it
        are dropped while ``rigid_contact_count`` counts them. :meth:`grow` and an eager step that overflows enlarge the
        lists, and this with them. 0 for a model without particles and bodies. ``ValueError`` with
        ``contact_constitution="al-ipc"``, which offers no ``CONTACT_F``.
        """
        _refuse_contact_rows(self, "get_max_contact_count")
        if self._engine is None or len(self._contact_shapes) < 2:
            return 0
        return self._contact_term_capacity()

    def get_max_soft_contact_count(self) -> int:
        """The soft rows a step with ``CONTACT_F`` can write: the size of ``soft_contact_max`` that drops none.

        Every contact term between a particle feature (a particle, an edge or a face of cloth or tetrahedra) and a
        shape is a row, so this is the number of slots of the solver's contact lists, or 0 without particles or
        without colliding shapes. As :meth:`get_max_contact_count`, it is a worst case, and a smaller buffer is taken,
        and with ``contact_constitution="al-ipc"`` it raises ``ValueError``.
        """
        _refuse_contact_rows(self, "get_max_soft_contact_count")
        if self._engine is None or self.model.particle_count == 0 or len(self._contact_shapes) == 0:
            return 0
        return self._contact_term_capacity()

    @classmethod
    def _import_uipc_warp(cls):
        """Import libuipc-warp once: raise when it is missing, older than ``_UIPC_WARP_MINIMUM`` (a development build
        of it among them), at ``_UIPC_WARP_BELOW`` or later, or with other status bits than ``StatusBits``."""
        if cls._uipc_warp is not None:
            return cls._uipc_warp
        try:
            import uipc_warp  # noqa: PLC0415
            import uipc_warp.arrays  # noqa: PLC0415
            import uipc_warp.validation  # noqa: PLC0415
        except ImportError as e:
            raise ImportError(f"SolverUIPC requires the libuipc-warp package: {_UIPC_WARP_INSTALL}") from e
        version = getattr(uipc_warp, "__version__", "0")
        minor = _UIPC_WARP_MINIMUM.rsplit(".", 1)[0]
        taken = f"{_UIPC_WARP_MINIMUM} or a later {minor} release"
        if _version_key(version) < _version_key(_UIPC_WARP_MINIMUM):
            raise ImportError(
                f"SolverUIPC requires libuipc-warp {taken}, and the installed one is {version}: {_UIPC_WARP_INSTALL}"
            )
        if _version_key(version) >= _version_key(_UIPC_WARP_BELOW):
            raise ImportError(
                f"SolverUIPC requires libuipc-warp {taken}, and the installed one is {version}. A 0.x minor release of "
                f"libuipc-warp may change the interface SolverUIPC calls, so SolverUIPC takes {minor} releases only, the "
                f"ones it is tested with. Install one: {_UIPC_WARP_INSTALL}"
            )
        # write_frame_status writes libuipc-warp's FrameStatusFlags into the status arrays: every StatusBits bit must be
        # exported on FrameStatusFlags under its name and value; a bit that a later libuipc-warp adds is taken as no
        # failure (StatusBits)
        flags = uipc_warp.arrays.FrameStatusFlags
        unlike = []
        for bit in cls.StatusBits:
            try:
                if int(flags[bit.name]) != int(bit):
                    unlike.append(bit.name)
            except KeyError:
                unlike.append(bit.name)
        if unlike:
            raise RuntimeError(
                f"Incompatible libuipc-warp {version}: its FrameStatusFlags lack SolverUIPC.StatusBits "
                f"{', '.join(unlike)} under their names and values."
            )
        cls._uipc_warp = uipc_warp
        return uipc_warp

    # ------------------------------------------------------------------ setup
    def _build_engine(self, stacklevel: int = 3):
        """Lay the model out for libuipc-warp and build its engine. The next step takes its whole state from
        ``state_in``.

        The start the engine holds, the model's state, is measured (``start_check._measure_start``). Where surfaces
        cross or start at or inside their contact thickness, they are moved apart (``start_check._separate_start``,
        :ref:`uipc-start`); with the default ``d_hat`` under the barrier, the parts that start inside their barrier
        bound their ``d_hat`` (:ref:`uipc-d-hat`). With either, the model is laid out and built again, at the moved start
        and with those bounds. Returns what was measured of the start, for the start check; None for a solve without
        contact."""
        self._d_hat_caps = None
        self._start_shift = None
        self._lay_out(stacklevel + 1)
        if self._engine is None:
            return None
        gaps = _measure_start(self)
        shift = _separate_start(self, gaps)
        bounded = not self._d_hat_given and self._config.contact_constitution == "ipc"
        caps = _start_d_hat_caps(self, gaps) if bounded else None
        if shift is not None or caps is not None:
            self._start_shift, self._d_hat_caps = shift, caps
            with warnings.catch_warnings():  # the first layout warned already of what the model holds
                warnings.simplefilter("ignore")
                self._lay_out(stacklevel + 1)
        return gaps

    def _lay_out(self, stacklevel: int = 4) -> None:
        """Lay the model out for libuipc-warp, with the d_hat bounds of ``_d_hat_caps``, and build its engine."""
        model = self.model
        self._engine = self._frame_graph = self._forces = self._body_wrench = self._body_poses = None
        self._turn_stiffness = self._contact_export = self._lost = None
        self._parts, self._joints = _Parts(), _Joints()  # filled by the scene's and the joints' functions below
        self._parts.shapes = _Shapes.of(model)  # the shapes' arrays on the host, and their meshes made once
        # a config of the new solve's own, which the layout writes (gravity, d_hat, the Newton tolerances) and its
        # engine keeps: a notification whose build fails leaves the config of the solve before as it was (_transaction)
        self._config = replace(self._config)
        # a coupled solver's proxies (docs/solvers/uipc.rst > "Coupling")
        self._proxy_body, self._proxy_particle = _proxy_bodies(model), _proxy_particles(model)
        self._proxies = bool(self._proxy_body.any() or self._proxy_particle.any())
        if model.particle_count == 0 and model.body_count == 0:
            self._resolve_kinematic_motion()
            return
        if self._proxies:
            coupling_module.check_proxies(self)
        scene = self._build_array_scene(stacklevel + 1)
        self._allocate_step_buffers(scene.layout())
        self._make_engine(None)
        if self._restarts:  # an entry of a coupler that restarts its steps: the new solve's copies
            coupling_module.allocate_restart(self)

    def _build_array_scene(self, stacklevel: int = 5):
        """Translate the Newton model into a libuipc-warp ``ArrayScene`` and snapshot rebuild-triggering inputs."""
        model, device = self.model, self.model.device
        # the gravity of every world, the global world's last, which the parts are laid out with; the config takes the
        # global world's, which every part overrides with the gravity of its own world
        self._gravity = _world_gravity(self)
        self._config.gravity = tuple(self._gravity[-1])

        # several local worlds: one subscene each, all of them meeting the global entities' subscene 0; libuipc-warp
        # solves them apart from each other (independent worlds) unless separate_worlds=False asks for one solve
        self._worlds = _Worlds.of(model)
        self._independent = self._worlds is not None and not self._coupled_worlds
        self._resolve_kinematic_motion()
        self._status_entries = None
        scene = self._uipc_warp.arrays.ArrayScene(
            kappa_corridor=self._adaptive_kappa,
            independent_subscenes=self._independent,
            gap_barrier=None if self._adaptive_kappa else _KAPPA_D_HAT,
        )
        self._parts.aim_particle = _aiming_particles(self)
        elements = _contact_elements(model, self._worlds, self._aims, self._parts.aim_particle)
        self._excluded_shapes = elements.excluded  # the shape pairs that do not collide (_make_engine)
        _set_d_hats(self, elements)  # every shape's and particle's d_hat, and the solve's
        for _ in range(1, elements.count):
            scene.contact_element()
        if self._worlds is not None:
            for _ in range(1, self._worlds.count):
                scene.subscene_element()
            scene.subscene_model(np.zeros(self._worlds.count - 1, np.int64), np.arange(1, self._worlds.count), True)
        tets = _add_particles_and_tets(self, scene, elements)
        _add_cloth(self, scene, tets)
        _add_springs(self, scene)
        _plan_attachments(self)
        _plan_distance_joints(self)
        self._dyadic = _add_shapes_and_bodies(self, scene, elements, stacklevel=stacklevel + 1)
        if self._independent:
            _check_independent_content(self)
        if self._config.contact_constitution == "al-ipc":
            _check_al_ipc(self)
        _add_joints(self, scene)
        self._planes = _collect_planes(self)
        for P, N, s in zip(*self._planes, strict=True):
            scene.add_half_plane(P, N, contact_element=elements.shape[s], subscene_element=_subscene_of_shape(self, s))
        if elements.count > 1:
            # one model for every pair of the elements that hold vertices, with the default model's stiffness: the
            # solver's kappa, as given or as libuipc's policy resolves it (contact_kappa=None), one value for every pair
            a, b = np.triu_indices(elements.count - 1)
            a, b = a + 1, b + 1
            scene.contact_model(
                a, b, elements.mu[a, b], None, elements.enabled[a, b], static_friction_rate=elements.mu_static[a, b]
            )
        self._attachment_hard = wp.array(_attachment_penalties(self, self._dyadic[0]), dtype=wp.float64, device=device)
        self._distance_hard = wp.array(_distance_penalties(self, self._dyadic[0]), dtype=wp.float64, device=device)
        _add_stitches(self, scene)
        if len(self._parts.aim_bodies):  # libuipc's soft transform constraint on the kinematic bodies, in their order
            ratio = self._kinematic_strength_ratio
            scene.add_soft_transform_constraints(self._parts.aim_bodies, (ratio, ratio))
        if self._parts.aim_particle.any():  # and libuipc's soft position constraint on the kinematic particles
            scene.add_soft_position_constraints(
                np.flatnonzero(self._parts.aim_particle), self._kinematic_strength_ratio
            )
        self._set_newton_tolerances(stacklevel + 1)  # before the engine inputs, which read them
        features.build(self, scene)  # the feature modules, on the scene the solver laid out
        self._scene = scene
        self._scene_inputs = _scene_inputs_now(self)
        self._element_inputs = _element_inputs_now(self)
        self._joint_inputs = _joint_inputs_now(self)
        return scene

    def _allocate_step_buffers(self, layout) -> None:
        """Allocate per-step device index, mask, tracking, and scratch arrays for ``layout``."""
        model, device = self.model, self.model.device
        # CONTACT_F's contact rows: the shape of every engine vertex on a shape (-1 elsewhere: particles, the bodies'
        # pseudo-vertices and anchors), and the shapes that hold contact primitives, the planes' among them
        vertex_shape = np.full(layout.n, -1, np.int32)
        for k, shape in enumerate(self._parts.obstacle_shapes):
            vertex_shape[layout.obstacle_offsets[k] : layout.obstacle_offsets[k + 1]] = shape
        for b, shapes in enumerate(self._parts.body_vertex_shape):
            vertex_shape[layout.body_vertex_offsets[b] : layout.body_vertex_offsets[b + 1]] = shapes
        self._vertex_shape = vertex_shape
        self._contact_shapes = np.union1d(vertex_shape[vertex_shape >= 0], np.asarray(self._planes[2], np.int32))
        # the free particles (ExternalAcceleration) and dynamic bodies (ExternalWrench, TurnStiffness)
        free = np.flatnonzero(~self._parts.fixed_particle).astype(np.int32)
        dynamic = np.flatnonzero(~self._parts.kinematic_body).astype(np.int32)
        self._n_free, self._n_dynamic = len(free), len(dynamic)
        self._free_particles_host = free
        self._dynamic_bodies_host = dynamic
        self._free_particles = wp.array(free, dtype=wp.int32, device=device)
        self._dynamic_bodies = wp.array(dynamic, dtype=wp.int32, device=device)
        # the requests of a new state or a reset, one flag per subscene (one with one world): which subscenes
        # discard their friction and start their BDF2 history anew, libuipc-warp's requests per subscene
        n_sub = 1 if self._worlds is None else self._worlds.count
        self._changed = wp.zeros(n_sub, dtype=wp.int32, device=device)
        self._selected = wp.zeros(n_sub, dtype=wp.int32, device=device)
        # the check of the positions a step takes from state_in without a sweep (libuipc-warp's StartCheck, which
        # _make_engine gives every engine with contact): the vertices written, marked by the loads, and the request;
        # the subscenes whose kinematic bodies and particles the next step places rather than sweeps, as the engine
        # places them: its first step, and the steps after place_kinematic (_forget_written, reset)
        self._written = wp.zeros(layout.n, dtype=wp.int32, device=device)
        self._start_request = wp.zeros(1, dtype=wp.int32, device=device)
        # the moves that part the surfaces of the start (_start_shift), which a step takes where state_in holds the
        # model's start: per body its start pose (float32, as the solve was laid out from it) and move, per particle
        # its start position and move; empty arrays without moves
        _start_shift_arrays(self)
        self._placing = wp.ones(n_sub, dtype=wp.int32, device=device)
        for name, entity_world in (("_particle_subscene", model.particle_world), ("_body_subscene", model.body_world)):
            w = np.zeros(0, np.int64) if entity_world is None else entity_world.numpy()
            subscene = np.zeros(len(w)) if self._worlds is None else self._worlds.subscene(w)
            setattr(self, name, wp.array(np.asarray(subscene, np.int32), dtype=wp.int32, device=device))
        if self._worlds is not None:  # the world_mask entry of every subscene: the global entities', then the worlds'
            entry = np.concatenate([[model.world_count], self._worlds.worlds]).astype(np.int32)
            self._subscene_entry = wp.array(entry, dtype=wp.int32, device=device)
        worlds = np.unique(
            np.concatenate([w.numpy() for w in (model.particle_world, model.body_world) if w is not None and len(w)])
        )
        self._world_entries = np.where(worlds < 0, model.world_count, worlds).astype(np.int32)
        self._world_entries_device = wp.array(self._world_entries, dtype=wp.int32, device=device)
        # integrator="bdf2": the gravity of every world entry that the steps take (_gravity) and the one the step
        # before took, on the device, and the subscene whose history a change restarts (-1: an entry without particles
        # or bodies); a step whose gravity differs restarts the histories of those subscenes (_load)
        self._gravity_now = self._gravity_last = None
        if self._config.integrator == "bdf2":
            self._gravity_now = wp.array(self._gravity, dtype=wp.vec3d, device=device)
            self._gravity_last = wp.clone(self._gravity_now)
            self._gravity_restart = wp.zeros(n_sub, dtype=wp.int32, device=device)
            subscene = np.full(model.world_count + 1, -1, np.int32)
            if self._worlds is None:
                subscene[self._world_entries] = 0
            else:
                subscene[self._worlds.worlds] = np.arange(1, self._worlds.count)
                subscene[-1] = 0
            self._gravity_subscene = wp.array(subscene, dtype=wp.int32, device=device)
        if self._independent:  # the entry of every independent world, and a scratch word for each world entry
            self._status_entries_device = wp.array(self._status_entries, dtype=wp.int32, device=device)
            self._world_words = wp.zeros(model.world_count + 1, dtype=wp.int32, device=device)
        if self._sticky_status is not None and self._sticky_status.shape[0] != coupling_module.kept_words(self):
            coupling_module.allocate_kept_status(
                self
            )  # an entry of a coupled solver whose rebuilt solve has other worlds
        # the particles whose new state from state_in discards no friction: the fixed ones (the engine's flags), the
        # kinematic ones moving toward their aims, and a coupled solver's proxy particles, whose state the coupler
        # writes at every step
        self._particle_quiet = None
        if self._proxy_particle.any() or self._parts.aim_particle.any():
            quiet = (self._parts.fixed_particle | self._proxy_particle).astype(np.int32)
            self._particle_quiet = wp.array(quiet, dtype=wp.int32, device=device)
        if model.particle_count:
            # kinematic_motion="aim": the particles whose state the solver keeps (held), the rows of the soft position
            # constraint, the particles whose velocity state_out takes from state_in (None: none) and the world_mask
            # entry of every particle
            self._particle_hold = wp.zeros(model.particle_count, dtype=wp.int32, device=device)
            aim_particles = np.flatnonzero(self._parts.aim_particle).astype(np.int32)
            self._aim_particle_rows = wp.array(aim_particles, dtype=wp.int32, device=device)
            self._particle_through = None
            if len(aim_particles):
                self._particle_through = wp.array(
                    self._parts.aim_particle.astype(np.int32), dtype=wp.int32, device=device
                )
            world = model.particle_world.numpy()
            entry = np.where(world < 0, model.world_count, world).astype(np.int32)
            self._particle_entry = wp.array(entry, dtype=wp.int32, device=device)
        self._status_scratch = wp.zeros(1, dtype=wp.int32, device=device)
        # the dynamic bodies that took a new state from state_in in the last step (frame_stats)
        self._bodies_taken = wp.zeros(1, dtype=wp.int32, device=device)
        self._residual_scratch = wp.zeros(1, dtype=wp.float32, device=device)
        nb = model.body_count
        if nb:
            self._body_base = wp.array(layout.body_base.astype(np.int32), dtype=wp.int32, device=device)
            self._body_kinematic = wp.array(self._parts.kinematic_body.astype(np.int32), dtype=wp.int32, device=device)
            # the bodies whose new state from state_in discards no friction: the kinematic ones, and a coupled
            # solver's proxy bodies
            self._body_quiet = self._body_kinematic
            if self._proxy_body.any():
                quiet = (self._parts.kinematic_body | self._proxy_body).astype(np.int32)
                self._body_quiet = wp.array(quiet, dtype=wp.int32, device=device)
            # the bodies whose moves the engine sweeps: the kinematic ones that do not aim, and the proxies
            swept = self._parts.kinematic_body | self._proxy_body
            swept[self._parts.aim_bodies] = False
            self._body_swept = wp.array(swept.astype(np.int32), dtype=wp.int32, device=device)
            # kinematic_motion="aim": the bodies whose state the solver keeps (held); and what state_out takes from
            # state_in (_finish_stored_bodies): the pose and the twist of a kinematic body that jumps (1), the twist of
            # one moving toward its aims or swept by AL-IPC (2), whose pose is the one it reached, short of state_in's
            # where contact blocked it
            self._body_hold = wp.zeros(nb, dtype=wp.int32, device=device)
            self._body_passthrough = self._body_kinematic
            if len(self._parts.aim_bodies) or self._al_sweep:
                through = self._parts.kinematic_body.astype(np.int32)
                through[self._parts.kinematic_body if self._al_sweep else self._parts.aim_bodies] = 2
                self._body_passthrough = wp.array(through, dtype=wp.int32, device=device)
            self._aim_rows = wp.array(self._parts.aim_bodies.astype(np.int32), dtype=wp.int32, device=device)
            # the twist of every such body that it had as a dynamic body before a notification made it kinematic,
            # which its aims do not take (NaN: none; notify._drop_residual_twists)
            self._aim_residual = wp.array(
                np.full((len(self._parts.aim_bodies), 6), np.nan, np.float32), dtype=wp.spatial_vector, device=device
            )
            entry = np.where(model.body_world.numpy() < 0, model.world_count, model.body_world.numpy())
            self._body_entry = wp.array(entry.astype(np.int32), dtype=wp.int32, device=device)
            self._joint_wrench = wp.zeros(nb, dtype=wp.spatial_vector, device=device)
            self._body_q_written = wp.empty(nb, dtype=wp.transform, device=device)
            self._body_qd_written = wp.empty(nb, dtype=wp.spatial_vector, device=device)
            self._forget_written()
        if self._proxy_body.any():  # the body of every surface vertex, for the proxy feedback (-1 elsewhere)
            vertex_body = np.full(layout.n, -1, np.int32)
            for b in range(nb):
                vertex_body[layout.body_vertex_offsets[b] : layout.body_vertex_offsets[b + 1]] = b
            self._vertex_body = wp.array(vertex_body, dtype=wp.int32, device=device)

    def _forget_written(self) -> None:
        """Forget what the solver wrote for the bodies and the joints, so that the next step takes their state from
        ``state_in`` (NaN equals nothing)."""
        nb = self.model.body_count
        if nb:
            self._body_q_written.assign(np.full((nb, 7), np.nan, np.float32))
            self._body_qd_written.assign(np.full((nb, 6), np.nan, np.float32))
            self._body_hold.zero_()  # the kinematic bodies moving toward their aims take state_in too
        if self.model.particle_count:
            self._particle_hold.zero_()  # and so do the kinematic particles
        if self._engine is not None:  # and the kinematic bodies, particles and proxies are placed there, not swept
            self._engine.place_kinematic()
            self._placing.fill_(1)
        if self.model.joint_count:
            self._joints.q_written.fill_(np.nan)

    def _set_newton_tolerances(self, stacklevel: int = 6) -> None:
        """The Newton tolerances of the solve about to be built, in the config (``_newton_tolerances``), with a
        ``NewtonWarning`` when the model has friction and a tolerance the caller gave is above the bound; not again at
        a build that lowers a default as the build before did. And the least Newton iterations of a step, which
        Newton's tendons with capstan friction raise (``features.routed_tendons.newton_min_iter``)."""
        config, given = self._config, self._tolerances_given
        # Newton's own tendons with capstan friction: a second Newton direction in every step
        config.newton_min_iter = features.routed_tendons.newton_min_iter(self.model, config)
        values, loose = _newton_tolerances(self.model, given, self._tolerance_defaults, config.eps_velocity)
        config.newton_velocity_tol, config.newton_transrate_tol = (
            values["newton_velocity_tol"],
            values["newton_transrate_tol"],
        )
        lowered = any(given[n] is None and values[n] != self._tolerance_defaults[n] for n in values)
        repeated, self._defaults_lowered = lowered and self._defaults_lowered, lowered
        if loose and not repeated:
            bound = _FRICTION_TOLERANCE * config.eps_velocity
            warnings.warn(
                f"SolverUIPC: the model has joint or tendon friction, and the Newton tolerances given "
                f"({', '.join(loose)}) are above {_FRICTION_TOLERANCE:g} contact_friction_epsilon = {bound:g}: a step "
                "within the friction's smoothing band ends the Newton loop, so a joint loaded beyond its friction creeps "
                "instead of sliding. Leave them at their default, which a model with friction takes as that bound, or pass them at "
                "it or below (see Mimic joints, fixed tendons and joint friction in Newton's UIPC solver guide).",
                NewtonWarning,
                stacklevel=stacklevel,
            )

    def _make_engine(self, capacity: dict | None) -> None:
        """The engine of the laid-out scene, with the current gravity and masses; ``capacity``: its list
        capacities (``SimEngine``'s argument; None for its defaults)."""
        device = self.model.device
        inputs = self._scene.engine_inputs(self._config, device)
        self._forces = self._body_wrench = self._body_poses = self._turn_stiffness = None
        if self._n_free:
            self._forces = self._uipc_warp.arrays.ExternalAcceleration(
                "newton_forces", self._free_particles_host, device
            )
            inputs["elements"].append(self._forces)
        if self._n_dynamic:
            self._body_wrench = self._uipc_warp.arrays.ExternalWrench(
                self._dynamic_bodies_host, inputs["affine_bodies"], device, name="newton_wrenches"
            )
            inputs["elements"].append(self._body_wrench)
        if self.model.body_count:
            self._body_poses = self._uipc_warp.arrays.BodyPoses(
                np.arange(self.model.body_count), inputs["affine_bodies"], device
            )
        features.engine_inputs(self, inputs)  # the feature modules' element groups
        if self._body_kappa is None and self._n_dynamic:
            from uipc_warp.ext.body_stiffness import TurnStiffness  # noqa: PLC0415

            rods = (self._features.rods.terms,) if self._features.rods is not None else ()
            self._turn_stiffness = TurnStiffness(
                self._dynamic_bodies_host,
                inputs["affine_bodies"],
                cap=_BODY_KAPPA,
                margin=_BODY_TURN_MARGIN,
                max_turn=_BODY_TURN,
                floor_ratio=_ROD_STIFFNESS_RATIO,
                wrench=self._body_wrench,
                rods=rods,
            )
            inputs["extensions"].append(self._turn_stiffness)
        observables_module.engine_inputs(self, inputs)  # the records of BODY_PARENT_F, once requested
        options = dict(self._engine_options)
        self._start_check = self._contact_exclusions = None
        if len(self._excluded_shapes):
            # the filter pairs and the pairs a pair array leaves out, with the shapes as parts (contacts.py)
            from uipc_warp.ext.contact_exclusions import ContactExclusions  # noqa: PLC0415

            plane_part = np.full(len(inputs["plane_P"]), -1, np.int64)
            plane_part[: len(self._planes[2])] = self._planes[2]
            self._contact_exclusions = ContactExclusions(self._vertex_shape, self._excluded_shapes, plane_part)
            inputs["extensions"].append(self._contact_exclusions)
        if not _has_contact(self._scene.layout()):
            # the barrier's sweep of kinematic moves has no surface to sweep against, and there is no friction to lag
            # again: libuipc-warp warns of an option that has no effect
            options.pop("sweep_kinematic", None)
            options.pop("friction_relags", None)
        else:
            # the check of the positions a step takes from state_in without a sweep, with the slack of float32
            # positions the start check takes (docs/solvers/uipc.rst > "The start")
            from uipc_warp.ext.start_check import StartCheck  # noqa: PLC0415 (libuipc-warp is imported lazily)

            self._start_check = StartCheck(
                self._written, self._start_request, inputs["contact_tabular"], float32_slack=True, solid=_solids(self)
            )
            inputs["extensions"].append(self._start_check)
        engine_options = self._uipc_warp.EngineOptions(**options) if options else None
        try:
            self._engine = self._uipc_warp.make_engine(
                self._config, engine_options, **inputs, device=device, capacity=capacity
            )
        except self._uipc_warp.arrays.ContactListLimit as e:
            raise ValueError(_list_limit_message(e, grown=capacity is not None)) from e
        # the Newton and PCG iterations of the captured steps since the last graph_outdated()
        self._iterations = wp.zeros(2, dtype=wp.int64, device=device)
        # what the start check needs of the tabular, its two tables apart as the engine tests them: the contact
        # element and the subscene of every vertex and half plane, the elements' mask and the subscenes' mask
        self._vertex_thickness = np.asarray(inputs["thickness"], np.float64)
        self._vertex_d_hat = np.asarray(inputs["d_hat"], np.float64)
        tabular = inputs["contact_tabular"]
        n, n_planes = len(inputs["x"]), len(inputs["plane_P"])
        if tabular is None:
            self._cids, self._scids = np.zeros(n, np.int64), np.zeros(n, np.int64)
            self._plane_cids, self._plane_scids = np.zeros(n_planes, np.int64), np.zeros(n_planes, np.int64)
            self._enabled, self._subscene_enabled = np.ones((1, 1), bool), np.ones((1, 1), bool)
        else:
            self._cids, self._scids = (np.asarray(tabular[k], np.int64) for k in ("cids", "scids"))
            self._plane_cids, self._plane_scids = (
                np.asarray(tabular[k], np.int64) for k in ("plane_cids", "plane_scids")
            )
            self._enabled = np.asarray(tabular["enabled"]) != 0
            self._subscene_enabled = np.asarray(tabular["subscene_enabled"]) != 0
        if self._proxies and self._engine.vm.swept is not None:
            # a coupled solver's proxies: unknowns whose state the coupler writes at every step, whose moves the step
            # sweeps as it sweeps the kinematic ones (docs/solvers/uipc.rst > "Coupling")
            swept, layout = self._engine.vm.swept.numpy(), self._scene.layout()
            swept[: self.model.particle_count][self._proxy_particle] = 1
            for b in np.flatnonzero(self._proxy_body):
                swept[layout.body_vertex_offsets[b] : layout.body_vertex_offsets[b + 1]] = 1
            self._engine.vm.swept.assign(swept)
        self._joint_groups = self._uipc_warp.arrays.joint_groups(self._engine)
        if self.model.body_count:  # the joints' penalties of the dynamic bodies' masses alone
            _masses_changed(self, self._dyadic[0])
        groups = self._uipc_warp.arrays.constraint_groups(self._engine)
        self._aim_group = groups.transform  # None without aims
        self._aim_particle_group = groups.position  # None without aiming particles
        # the stiffness of every stitch group and the attachment or spring of each of its rows (_stitch_stiffness);
        # the groups of the distance joints' stitches, which join two bodies and so never share a group with an
        # attachment or a spring, apart (_distance_stiffness)
        self._stitch_rows, self._distance_rows = [], []
        for g in self._uipc_warp.arrays.stitch_groups(self._engine):
            distance = g.rows >= self._parts.distance_first
            if not distance.any():
                self._stitch_rows.append(
                    (g.kappa, wp.array(self._parts.stitch_source[g.rows], dtype=wp.int32, device=device))
                )
            elif distance.all():
                rows = wp.array((g.rows - self._parts.distance_first).astype(np.int32), dtype=wp.int32, device=device)
                self._distance_rows.append((g.kappa, g.rest_length, rows))
            else:
                raise RuntimeError("SolverUIPC: a stitch group holds distance joints and attachments or springs.")
        if self._distance_rows:
            self._distance_joints_device = wp.array(self._joints.distance, dtype=wp.int32, device=device)
        _make_contact_export(self)

    # ------------------------------------------------------------------ SolverBase
    @override
    def step(
        self,
        state_in: State,
        state_out: State,
        control: Control | None,
        contacts: Contacts | None,
        dt: float,
        *,
        observables: SolverBase.Observables | None = None,
    ) -> None:
        self.validate_observables(observables, contacts)
        if self._empty:
            _write_contacts(self, observables, None)  # no particles and no bodies: no contact
            return
        if self._engine is None:  # building the solve again with longer contact lists failed (_regrow)
            raise RuntimeError(self._lost)
        coupling_module.begin_step(self)
        if control is None:
            control = self._control_of_model()
        if not self.model.device.is_capturing:
            features.activations.check_control(self, control)  # what a captured step cannot refuse
        self._dt, self._observables = dt, observables
        self._load(state_in)
        wp.launch(_count_step, 1, outputs=[self._step_count], device=self.model.device)
        self._write_forces(state_in, control)
        _write_joint_controls(self, control, dt)
        _write_stitch_stiffness(self, dt)
        features.prepare(self, state_in, control, dt)  # the feature modules' inputs of the step
        observables_module.prepare(self, state_in, control, dt)  # what the body observables take of the step's start
        if self.model.device.is_capturing:
            # the solve joins the caller's graph; it cannot synchronize, grow or raise (docs/solvers/uipc.rst > "Status")
            self._engine.stop_on_overflow = False
            self._engine.advance(dt)
            self._uipc_warp.arrays.add_frame_iterations(self._engine, self._iterations)
            coupling_module.keep_status(self)
        else:
            status = self._advance_eager(dt)
            coupling_module.keep_status(self)
            if status.failed and status_module.failed_alone(self, status):
                # libuipc-warp put the worlds that failed back at their state at the step's start and stepped the
                # others: state_out holds both, then the step raises, naming the worlds that failed
                failed = status_module.failed_worlds(self)
                self._finish_step(state_in, state_out, observables)
                raise RuntimeError(status_module.world_failure(self, failed))
            if status.failed:
                observables_module.write(self, observables, state_out)
                observables_module.finish(self, state_out, observables)  # BODY_PARENT_F and BODY_QDD: zero
                self._forget_written()  # the next step takes state_in, from which the failed one started
                raise RuntimeError(status_module.failure(self, status))
        self._finish_step(state_in, state_out, observables)

    def _finish_step(self, state_in: State, state_out: State, observables: SolverBase.Observables | None) -> None:
        """Write what a step gives once its solve has run: ``state_out``, the observables and the feature modules'
        outputs. For a step that succeeded, and for one that failed in some independent worlds alone, whose
        ``state_out`` holds the other worlds' step."""
        self._store(state_in.body_q, state_in.body_qd, state_out, state_in.particle_qd)
        observables_module.write(self, observables, state_out)
        features.finish(self, state_out, observables)  # the feature modules' outputs of the step
        observables_module.finish(self, state_out, observables)  # BODY_PARENT_F and BODY_QDD

    def _control_of_model(self) -> Control:
        """The control of a step given none: the model's own control inputs, ``model.control(clone_variables=False)``
        built once, and again when the model holds other arrays for the inputs the solver reads."""
        model, control = self.model, self._default_control
        if control is None or any(
            getattr(control, name) is not getattr(model, name)
            for name in ("joint_target_q", "joint_target_qd", "joint_f", "tri_activations", "tet_activations")
        ):
            control = self._default_control = model.control(clone_variables=False)
        return control

    def _load(self, state_in: State) -> None:
        """The engine's state from ``state_in`` where it differs from what the solver wrote (:ref:`uipc-state`)."""
        model, eng = self.model, self._engine
        device, vm = model.device, eng.vm
        self._changed.zero_()
        self._start_request.zero_()
        self._bodies_taken.zero_()
        if model.particle_count:
            quiet = vm.fixed if self._particle_quiet is None else self._particle_quiet
            wp.launch(
                _load_particles,
                model.particle_count,
                inputs=[
                    state_in.particle_q,
                    state_in.particle_qd,
                    quiet,
                    self._particle_hold,
                    self._particle_subscene,
                    self._placing,
                    self._particle_start,
                    self._particle_shift,
                    int(self._particle_shift.shape[0] > 0),
                ],
                outputs=[vm.x, vm.v, self._changed, self._written, self._start_request],
                device=device,
            )
            self._aim_particles_of(state_in)
        if model.body_count:
            wp.launch(
                _load_bodies,
                model.body_count,
                inputs=[
                    state_in.body_q,
                    state_in.body_qd,
                    self._body_q_written,
                    self._body_qd_written,
                    model.body_com,
                    self._body_base,
                    self._body_quiet,
                    self._body_swept,
                    self._body_hold,
                    self._body_subscene,
                    self._placing,
                    self._body_start,
                    self._body_shift,
                    int(self._body_shift.shape[0] > 0),
                ],
                outputs=[vm.x, vm.v, self._changed, self._written, self._start_request, self._bodies_taken],
                device=device,
            )
            self._aim_bodies_of(state_in)
        self._placing.zero_()  # the placements are taken
        # the affine bodies' surface vertices follow their bodies, and the subscenes of the particles and bodies that
        # took state_in discard their friction, start their BDF2 history anew and place their swept vertices
        eng.mark_written(where=self._changed)
        if self._gravity_now is not None:
            # BDF2: so is the step of the subscenes whose gravity changed since the step before (docs/solvers/uipc.rst >
            # "BDF2")
            self._gravity_restart.zero_()
            wp.launch(
                _gravity_changed,
                self._gravity_now.shape[0],
                inputs=[self._gravity_now, self._gravity_subscene],
                outputs=[self._gravity_last, self._gravity_restart],
                device=device,
            )
            eng.restart_history(where=self._gravity_restart)

    def _aim_bodies_of(self, state_in: State) -> None:
        """``kinematic_motion="aim"``: the aims of the kinematic bodies for the step, from ``state_in`` (the poses
        advanced by the twists), with the velocities that put the step's prediction on them (``_aim_kinematic_bodies``);
        ``dt`` is the step's, frozen in a captured step as the joints' kernels freeze it."""
        if self._aim_group is None:
            return
        eng = self._engine
        bdf2 = self._config.integrator == "bdf2"
        wp.launch(
            _aim_kinematic_bodies,
            len(self._parts.aim_bodies),
            inputs=[
                self._aim_rows,
                state_in.body_q,
                state_in.body_qd,
                self._body_q_written,
                self.model.body_com,
                self._body_base,
                eng.vm.x,
                wp.float64(self._dt),
                int(bdf2),
            ],
            outputs=[
                self._aim_group.q_aim,
                self._aim_group.active,
                eng.vm.v,
                eng.vm.x_nm1,
                eng.vm.v_nm1,
                self._body_hold,
                self._aim_residual,
            ],
            device=self.model.device,
        )

    def _aim_particles_of(self, state_in: State) -> None:
        """``kinematic_motion="aim"``: the aims of the kinematic particles that move toward them, from ``state_in``
        (the positions advanced by the velocities), with the velocities that put the step's prediction on them
        (``_aim_kinematic_particles``)."""
        if self._aim_particle_group is None:
            return
        eng = self._engine
        wp.launch(
            _aim_kinematic_particles,
            self._aim_particle_rows.shape[0],
            inputs=[
                self._aim_particle_rows,
                state_in.particle_q,
                state_in.particle_qd,
                eng.vm.x,
                wp.float64(self._dt),
                int(self._config.integrator == "bdf2"),
            ],
            outputs=[
                self._aim_particle_group.aim,
                self._aim_particle_group.active,
                eng.vm.v,
                eng.vm.x_nm1,
                eng.vm.v_nm1,
                self._particle_hold,
            ],
            device=self.model.device,
        )

    def _resolve_kinematic_motion(self) -> None:
        """Set how the solve being built moves the kinematic bodies: the ``kinematic_motion`` given, or for ``None``
        the one ``_default_kinematic_motion`` picks, logged at the debug level when it is picked or changes.

        Raises ``ValueError`` for a ``kinematic_strength_ratio`` other than the default when the solve takes the jump,
        which reads no ratio."""
        given = self._kinematic_motion_given
        mode, reason = (given, None) if given is not None else _default_kinematic_motion(self)
        if given is None and mode != self._kinematic_motion:
            logger.debug("SolverUIPC: kinematic_motion=None takes %r%s.", mode, f" ({reason})" if reason else "")
        if mode == "jump" and given is None and self._kinematic_strength_ratio != _KINEMATIC_STRENGTH_RATIO:
            raise ValueError(
                "SolverUIPC: kinematic_strength_ratio sets the strength of the aims of kinematic_motion='aim', which "
                f"the default kinematic_motion=None does not take here ({reason}): it takes 'jump', which reads no "
                f"ratio; leave it at its default {_KINEMATIC_STRENGTH_RATIO:g}, got {self._kinematic_strength_ratio}."
            )
        self._kinematic_motion = mode
        self._aims = mode == "aim"

    @property
    def config(self) -> SolverUIPC.Config:
        """The options of the solve, as the solver was given them, with what ``None`` resolves to in the solve built
        now: ``kinematic_motion``, the mode the default picked (see :ref:`uipc-kinematic-bodies`);
        ``newton_velocity_tolerance`` and ``newton_transrate_tolerance``, lowered where the model has friction on its
        joints or tendons (see :ref:`uipc-tolerances`); ``newton_semi_implicit``; and ``contact_friction_relags``.
        ``contact_kappa=None`` stays None: the stiffness it takes follows ``dt`` (:meth:`contact_stiffness`), and so
        does ``contact_d_hat=None``, every shape and particle taking its own (see :ref:`uipc-d-hat`). A new copy at every
        read: changing it changes nothing of the solver."""
        return replace(
            self._options,
            kinematic_motion=self._kinematic_motion,
            newton_velocity_tolerance=float(self._config.newton_velocity_tol),
            newton_transrate_tolerance=float(self._config.newton_transrate_tol),
            newton_semi_implicit=bool(self._config.semi_implicit),
            contact_friction_relags=self._friction_relags,
        )

    def _warn_of_unread(self, materials: bool, tendons: bool, stacklevel: int) -> None:
        """Warn once per name of the contact coefficients (``materials``) and of the fixed tendons' friction solver
        parameters (``tendons``) that the model sets to other than Newton's defaults and the solver does not read (see
        :ref:`uipc-not-read`): when the solver is built, and when a notification reports new ones."""
        for wanted, unread, why in (
            (
                materials,
                _unread_materials,
                "its contact has no restitution, no static friction without a kinetic one, and no torsional or rolling "
                "friction (see Inputs not read in Newton's UIPC solver guide)",
            ),
            (
                tendons,
                features.joint_terms.unread_tendon_friction,
                "a tendon's friction loss is libuipc's smoothed friction, viscous below contact_friction_epsilon, which "
                "has no solref or solimp (see Mimic joints, fixed tendons and joint friction in Newton's UIPC solver "
                "guide)",
            ),
        ):
            if not wanted:
                continue
            # an item names a coefficient, its value and where it is set: one warning per coefficient
            new = [
                item for item in unread(self.model) if re.sub(r"-?\d[\d.e+-]*", "#", item) not in self._unread_warned
            ]
            if new:
                self._unread_warned.update(re.sub(r"-?\d[\d.e+-]*", "#", item) for item in new)
                warnings.warn(
                    f"SolverUIPC does not read {', '.join(new)}: {why}.", NewtonWarning, stacklevel=stacklevel
                )

    def _write_forces(self, state_in: State, control: Control) -> None:
        """The external accelerations of free particles and external wrenches of dynamic bodies, on the device."""
        model = self.model
        if self._forces is not None:
            particle_f = state_in.particle_f
            wp.launch(
                _particle_accelerations,
                self._n_free,
                inputs=[particle_f, model.particle_mass, self._free_particles],
                outputs=[self._forces.a],
                device=model.device,
            )
        if self._body_wrench is not None:
            self._joint_wrench.zero_()
            if model.joint_count and control.joint_f is not None and self._joints.wrenched.shape[0]:
                wp.launch(
                    _joint_wrenches,
                    self._joints.wrenched.shape[0],
                    inputs=[
                        self._joints.wrenched,
                        self._joints.store_type,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_X_p,
                        model.joint_qd_start,
                        model.joint_enabled,
                        control.joint_f,
                        state_in.body_q,
                        model.body_com,
                    ],
                    outputs=[self._joint_wrench],
                    device=model.device,
                )
            wp.launch(
                _write_body_wrenches,
                self._n_dynamic,
                inputs=[state_in.body_f, self._joint_wrench, self._dynamic_bodies],
                outputs=[self._body_wrench.force, self._body_wrench.torque],
                device=model.device,
            )

    def _store(self, body_q_in, body_qd_in, state_out: State | None, particle_qd_in=None) -> None:
        """``state_out`` from the engine's state; without one, only the record of what the solver writes.
        ``particle_qd_in``: the velocities of ``state_in``, which the kinematic particles moving toward their aims
        pass through."""
        model, vm = self.model, self._engine.vm
        if model.particle_count and state_out is not None:
            wp.launch(
                _store_particles,
                model.particle_count,
                inputs=[vm.x, vm.v, self._particle_through, particle_qd_in],
                outputs=[state_out.particle_q, state_out.particle_qd],
                device=model.device,
            )
        if model.body_count:
            # read into _body_*_written first so in-place step(state, state, ...) keeps body_q_in / body_qd_in intact
            # for kinematic passthrough below
            self._body_poses.read(
                vm.x, vm.v, self._body_q_written, self._body_qd_written, rigid=True, hemisphere=body_q_in
            )
            wp.launch(
                _finish_stored_bodies,
                model.body_count,
                inputs=[
                    self._body_passthrough,
                    body_q_in,
                    body_qd_in,
                    int(self._al_sweep),
                    self._body_kinematic,
                ],
                outputs=[
                    None if state_out is None else state_out.body_q,
                    None if state_out is None else state_out.body_qd,
                    self._body_q_written,
                    self._body_qd_written,
                ],
                device=model.device,
            )
        if model.joint_count and state_out is not None and state_out.joint_q is not None:
            wp.launch(
                _store_joints,
                model.joint_count,
                inputs=[
                    self._joints.store_type,
                    model.joint_parent,
                    model.joint_child,
                    model.joint_X_p,
                    model.joint_X_c,
                    model.joint_q_start,
                    model.joint_qd_start,
                    state_out.body_q,
                    state_out.body_qd,
                    model.body_com,
                ],
                outputs=[state_out.joint_q, state_out.joint_qd, self._joints.q_written],
                device=model.device,
            )

    def _advance_eager(self, dt: float):
        """The solve outside a caller's capture, its status read back; on an overflow the frame again on an engine
        with longer lists (libuipc-warp's FrameRunner, in its order)."""
        status = self._solve_frame(dt)
        for _ in range(_MAX_REGROWS):
            if not status.overflowed:
                break
            self._regrow()
            status = self._solve_frame(dt)
        if not status.overflowed:
            self._engine_outdated()  # the next frame is captured anew when the solves or the size ladders ask
        return status

    def _engine_outdated(self, iterations=None) -> bool:
        """``engine.graph_outdated``: whether a frame captured from now on would hold a better PCG loop or better
        guesses of the size ladders. When it would, the engine takes the ladders' guesses for that capture
        (``prepare_capture``, as libuipc-warp's ``FrameRunner`` does before it captures) and the solver's own graph of
        the solve is dropped. ``iterations``: the sums of the captured steps (:meth:`graph_outdated`)."""
        if not self._engine.graph_outdated(iterations=iterations):
            return False
        self._engine.prepare_capture()
        self._frame_graph = None
        return True

    def _solve_frame(self, dt: float):
        """One frame as a graph of its own (captured at the first frame of an engine), and how it ended."""
        eng = self._engine
        eng.set_dt(dt)
        # an overflowing frame is done again, so its Newton loop may end at the overflow
        eng.stop_on_overflow = True
        if self._frame_graph is None:
            gc_enabled = gc.isenabled()
            gc.disable()  # a collection inside the capture would record the release of other arrays
            try:
                with wp.ScopedCapture(device=self.model.device) as capture:
                    eng.advance()
            finally:
                if gc_enabled:
                    gc.enable()
            self._frame_graph = capture.graph
        wp.capture_launch(self._frame_graph)
        return self._uipc_warp.arrays.frame_status(eng)

    def _regrow(self) -> None:
        """Enlarge the engine's contact lists in place (libuipc-warp's ``SimEngine.grow``) to hold what the last frame
        asked for, at the start of that frame, keeping the engine, its vertex arrays, its element groups and their
        inputs, its extensions and its frame restart.

        The cached frame graph and contact export are dropped before the engine releases its old lists, and the contact
        export and parent-joint force records are rebuilt after. When enlarging fails (a list past 2^28 pairs, or the
        device out of memory), the solve is lost (``_lost``): subsequent steps raise until ``notify_model_changed``
        builds the solve again."""
        self._frame_graph = self._contact_export = None
        try:
            self._engine.grow()
        except self._uipc_warp.arrays.ContactListLimit as e:
            error = ValueError(_list_limit_message(e, grown=True))
            self._engine = None
            self._lost = (
                "SolverUIPC has no solve: enlarging the contact lists failed "
                f"(ValueError: {error}). notify_model_changed() builds the solve again from the model, with any flags; "
                "or build a new solver."
            )
            error.add_note(self._lost)
            raise error from e
        except BaseException as error:
            self._engine = None
            self._lost = (
                "SolverUIPC has no solve: enlarging the contact lists failed "
                f"({type(error).__name__}: {error}). notify_model_changed() builds the solve again from the model, "
                "with any flags; or build a new solver."
            )
            error.add_note(self._lost)
            raise
        _make_contact_export(self)
        observables_module.grown(self)

    def grow(self) -> None:
        """Enlarge the contact lists after a captured step reported :attr:`SolverUIPC.StatusBits.OVERFLOW`.

        A captured step cannot enlarge them: it drops the pairs that do not fit, sets the bit and keeps it set.
        This enlarges the engine's lists in place to hold what the last step asks for (solving that step again
        until it fits, as an eager step does) and returns to the state the last step started from, so that the
        same ``state_in`` repeats it. With independent worlds the quotas of the worlds that went over theirs grow,
        and the other worlds keep theirs. The enlarged lists are new arrays: capture every graph that holds
        :meth:`step` again. Synchronizes; does nothing when no list overflowed. When enlarging fails (a list past
        2^28 pairs, or the device out of memory), this raises and the solver has no solve until
        :meth:`notify_model_changed` builds it again.
        """
        if self._empty:
            return
        if self._engine is None:  # building the solve again with longer contact lists failed (_regrow)
            raise RuntimeError(self._lost)
        if self.model.device.is_capturing:
            raise RuntimeError("SolverUIPC.grow() synchronizes with the device; call it outside graph capture.")
        if not self._uipc_warp.arrays.frame_status(self._engine).overflowed:
            return
        for _ in range(_MAX_REGROWS):
            self._regrow()
            if not self._solve_frame(self._dt).overflowed:
                break
        else:
            raise RuntimeError(f"SolverUIPC: the contact lists still overflow after {_MAX_REGROWS} enlargements.")
        self._engine.load_redo_state(self._engine.redo_state())
        if self.model.body_count:
            # what the solver wrote for the restored state, so that the step's own state_in is kept as it was
            self._store(self._body_q_written, self._body_qd_written, None)

    def graph_outdated(self) -> bool:
        """Whether graphs that hold :meth:`step` would run faster captured again.

        The PCG loop of a step re-reads its stopping test after a fixed number of iterations, 8 or 32, and work whose
        size only the device knows (the matrix conversion, the sort of body pairs) runs on a ladder of sizes that
        starts at a guess. Both are chosen when the step is enqueued: a captured step keeps what it was captured with.
        A step that is not captured chooses for itself (libuipc-warp's ``SimEngine.graph_outdated``), from the steps
        before. For captured steps, this takes the Newton and PCG iterations of every captured step replayed since the
        last call, which the steps count on the device, and the sizes the ladders took, and returns ``True`` when
        they ask for the other number or for other guesses; the engine then takes the guesses
        (``SimEngine.prepare_capture``), and the steps captured from then on take both. The graphs captured before
        stay valid and give the same results; only the loop and the ladders cost more. Call it outside graph
        capture, after replays (after :meth:`check_status`, for example); a caller that never calls it keeps 8 and
        no guesses. Reads the two counters and the ladders' counts back: two or three synchronizations.

        Returns:
            ``True`` when graphs that hold :meth:`step` should be captured again.
        """
        if self._engine is None:
            return False
        if self.model.device.is_capturing:
            raise RuntimeError("SolverUIPC.graph_outdated() reads from the device; call it outside graph capture.")
        newton, pcg = self._iterations.numpy().tolist()
        self._iterations.zero_()
        return self._engine_outdated(iterations=(newton, pcg))

    def check_status(self, observables: SolverBase.Observables | None = None, *, grow: bool = False) -> bool:
        """Raise when a step that wrote ``observables`` failed, and warn when one reached an iteration limit.

        A step captured in a CUDA graph cannot raise: it only writes how it ended into the observables passed to it (see
        :ref:`uipc-status`). Call this after replaying the graph, outside the capture, once for each container the
        replayed steps wrote. It reads the container back from the device (one synchronization).

        A coupled solver steps its entries without observables. The solver as an entry (:ref:`uipc-coupling`) keeps the
        status bits of every step it takes, captured or not, until a call without a container reads them: that call
        reports every step since the last such call, and clears the bits. A pass of a coupled step that the coupler
        solves again is replaced by the next pass: a coupled step reports its last pass.

        Args:
            observables: A container from :meth:`observables` with :attr:`SolverUIPC.ObservableKind.STATUS`
                requested, as passed to :meth:`step`. With ``SOLVER_RESIDUAL`` requested as well, the messages give
                the residual. ``None`` for the solver as an entry of a coupled solver: the bits it kept.
            grow: On :attr:`SolverUIPC.StatusBits.OVERFLOW`, call :meth:`grow` and return ``True`` instead of
                raising, whatever other bits are set: the steps ran without some contact pairs, which can cause the
                other failures, and the repeated steps report again.

        Returns:
            ``True`` when a contact list overflowed and ``grow`` enlarged the lists: the steps ran without some
            contact pairs, so restore the state they started from, capture every graph that holds :meth:`step`
            again and repeat them. ``False`` otherwise.

        Raises:
            RuntimeError: When a bit of :attr:`SolverUIPC.StatusBits.FAILED` is set and ``grow`` does not take an
                ``OVERFLOW``: the step's result must not be used. With independent worlds the bits are every world's
                own, and the message names the worlds that failed, whose results alone must not be used.
            ValueError: When ``observables`` does not hold the ``STATUS`` observable, or is ``None`` and the solver
                is no entry of a coupled solver.

        Warns:
            NewtonWarning: When :attr:`SolverUIPC.StatusBits.NEWTON_LIMIT`,
                :attr:`SolverUIPC.StatusBits.LINE_SEARCH_LIMIT` or :attr:`SolverUIPC.StatusBits.PCG_LIMIT` is set. None
                of them fails the step.
        """
        return status_module.check_status(self, observables, grow=grow)

    @override
    def reset(
        self,
        state: State,
        world_mask: wp.array[wp.bool] | None = None,
        flags: StateFlags | int | None = None,
    ) -> None:
        """Make the next step start as the first step of a new solver, from the model's state where ``flags`` ask.

        The attributes of ``state`` that ``flags`` select are set back to the model's (``model.body_q``, ``body_qd``,
        ``particle_q``, ``particle_qd``, ``joint_q``, ``joint_qd``) in the worlds that ``world_mask`` selects, as
        SolverVBD and SolverMuJoCo set them. The solver reads the bodies' state, not ``joint_q``: to start a link from
        the model's joint coordinates, run :func:`~newton.eval_fk` on ``state`` after the reset. The next step takes
        what the reset wrote as a new state (:ref:`uipc-state`), checked on the device as the first step's is
        (:ref:`uipc-start`); the model's start, which the solver may have moved apart when it was built, takes the
        same moves again.

        Besides its float64 state, which the next step compares with ``state_in`` (see :ref:`uipc-state`), the solver
        carries the friction of the last step's contacts from one step to the next, with ``integrator="bdf2"`` the
        integrator's history, and the Dahl hysteresis of its rod joints; this discards them, so that the next step is an
        implicit Euler step without friction and starts the hysteresis anew, as SolverVBD's reset does. The contacts
        themselves are reused only where nothing moved, where they are the ones a new solver finds. Launched on the
        device without synchronization, so it can be captured.

        Args:
            state: The state whose attributes ``flags`` select are set back to the model's (modified in place); the next
                step reads its own ``state_in``, which is usually this one.
            world_mask: Optional boolean mask of shape ``(world_count + 1,)``, the last entry the global entities. With
                several worlds the reset applies to the worlds it selects: their friction is discarded and their BDF2
                history and rod hysteresis start anew, and every other world keeps its own, bit for bit. With
                independent worlds (the default) the last entry selects nothing, since the global entities are no
                unknowns, as Newton lets a solver without global dynamic objects take it; with ``separate_worlds=False`` it
                discards the friction of every pair with a global entity, a global ground plane among them (see
                :ref:`uipc-worlds`). With one world the reset applies when the mask selects a world that owns particles
                or bodies. ``None`` resets. It selects the entities whose state ``flags`` set back the same way, a
                global one by its last entry.
            flags: The :class:`~newton.StateFlags` of the attributes set back: ``BODY_Q``, ``BODY_QD``,
                ``PARTICLE_Q``, ``PARTICLE_QD``, ``JOINT_Q`` and ``JOINT_QD``; an attribute that ``state`` does not hold
                is skipped. The force flags set nothing: forces are inputs of every step. ``None`` sets back every
                attribute, 0 none, and the reset only discards what the solver carries.

        Raises:
            ValueError: For an attribute ``flags`` select on another device than the model's.
        """
        super().reset(state, world_mask, flags)  # checks world_mask
        self._reset_state(state, world_mask, int(StateFlags.ALL if flags is None else flags))
        self._restore_pending = False  # the next step starts from the reset, not from a coupled step's start
        if self._engine is None:
            return
        features.reset(self, world_mask)  # the modules that keep a state across steps (the rods' hysteresis)
        features.reset_state(self, state, world_mask)  # and the state's history of those a State carries (tendons)
        if world_mask is None:
            # discard friction, restart BDF2 history and place the kinematic bodies and particles without a sweep
            self._engine.mark_written()
            self._placing.fill_(1)
            if self.model.body_count:
                self._body_hold.zero_()
            if self.model.particle_count:
                self._particle_hold.zero_()
            return
        if len(self._parts.aim_bodies):
            wp.launch(
                _release_held,
                len(self._parts.aim_bodies),
                inputs=[world_mask, self._body_entry, self._aim_rows],
                outputs=[self._body_hold],
                device=self.model.device,
            )
        if self._aim_particle_group is not None:
            wp.launch(
                _release_held,
                self._aim_particle_rows.shape[0],
                inputs=[world_mask, self._particle_entry, self._aim_particle_rows],
                outputs=[self._particle_hold],
                device=self.model.device,
            )
        if self._worlds is None:
            wp.launch(
                _any_selected,
                1,
                inputs=[world_mask, self._world_entries_device],
                outputs=[self._selected],
                device=self.model.device,
            )
        else:  # the subscenes of the selected worlds (libuipc-warp's requests per subscene)
            wp.launch(
                _subscenes_selected,
                self._worlds.count,
                inputs=[world_mask, self._subscene_entry, int(self._independent)],
                outputs=[self._selected],
                device=self.model.device,
            )
        self._engine.mark_written(where=self._selected)
        wp.launch(_place_where, self._placing.shape[0], inputs=[self._selected], outputs=[self._placing],
                  device=self.model.device)  # fmt: skip

    def _reset_state(self, state: State, world_mask: wp.array[wp.bool] | None, flags: int) -> None:
        """Set the attributes of ``state`` that ``flags`` select back to the model's, in the worlds ``world_mask``
        selects (``reset``); device work only."""
        model, device = self.model, self.model.device

        def selected(name: str, flag: StateFlags):
            array = getattr(state, name, None) if flags & int(flag) else None
            if array is not None and array.device != device:
                raise ValueError(f"SolverUIPC.reset: state.{name} is on {array.device}, the model on {device}.")
            return array

        count = model.world_count
        for name, flag, n, world in (
            ("body_q", StateFlags.BODY_Q, model.body_count, model.body_world),
            ("body_qd", StateFlags.BODY_QD, model.body_count, model.body_world),
            ("particle_q", StateFlags.PARTICLE_Q, model.particle_count, model.particle_world),
            ("particle_qd", StateFlags.PARTICLE_QD, model.particle_count, model.particle_world),
        ):
            array = selected(name, flag) if n else None
            if array is not None:
                wp.launch(_reset_rows, n, [world_mask, count, world, getattr(model, name)], [array], device=device)
        joint_q, joint_qd = selected("joint_q", StateFlags.JOINT_Q), selected("joint_qd", StateFlags.JOINT_QD)
        if model.joint_count and (joint_q is not None or joint_qd is not None):
            inputs = [world_mask, count, model.joint_world, model.joint_q_start, model.joint_qd_start, model.joint_q,
                      model.joint_qd]  # fmt: skip
            wp.launch(_reset_joints, model.joint_count, inputs, [joint_q, joint_qd], device=device)

    @override
    def notify_model_changed(self, flags: ModelFlags | int) -> None:
        """Take changed model properties.

        A property is either updated in place, which graphs captured before take, or it builds the solve again: the
        next step then reads ``state_in`` in full, and graphs that hold :meth:`step` must be captured again. By flag:

        * ``MODEL_PROPERTIES``: gravity, of every world, in place; with ``integrator="bdf2"`` the next step starts the
          history of the worlds whose gravity changed anew (:ref:`uipc-bdf2`). A new ``particle_mass`` (as a coupled
          solver gives its proxy particles their masses), ``particle_radius``, ``soft_contact_mu``, ``particle_mu``,
          ``spring_rest_length``, ``spring_stiffness`` or ``spring_damping``, a ``particle_grid`` set to None or back,
          or with ``contact_damping="material"`` a new ``soft_contact_kd``: rebuild.
        * ``BODY_INERTIAL_PROPERTIES``: the bodies' mass, centre of mass and inertia in place, with what follows them:
          the penalties of the joints, of hard attachments, of the distance, D6 and mimic joints, the default
          body stiffness, and the limit stiffness of the tendons. A body that becomes kinematic or dynamic, or a change
          of the mode that ``kinematic_motion=None`` picks, or of the kinematic bodies that aim: rebuild. The masses
          of the aims, which follow the masses of the dynamic bodies, in place too; those of the kinematic particles
          that aim: rebuild. New masses under ``contact_constitution="al-ipc"``, whose penalty follows the masses it
          was built with: rebuild. The joints' armature is checked again against the new inertia
          (:ref:`uipc-refused-joints`).
        * ``BODY_PROPERTIES``: which bodies are kinematic (``body_flags``), with the rebuilds of
          ``BODY_INERTIAL_PROPERTIES``; the masses are updated in place only under that flag.
        * ``SHAPE_PROPERTIES``: new shape transforms or scales, ``shape_material_mu``, ``shape_material_mu_static`` or
          ``shape_margin``, or with ``contact_damping="material"`` ``shape_material_kd``: rebuild.
        * ``SHAPE_TYPE_AND_SOURCE``: rebuild.
        * ``JOINT_PROPERTIES``: new joint types, bodies, frames or axes: rebuild.
        * ``JOINT_DOF_PROPERTIES``, ``JOINT_DOF_FORCE_PROPERTIES``, ``JOINT_DOF_INERTIAL_PROPERTIES`` and
          ``JOINT_REFERENCE_POSE_PROPERTIES``: the joints' drives, springs, damping, limits, velocity limits (when
          ``joint_velocity_limits`` is enabled, on by default), armature, effort limits and rest poses are read at every
          step, and their friction is written in place; these flags check them again against what
          :ref:`uipc-refused-joints` lists. A degree of freedom that gains or loses friction, a ball joint that gains a
          drive, spring, damping, armature or friction, and a distance joint that gains or loses its length or its
          range: rebuild.
        * ``CONSTRAINT_PROPERTIES``: the mimic constraints and MuJoCo's equality rows are checked again, so that a row
          enabled since the solver was built that SolverUIPC does not hold is refused (:ref:`uipc-equality`), and the
          particle-body attachments against what :ref:`uipc-attachments` refuses. The attachments' stiffness and enabled
          flags, and the equality rows' enabled flags, are read at every step, and new mimic coefficients are written
          in place. A new body, particle or point of an attachment, an attachment damping where the solve has none, a
          mimic constraint between other joints, or an equality row with other bodies, anchors, poses, types or links:
          rebuild.
        * ``TENDON_PROPERTIES``: the springs, damping, armature, friction and limits of fixed and spatial tendons in
          place. A fixed tendon with other joints or coefficients, or a spatial tendon with another path or other shapes
          on it: rebuild. Of Newton's tendons the compliance, damping and ``mu`` in place, and a new rest length as
          the state a reset restores (:ref:`uipc-routed-tendons`); new guides or geometry: ``ValueError``.
        * ``ACTUATOR_PROPERTIES``: the gains, biases and control ranges of the MuJoCo actuators that drive spatial
          tendons in place; an actuator that drives another tendon: rebuild. The solver keeps nothing of the other
          actuators.

        Every notification, whatever its flags, also compares the arrays the solve was built from that Newton has no
        flag for: ``tet_materials``, ``tri_materials``, ``edge_bending_properties``, the rest shapes and measures
        ``tet_poses``, ``tri_poses``, ``tri_areas``, ``edge_rest_angle`` and ``edge_rest_length``, ``particle_flags``,
        and which shapes collide with what,
        ``shape_flags``, ``shape_collision_group``, the collision filter pairs and ``shape_contact_pairs``. A change of
        any of them: rebuild. ``SHAPE_PROPERTIES`` and ``MODEL_PROPERTIES`` also warn, once each, of contact
        coefficients set since that the solver does not read (restitution, static friction on a shape whose kinetic
        friction is 0, torsional and rolling friction), and ``TENDON_PROPERTIES`` of a fixed tendon's friction solver
        parameters, as the solver warns of them when it is built (:ref:`uipc-not-read`).

        A notification that raises leaves the solver as it was: when a check refuses the model, or the solve built again
        fails, the solver keeps the solve it had and its next steps go on with it; notify again once the model is valid.
        A solver whose solve was lost, when enlarging the contact lists after an overflow failed (:meth:`step` raises
        then), builds it again at any notification.

        Raises:
            RuntimeError: When called inside a graph capture: the notification copies from the host.
            NotImplementedError: For model content the solver refuses (:ref:`uipc-refused`), which leaves the solver as
                it was.
            ValueError: For a value out of range, such as an inertia that is not positive definite, which leaves the
                solver as it was.
        """
        if self.model.device.is_capturing:
            raise RuntimeError("SolverUIPC.notify_model_changed() copies from the host; call it outside graph capture.")
        if self._empty:  # nothing moves
            return
        kept = (
            "SolverUIPC did not take this notification and keeps the solve it had: its next steps go on with it."
            if self._engine is not None
            else "SolverUIPC did not take this notification and still has no solve: its steps raise."
        )
        with notify_module.transaction(self, f"{kept} Notify again once the model is valid, or build a new solver."):
            notify_module.take_notification(self, flags)

    # ------------------------------------------------------------------ CouplingInterface
    @override
    def coupling_notify_iteration_restarts(self, enabled: bool) -> None:
        """Become an entry of a coupled solver (:ref:`uipc-coupling`): keep the status bits of every step for
        :meth:`check_status`, and when the coupler may solve a step again from its start, keep that start on the device.
        Outside graph capture: the coupler calls this once, after construction.

        Args:
            enabled: Whether the coupler may restart a step's solve: a ``SolverCoupledProxy`` with more than one
                iteration per step, or a ``SolverCoupledADMM`` with more than one. The solver then allocates the
                copy of a step's start (libuipc-warp's frame restart, and what the solver carries from step to step).
        """
        if self._sticky_status is None:
            coupling_module.allocate_kept_status(self)
        self._restarts = bool(enabled)
        if self._restarts:
            coupling_module.allocate_restart(self)

    @override
    def coupling_notify_input_state_update(
        self,
        state: State,
        flags: StateFlags | int,
        *,
        iteration_restart: bool = False,
        dt: float = 0.0,
    ) -> None:
        """Take note of a coupled solver's write of the entry's input state (:ref:`uipc-coupling`).

        Every step compares ``state_in`` with what the solver wrote last and takes what differs (:ref:`uipc-state`), a
        proxy's pose and twist without discarding friction, so a write needs nothing of its own. When the coupler
        restarts steps (:meth:`coupling_notify_iteration_restarts`), the next step after a write (``dt`` above 0) keeps
        its start on the device before it takes ``state_in``, and the next step after a restart's notification
        (``iteration_restart`` with ``dt`` above 0) starts from that start again instead: device copies, also inside a
        graph capture. A reset's notification (``dt`` 0) needs nothing: the coupled solver's ``reset`` calls
        :meth:`reset` next, with its world mask, which discards the friction and releases the kinematic aims of the
        worlds it selects.

        Raises:
            NotImplementedError: For a restart's notification from a coupler that did not announce restarts through
                :meth:`coupling_notify_iteration_restarts`: the solver keeps no start to restart from.
        """
        del state, flags
        if dt <= 0.0:
            return
        if not self._restarts:
            if iteration_restart:
                raise NotImplementedError(
                    "SolverUIPC cannot solve a step again from its start: the coupler did not announce restarts "
                    "(coupling_notify_iteration_restarts(True)), so the solver keeps no start to restart from."
                )
            return
        if iteration_restart:
            self._restore_pending = True
        else:
            self._save_pending = True

    @override
    def coupling_supports_full_surface_soft_contacts(self) -> bool:
        """``True``: the solver reads no :class:`~newton.Contacts`, of whatever kind, and finds its own contacts."""
        return True

    @override
    def coupling_supports_particle_body_attachments(self) -> bool:
        """``True``: the solver applies the particle-body attachments of its model view as libuipc's soft vertex
        stitch, a hard one with a ball joint's penalty (:ref:`uipc-attachments`)."""
        return True

    @override
    def coupling_prepare_proxy_contacts(
        self,
        state: State,
        contacts: Contacts | None,
        *,
        contacts_freshly_detected: bool = False,
    ) -> Contacts | None:
        """Return ``contacts`` as they are: the solver reads no :class:`~newton.Contacts`, and the contacts of a proxy
        with another proxy or with a static shape do not exist in its own (:ref:`uipc-coupling`)."""
        del state, contacts_freshly_detected
        return contacts

    @override
    def coupling_harvest_proxy_wrenches(
        self,
        body_local_to_proxy_global: wp.array[int],
        out_body_f: wp.array[wp.spatial_vector],
        *,
        body_qd_before: wp.array[wp.spatial_vector],
        state: State,
        state_out: State,
        contacts: Contacts | None,
        dt: float,
    ) -> None:
        """The proxy bodies' feedback of the step, from its contact forces (:ref:`uipc-coupling`).

        Zeroes ``out_body_f`` and adds, at every proxy body's index, the force at the end of the step of every contact
        term on the body's vertices, with its torque about the body's centre of mass in ``state_out``: the force this
        entry's content exerts on the proxy, as SolverVBD harvests it, rather than its change of momentum. Device work
        only, without synchronization; call it after :meth:`step`, in the graph that holds the step or outside it after
        a replay: the records are those of the last step, which the solver counts on the device.
        """
        del body_qd_before, state, contacts, dt
        coupling_module.harvest_proxy_wrenches(self, body_local_to_proxy_global, out_body_f, state_out)

    @override
    def coupling_harvest_proxy_particle_forces(
        self,
        particle_local_to_proxy_global: wp.array[int],
        out_particle_f: wp.array[wp.vec3],
        *,
        particle_qd_before: wp.array[wp.vec3],
        state: State,
        state_out: State,
        contacts: Contacts | None,
        dt: float,
    ) -> None:
        """The proxy particles' feedback of the step, from its contact forces (:ref:`uipc-coupling`): zeroes
        ``out_particle_f`` and adds, at every proxy particle's index, the force at the end of the step of every contact
        term on the particle. Device work only, without synchronization; call it after :meth:`step`, in the graph that
        holds the step or outside it after a replay (as :meth:`coupling_harvest_proxy_wrenches`)."""
        del particle_qd_before, state, state_out, contacts, dt
        coupling_module.harvest_proxy_particle_forces(self, particle_local_to_proxy_global, out_particle_f)

    def contact_stiffness(self, dt: float) -> np.ndarray:
        """The contact stiffness [Pa] of every contact pair in a step of length ``dt`` [s], per world: a float64 array
        of shape ``(model.world_count,)``, world ``k``'s pairs taking entry ``k``.

        It is ``contact_kappa``, or for ``contact_kappa=None`` the lower bound of libuipc's stiffness range for this
        model and ``dt`` (see :ref:`uipc-contact`). With ``contact_kappa=None`` and independent worlds every world has a
        range of its own, that of the world alone (see :ref:`uipc-worlds`), and a
        world in which nothing moves, which has no contact, has 0; otherwise every entry is the one solve's value. 0
        everywhere for a model without particles and bodies, which has no contact."""
        out = np.zeros(self.model.world_count, np.float64)
        if self._engine is None:
            return out
        policies = self._engine.world_contact_stiffness
        if policies is not None:  # every world's own range (libuipc-warp's independent worlds)
            out[self._status_entries] = [policy.resolve(dt)[1] for policy in policies]
            return out
        policy = self._engine.contact_stiffness
        out[:] = self._config.kappa if policy is None else policy.resolve(dt)[1]
        return out

    def frame_stats(self) -> dict[str, int | bool]:
        """The solver's counters of the last step. Synchronizes with the device.

        The keys are:

        * ``newton_iterations``: the Newton iterations of the step; with independent worlds those of the step's loop,
          which runs as long as a world is in it, so those of the slowest world.
        * ``pcg_iterations``: the PCG iterations of the step, summed over its Newton iterations.
        * ``line_search_trials``: the trials of the step's line searches, summed over its Newton iterations.
        * ``converged``: whether the Newton loop ended on its convergence test (with independent worlds: in every
          world), not at ``newton_max_iterations`` or on a failure.
        * ``new_body_states``: the dynamic bodies whose state the step took from ``state_in`` rather than from what
          the solver wrote last (:ref:`uipc-state`): every body at the first step and after a reset, and every body
          whose ``body_q`` or ``body_qd`` the caller rewrote. Each discards its friction and starts its BDF2 history
          anew, so a count above 0 at every step, as from :func:`~newton.eval_fk` rewriting a chain whose root is
          kinematic, means that friction never acts on those bodies (pass ``body_flag_filter=BodyFlags.KINEMATIC``
          to ``eval_fk``, see :ref:`uipc-kinematic-bodies`).

        A model without particles and bodies has no solve: 0 iterations, trials and new states, and ``converged``.
        """
        if self._engine is None:
            return {"newton_iterations": 0, "pcg_iterations": 0, "line_search_trials": 0, "converged": True,
                    "new_body_states": 0}  # fmt: skip
        stats = self._engine.frame_stats()
        out = {key: stats[key] for key in _FRAME_STATS}
        out["new_body_states"] = int(self._bodies_taken.numpy()[0]) if self.model.body_count else 0
        return out
