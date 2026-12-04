.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

.. currentmodule:: newton

UIPC
====

:class:`~newton.solvers.SolverUIPC` simulates soft bodies, cloth, particles and
rigid bodies with Incremental Potential Contact (IPC): each step is an implicit
time step in which a barrier energy keeps surfaces apart, so that no surface
passes through another. The solver runs on
`libuipc-warp <https://github.com/OrangeEarth15/libuipc-warp>`_, a Warp
implementation of the libuipc simulator, through its array interface; no libuipc
build is needed. libuipc-warp is not publicly released yet: its GitHub
repository is private, and access is given on request (:ref:`uipc-stepping`).

.. experimental::

   :class:`~newton.solvers.SolverUIPC` is experimental. Its options and its
   behavior may change without the normal deprecation period.

This page is the UIPC backend guide: when to choose the solver, how to build and
step it, how it takes each part of a Newton model, and what it refuses. The API
reference of :class:`~newton.solvers.SolverUIPC` documents every method, and that
of :class:`~newton.solvers.SolverUIPC.Config` every option.

When to choose SolverUIPC
-------------------------

Choose SolverUIPC when contact must never let surfaces cross: cloth that folds
onto itself, stacks and piles, soft bodies pressed together, thin parts in tight
spaces. IPC guarantees this by its construction. A barrier energy grows without
bound as the distance between two surfaces falls toward zero, and continuous
collision detection (CCD) stops every update of the positions before the first
time of impact, so no update can carry a surface through another. The
method is that of Li et al., "Incremental Potential Contact: Intersection- and
Inversion-free, Large-Deformation Dynamics", ACM Transactions on Graphics 39(4),
2020, as libuipc implements it.

What it costs:

- A step is a full implicit solve: a Newton loop with a line search, and a
  preconditioned conjugate gradient (PCG) solve in every Newton iteration. It
  costs more than an explicit substep, and in exchange takes larger steps:
  Newton's ``cloth_uipc`` example takes two steps per 60 Hz frame.
- Surfaces in contact rest a small gap apart, up to the barrier distance
  ``d_hat``: 1 cm by default, less near small parts (see
  :ref:`uipc-d-hat`).
- Every pair of surfaces must start apart: the solver moves parts that start
  touching, inside their margins or crossed apart before the first step, and
  warns (see :ref:`uipc-start`).
- Rigid bodies are libuipc's affine bodies, held close to rigid by a stiff
  energy, and joints are penalty energies, not hard constraints (see
  :ref:`uipc-rigid-bodies` and :ref:`uipc-joints`).
- It runs on CUDA devices only, and computes no gradients.

The :ref:`Supported Features` matrix and the :ref:`Joint feature support` tables
compare it with Newton's other solvers.

.. _uipc-stepping:

Construction and stepping
-------------------------

SolverUIPC runs on the optional ``libuipc-warp`` package, 0.6.0 or a later 0.6
release (``>= 0.6.0, < 0.7.0.dev0``). A 0.x minor release of libuipc-warp may
change the interface the solver calls, so the solver refuses 0.7.0.dev0 and
later until it has been tested with them.
libuipc-warp has no package on PyPI: install it from its GitHub repository into
the environment of Newton, at the newest release the solver is tested with,
since the repository's main branch moves on to the next minor release. The
repository is private until libuipc-warp is released, and access is given on
request.

.. code-block:: console

   pip install git+https://github.com/OrangeEarth15/libuipc-warp@v0.6.0

Its README gives the requirements: Linux, an NVIDIA driver that supports CUDA
12.4 or newer, and Python 3.11 to 3.13.

Building the first solver imports libuipc-warp, and raises
:class:`ImportError` when it is missing, older than 0.6.0, or 0.7.0.dev0 or
later; the message names what is wrong. Versions compare in PEP 440 order,
where a development build comes before its release: a build of 0.6.0.dev0 is
refused, one of 0.6.1.dev0 is taken, and 0.7.0.dev0 is refused. Build the model
on a CUDA device and step it as any other solver:

.. code-block:: python

   import warp as wp

   import newton
   from newton.solvers import SolverUIPC

   wp.config.log_level = wp.LOG_WARNING  # no Warp banner, no line per loaded kernel module

   builder = newton.ModelBuilder()  # z up, gravity 9.81 m/s^2 along -z
   builder.add_ground_plane()
   box = builder.add_body(xform=wp.transform((0.0, 0.0, 0.3), wp.quat_identity()))
   builder.add_shape_box(box, hx=0.1, hy=0.1, hz=0.1)  # a 20 cm cube, density 1000 kg/m^3
   model = builder.finalize(device="cuda:0")

   solver = SolverUIPC(model)
   state_0, state_1 = model.state(), model.state()
   control = model.control()
   dt = 1.0 / 60.0  # one step of 1/60 s is one implicit solve
   for _ in range(60):  # one second
       solver.step(state_0, state_1, control, None, dt)
       state_0, state_1 = state_1, state_0
   z = float(state_0.body_q.numpy()[box, 2])  # the height of the box's centre
   print(f"gap under the box: {1e3 * (z - 0.1):.2f} mm")
   print("Newton iterations of the last step:", solver.frame_stats()["newton_iterations"])

It prints:

.. code-block:: text

   gap under the box: 9.31 mm
   Newton iterations of the last step: 1

The box rests just inside ``d_hat``, 1 cm for this model, where the barrier
holds its weight. The last digits can differ from run to run, because the solver
sums with floating-point atomics.

Each :meth:`~newton.solvers.SolverUIPC.step` is one implicit time step, by
default of implicit Euler: a Newton loop with a backtracking line search, a
block-diagonal (block-Jacobi) preconditioned conjugate gradient solve in every
Newton iteration, barrier contact with lagged friction, and CCD. The loops run
on the device under ``wp.capture_while``, so a step never synchronizes with the
host when it is captured in a CUDA graph. Contact lists start sized for typical
held contacts (libuipc-warp's ``contact_sizing="held"`` default) to keep device
memory compact. A step that is not captured runs its solve as a CUDA graph of
its own, then reads how it ended (one synchronization): when a contact list
overflowed, it enlarges the lists in place—keeping the engine, vertex arrays,
element groups, extensions and frame restart while replacing only the contact
list buffers—and solves the step again (up to 8 times); when the step failed,
it raises :class:`RuntimeError`.
A contact list holds at most 2^28 candidate pairs: a model whose lists would
need more, when the solver is built or after an overflow, raises
:class:`ValueError` naming the list and what makes it long (the triangles of
the shapes, ``body_shape_segments``, ``d_hat``, and bodies that lose their shape
under the default ``body_stiffness``). A step whose longer lists cannot be allocated, past that limit or for lack of
device memory, raises and leaves the solver without a solve: subsequent steps
raise :class:`RuntimeError` until :meth:`~newton.solvers.SolverUIPC.notify_model_changed`
builds it again.
A captured step can do neither, and reports through the ``STATUS`` observable
instead (see :ref:`uipc-status`). :meth:`~newton.solvers.SolverUIPC.frame_stats`
gives the last step's Newton iterations, PCG iterations and line-search trials,
and whether its Newton loop converged.

Pass ``None`` as the ``contacts`` argument of
:meth:`~newton.solvers.SolverUIPC.step`: the solver detects its own contacts and
reads none from it. With the ``CONTACT_F`` observable requested, pass a
:class:`~newton.Contacts` buffer instead: the step writes its contact rows into
it (see :ref:`uipc-contact-output`).

.. _uipc-arguments:

The solver's options
~~~~~~~~~~~~~~~~~~~~

The solver takes its options as one :class:`~newton.solvers.SolverUIPC.Config`,
as :class:`~newton.solvers.SolverKamino` does; ``None`` gives the defaults:

.. code-block:: python

   config = SolverUIPC.Config(integrator="bdf2", contact_d_hat=0.005)
   solver = SolverUIPC(model, config)
   print(solver.config.kinematic_motion)  # the mode the default picked

The fields are grouped by the prefix of their names. The defaults follow
libuipc-warp's array-path defaults—chosen for physical accuracy and memory
efficiency (tighter Newton and PCG tolerances, per-part PCG stopping, held
contact-list sizing with in-place growth, rigid-flight body rotation under both
BDF1 and BDF2, and automatic BDF2 history restart on ``dt`` changes)—and
Newton's other solvers where libuipc has no equivalent.
:attr:`~newton.solvers.SolverUIPC.config` gives the options a solve takes, with
what ``None`` resolves to there: the mode ``kinematic_motion=None`` picked, the
Newton tolerances, which a model with joint friction lowers, the semi-implicit
exit and the friction's re-lags. It is a copy; the solver keeps its own.

.. list-table::
   :header-rows: 1
   :widths: 24 22 54

   * - field
     - default
     - what it sets
   * - ``contact_d_hat``
     - ``None``: 0.01 m, or less near small parts and close starts
     - The barrier distance [m] of every shape and particle: the barrier acts
       on pairs closer than this, and surfaces at rest stay up to this far
       apart (:ref:`uipc-d-hat`).
   * - ``contact_kappa``
     - 1e9
     - The barrier stiffness of a contact pair whose ``d_hat`` is 1 cm; a pair
       of another ``d_hat`` takes it scaled so that its force at a given share
       of ``d_hat`` stays the same (:ref:`uipc-d-hat`, :ref:`uipc-contact`).
       ``None`` takes the lower bound of libuipc's stiffness range, from the
       model and the step size, libuipc's default, with libuipc's barrier.
   * - ``contact_mesh_thickness``
     - 0
     - The contact thickness [m] of the vertices of cloth and tetrahedra, or
       ``"radius"`` for each connected mesh's ``particle_radius`` capped at a
       quarter of its shortest rest edge; per-part overrides via
       ``uipc:contact_mesh_thickness`` (:ref:`uipc-contact`).
   * - ``contact_mesh_self_collision``
     - ``True``
     - Whether connected cloth and tetrahedral meshes collide with themselves;
       per-part overrides via ``uipc:contact_mesh_self_collision``
       (:ref:`uipc-contact`).
   * - ``contact_damping``
     - ``None``
     - A viscous damping of the normal motion of surfaces in contact
       (:ref:`uipc-contact-damping`).
   * - ``contact_friction_epsilon``
     - 0.01
     - The friction's smoothing speed [m/s], libuipc's ``eps_velocity``: below
       it the friction force is viscous, growing from zero with the sliding
       speed (:ref:`uipc-contact`).
   * - ``contact_friction_relags``
     - ``None``: 4 under ``"bdf2"`` (barrier), else 0
     - How many times a step may take its friction again at its end and
       solve on (:ref:`uipc-friction-relags`).
   * - ``contact_constitution``
     - ``"ipc"``
     - The barrier, or ``"al-ipc"``, libuipc's augmented-Lagrangian contact
       (:ref:`uipc-al-ipc`).
   * - ``newton_velocity_tolerance``
     - ``None``: ``min(0.05, 0.4 * contact_friction_epsilon)`` (4e-3 by default)
     - The Newton loop ends when an update moves no vertex faster than this
       [m/s] (:ref:`uipc-tolerances`).
   * - ``newton_transrate_tolerance``
     - ``None``: twice that per metre (8e-3 by default)
     - The same test for the rotation part of a rigid body [1/s].
   * - ``newton_max_iterations``
     - 1024
     - The most Newton iterations of a step.
   * - ``newton_semi_implicit``, ``newton_semi_implicit_k_min``
     - ``None`` (``False`` on barrier; ``True`` under AL-IPC), 6
     - libuipc's early exit: after ``newton_semi_implicit_k_min`` Newton
       iterations, the loop ends once the steps taken add up to a full update
       (:ref:`uipc-tolerances`).
   * - ``line_search_max_iterations``
     - 32
     - The most backtracking trials of a line search.
   * - ``pcg_tolerance``
     - 1e-6
     - The PCG's tolerance, relative to each statically coupled part's first
       residual (``pcg_stop="parts"``). libuipc's 1e-3 loses the momentum of
       light, stiff parts (:ref:`uipc-tolerances`).
   * - ``pcg_preconditioner``
     - ``"diag"``
     - The block-diagonal preconditioner, or ``"mas"`` for particles, cloth
       and tetrahedra (:ref:`uipc-mas`).
   * - ``integrator``
     - ``"bdf1"``
     - Implicit Euler, or ``"bdf2"`` (with rigid-flight body rotation under
       either, and automatic BDF2 restart on ``dt`` changes; :ref:`uipc-bdf2`,
       :ref:`uipc-rigid-bodies`).
   * - ``body_stiffness``
     - ``None``: up to 1e8
     - The stiffness [Pa] that holds an affine body close to rigid
       (:ref:`uipc-rigid-bodies`).
   * - ``body_rounded_shapes``
     - ``"exact"``
     - A sphere as its centre and a capsule as its centre segment, with
       the radius as contact thickness, or ``"mesh"``, triangulated
       (:ref:`uipc-rounded-shapes`).
   * - ``body_shape_segments``
     - 24
     - The segments around a cylinder, cone or ellipsoid, and around a
       sphere or capsule with ``body_rounded_shapes="mesh"``, when it is
       triangulated.
   * - ``kinematic_motion``, ``kinematic_strength_ratio``
     - ``None``, 100
     - How a kinematic body or particle follows ``state_in``, and the
       strength of its pull (:ref:`uipc-kinematic-bodies`).
   * - ``joint_strength_ratio``
     - 100
     - The stiffness of the joints' penalties, relative to the mass they join
       (:ref:`uipc-joints`).
   * - ``joint_velocity_limits``
     - ``True``
     - Bound a degree of freedom's speed by ``joint_velocity_limit``
       (:ref:`uipc-joints`).
   * - ``tendon_activation_tol``
     - 2e-3
     - The hysteresis of the tendons' dynamic rollers, as for SolverXPBD
       (:ref:`uipc-routed-tendons`).
   * - ``cloth_strain_rate``
     - ``None``
     - ``None`` uses the isotropic stable Neo-Hookean cloth membrane (with
       per-triangle Baraff-Witkin opt-in via ``uipc:cloth_strain_rate``); a
       non-negative number selects Baraff-Witkin for all cloth triangles with
       that strain-limiting :math:`\eta` (:ref:`uipc-cloth`).
   * - ``separate_worlds``
     - ``True``
     - Solve every world as it would be alone, as
       :class:`~newton.solvers.SolverMuJoCo`'s ``separate_worlds`` does;
       ``False`` solves several worlds as one (:ref:`uipc-worlds`).

The config checks its fields when it is built, and the solver again when it is
given one: :class:`ValueError` for a value out of range and for a value other
than the default of a field that the other fields leave unread:
``contact_kappa`` (also ``None``) with ``contact_constitution="al-ipc"``, which
has no barrier, a positive ``contact_friction_relags`` there, and
``kinematic_strength_ratio`` with ``kinematic_motion="jump"``.
``contact_mesh_thickness`` (or ``"radius"``), ``cloth_strain_rate`` (or
``None``), ``joint_strength_ratio`` and ``kinematic_strength_ratio`` must be
finite and not negative;
``contact_kappa``, ``contact_d_hat``, ``body_stiffness`` and the Newton
tolerances ``None`` or finite and positive; ``body_shape_segments`` a whole
number of at least 3. A joint's limit damping (``joint_limit_kd``) and effort
limit (``joint_effort_limit``) are always read: set them in the model to leave
them out, as for Newton's other solvers.

.. _uipc-status:

Status of a step
~~~~~~~~~~~~~~~~

A step captured in a CUDA graph cannot raise and cannot enlarge the contact
lists: it writes how it ended into the observables passed to it. A caller that
captures :meth:`~newton.solvers.SolverUIPC.step` therefore requests
``SolverUIPC.ObservableKind.STATUS``, passes one container to each captured
step (a container holds the status of the last step that wrote it), and calls
:meth:`~newton.solvers.SolverUIPC.check_status` with every container after each
replay:

.. code-block:: python

   import warp as wp

   import newton
   from newton.solvers import SolverUIPC

   wp.config.log_level = wp.LOG_WARNING

   builder = newton.ModelBuilder()
   builder.add_ground_plane()
   box = builder.add_body(xform=wp.transform((0.0, 0.0, 0.3), wp.quat_identity()))
   builder.add_shape_box(box, hx=0.1, hy=0.1, hz=0.1)
   model = builder.finalize(device="cuda:0")
   solver = SolverUIPC(model)
   state_0, state_1 = model.state(), model.state()
   dt = 1.0 / 120.0

   # one container per captured step: a container holds the status of the last step that wrote it
   kinds = {SolverUIPC.ObservableKind.STATUS}
   status = [solver.observables(kinds), solver.observables(kinds)]
   with wp.ScopedCapture() as capture:  # two steps, so that the states end where they started
       solver.step(state_0, state_1, None, None, dt, observables=status[0])
       solver.step(state_1, state_0, None, None, dt, observables=status[1])

   for _ in range(60):  # one second
       wp.capture_launch(capture.graph)
       for observables in status:
           solver.check_status(observables)  # raises RuntimeError if the step failed
   print(f"box centre after 1 s: {float(state_0.body_q.numpy()[box, 2]):.4f} m")

It prints ``box centre after 1 s: 0.1093 m``.

The status is a mask of :class:`~newton.solvers.SolverUIPC.StatusBits`. A bit of
``StatusBits.FAILED`` means the step failed and its result must not be used. A
step that failed on anything but ``OVERFLOW`` ends where it started: the solve
is back at the state of the step's start, which a captured step writes into
``state_out``, with its friction discarded and its BDF2 history started anew,
as after a state written between steps; with independent worlds each world that
failed so, while the others take their step. The bits:

- ``OVERFLOW``: a contact list was too short, and the step ran without the
  pairs that did not fit.
- ``NONFINITE_ENERGY``, ``NONFINITE_PCG_INIT``, ``NONFINITE_PCG_ITER``: the
  solve met a value that is not finite.
- ``THICKNESS_VIOLATED``: a contact pair started at or inside its contact
  thickness, or a state written since the last step put surfaces through each
  other, a point inside a solid, or surfaces within their contact thickness
  (:ref:`uipc-start`).
- ``INVALID_CCD_STEP``: CCD admitted no update, or a move written since the
  last step met a surface (:ref:`uipc-kinematic-bodies`). It is the same bit,
  ``1 << 4``, as libuipc-warp's ``FrameStatusFlags.INVALID_TOI`` (aliased as
  ``INVALID_CCD_STEP``), which the engine names after the time of impact (TOI)
  that CCD computes; libuipc-warp's `array interface guide
  <https://github.com/OrangeEarth15/libuipc-warp/blob/v0.6.0/docs/array-api.md#how-a-frame-ended>`__
  describes that flag.
- ``TRAVERSAL_EXHAUSTED``: a search of the collision tree ran out of its node
  budget, so contact candidates are missing.
- ``INVALID_STITCH``: a stiffness or rest length of an attachment, a spring or
  a distance joint, written since the last step, is not finite or is negative;
  the step did not run.

``NEWTON_LIMIT`` (the loop reached ``newton_max_iterations``), ``LINE_SEARCH_LIMIT``
(a line search ran out of trials) and ``PCG_LIMIT`` (a linear solve stopped at
its iteration limit) do not fail the step.
Under friction a line search can run out of trials in some runs and not in
others: lagged friction has no curvature beyond its smoothing band, so a Newton
update can slide a vertex past the turn of the friction energy, and the
backtracking cannot find a decrease. libuipc does the same on the same scenes;
the loop goes on from the last trial.
:meth:`~newton.solvers.SolverUIPC.check_status` raises :class:`RuntimeError` on
a failed step and warns with :class:`~newton.NewtonWarning` on an iteration
limit. With ``grow=True`` it answers ``OVERFLOW`` instead: it enlarges the engine's
contact lists in place (:meth:`~newton.solvers.SolverUIPC.grow`, keeping the
engine, vertex arrays, element groups and extensions intact) and returns
``True``. The caller then
restores the state the replayed steps started from, captures the graph again,
since the enlarged list buffers are new device arrays, and repeats the steps. Newton's
``cloth_uipc`` example does all of this. A later libuipc-warp may set bits above
``StatusBits.KNOWN``: they do not fail the step, and ``check_status`` warns,
naming them.

Request ``ObservableKind.SOLVER_RESIDUAL`` as well for the measure the Newton
loop stops on: the largest move of the last Newton update over
``newton_velocity_tolerance * dt``, the rows of a rigid body's rotation scaled by
``newton_velocity_tolerance / newton_transrate_tolerance``. It is dimensionless, at most 1
when the loop ended on its tolerance, above 1 when the semi-implicit exit ended
it, and infinite after a failure. With ``contact_constitution="al-ipc"`` the
step ends on AL-IPC's progress weight and ``SOLVER_RESIDUAL`` reports how far
the last Newton step was from the Newton tolerance (or infinite after a
failure).

Two choices of a step are fixed when it is captured: the PCG loop reads its
stopping test every 8 or 32 iterations, and work whose size only the device
knows starts from a guessed size. :meth:`~newton.solvers.SolverUIPC.graph_outdated`,
called after replays, returns ``True`` when the replayed steps asked for other
choices; capturing again then runs faster. The old graphs stay valid and give
the same results.

.. _uipc-state:

State
~~~~~

The solver keeps positions and velocities in float64 and writes ``state_out``
in float32. Every step reads ``state_in`` on the device. Where ``state_in`` holds
what the solver wrote last (the float32 rounding of its state), the step goes on
from the float64 state; anything else is taken from ``state_in``, a body as the
rigid motion of its pose and twist. A new state for a particle or body that is
not kinematic discards the friction of that step's contacts, as libuipc does
after a state is written: friction acts again from the next step. With several
worlds only that world's friction is discarded. A state the caller rewrites at
every step so discards the friction at every step: the common case is a chain
whose kinematic root is driven by :func:`newton.eval_fk` from ``joint_q``, which
rewrites the dynamic links too, to the float32 rounding of the joint coordinates.
Pass ``body_flag_filter=BodyFlags.KINEMATIC`` to ``eval_fk`` there, so that it
writes the kinematic bodies alone. ``frame_stats()["new_body_states"]`` counts
the dynamic bodies a step took from ``state_in``: every body at the first step,
none in the steps after unless the caller wrote them.
:meth:`~newton.solvers.SolverUIPC.reset` discards friction, the history of
``integrator="bdf2"`` and the Dahl hysteresis of rod joints (:ref:`uipc-rods`),
also inside a captured graph, and sets the state's attributes that its
:class:`~newton.StateFlags` select back to the model's (by default all of
``body_q``, ``body_qd``, ``particle_q``, ``particle_qd``, ``joint_q`` and
``joint_qd``) in the worlds its ``world_mask`` selects, as SolverVBD and
SolverMuJoCo do: ``solver.reset(state, world_mask)`` starts those worlds' episode
anew. ``flags=0`` sets nothing and only discards what the solver carries. The
solver reads the bodies' state, not ``joint_q``: to start the links from the
model's joint coordinates, run :func:`newton.eval_fk` on the state after the
reset.

The solve is built at the model's state, :attr:`~newton.Model.body_q` and
``body_qd``, with one exception. A body whose pose there is the identity, where
:meth:`~newton.ModelBuilder.add_link` and :meth:`~newton.ModelBuilder.add_body`
put a body given no transform, starts where :func:`newton.eval_fk` puts it from
:attr:`~newton.Model.joint_q` and ``joint_qd``. As for Newton's other
maximal-coordinate solvers, the caller writes those poses into the state before
the first step (``newton.eval_fk(model, model.joint_q, model.joint_qd, state)``).
The same holds for a link of an articulation whose pose in the model is not
where forward kinematics puts it, as when an importer places a robot and the
caller then sets its ``joint_q``: the solve is built at the model's pose, and
the first step takes the pose the caller writes.

.. _uipc-start:

The start
~~~~~~~~~

The barrier needs every pair of surfaces apart at the start: its energy is
infinite at contact, and surfaces that cross stay crossed under it. Newton's
other solvers take a model whose parts start touching, inside their margins or
through each other, and push them apart over the first steps. SolverUIPC moves
them apart once, before the first step, and warns, naming what it moved, by how
much and why.

When the solve is built, the solver measures the model's state on the device,
every pair of primitives at once, with libuipc-warp's start check (bounding-volume
trees of the contact surface, no limit on the number of pairs). A start needs
moving where:

- an edge of one body crosses a triangle of another;
- a contact point of one body is inside a solid of another, found by casting
  rays: a closed shape (but a mesh that is not
  :attr:`~newton.Mesh.is_solid`) or a soft body. Cloth is a shell: what it
  encloses is outside it. A point under a height field is inside it too, as
  Newton's collision takes the space under a height field;
- a pair of primitives is at or inside its contact thickness (the sum of its
  two sides', see :ref:`uipc-contact`), up to the rounding of float32 positions:
  four float32 steps at the pair's largest coordinate. A point at or behind a
  plane is in contact with it.

The pairs inside one cloth or soft body are measured too, as the barrier acts
on them (it collides with itself), but not the edges of a body against its own
triangles, which the flat sheets of a cloth would give in rounding. Surfaces that
never move may touch or cross, and pairs that do not collide may overlap.

**What moves.** The parts of the model that move as one rigid translation, so
that nothing in them is strained: a body with the bodies its enabled joints tie
to it and the particles attached to it, and a cloth or soft body with the
particles its springs and bending edges join to it. A part with a fixed
particle, a kinematic body or a body whose start the caller writes (below) does
not move. The moves are the smallest translations, weighted by the parts'
masses, that give every pair in contact a gap of a tenth of its ``d_hat`` (just
outside a ``d_hat`` given to the solver, below) along
the direction of its closest points (where those coincide, as on the faces,
edges and corners of two aligned boxes, the direction nearest the line between
the two parts' centres), keep the pairs already closer than that from coming
closer, clear two crossing parts along one direction (of the crossed
triangles' normals and the line between the parts' centres, the one whose move
is shortest once measured: a move that runs a part into more of the other's
triangles is measured again and given up for a shorter one), and lift the points
inside a solid out along one direction, or out of a height field along its
normal. A part
held by a joint to the world (but a free joint) or to a part that does not
move counts a million times its mass: it moves only where nothing free can,
and its joint pulls it back over the first steps. The start is measured again
after the moves, and moved again until it is one the barrier takes. A part does
not move more than half its size (the diagonal of its contact surface's box); a
free particle, which nothing can thread, moves as far as it must.

**What is refused.** :class:`ValueError`, naming the two parts and why, for a
pair that no translation of the model's parts separates: two links of one
articulation or a cloth within its own contact thickness (one part), two parts
that do not move, a start that needs a part moved more than half its size (a nut
threaded through its bolt), and moves that push parts into other surfaces round
after round.

**Where the moves apply.** The model is not changed. The solve is laid out at
the moved start, and every step that takes the model's start from ``state_in``
takes the moves too: a body at the pose the solve was built from, a particle at
its position in the model, up to the rounding of float32 (a pose that forward
kinematics writes again counts). The first step
from :meth:`~newton.Model.state`, and every reset to it, start where the solve
starts. A state written otherwise is checked as written (below).

**Energy.** With the default ``d_hat`` the moved parts start outside their
barriers, as every part does (:ref:`uipc-d-hat`): each part takes 0.9 of its
smallest start gap, so a separated pair, a tenth of its ``d_hat`` apart, keeps
0.09 of its ``d_hat`` by size, and the barrier holds no energy at the start.
Three boxes of 0.25 m stacked in touching contact on the ground start 1, 2 and
3 mm higher and fall freely in the first step, at 9.81 m/s^2, into rest gaps
below those (their ``d_hat`` is 0.9 mm). A ``d_hat`` given to the solver is
kept, so a pair in contact is moved just outside it instead, 1.01 ``d_hat``
apart: the moves are larger (1 cm per contact with ``contact_d_hat=0.01``), and the
barrier still holds no energy at the start. Leave ``d_hat`` unset for the
smallest moves.

A gap inside ``d_hat`` is valid, but the barrier then starts compressed and
pushes the surfaces apart in the first steps: the energy it holds goes into
motion, the more the deeper the start. The default ``d_hat`` therefore stays
below the gaps of the start (:ref:`uipc-d-hat`). A ``d_hat`` given to the solver
is kept as given, and the solver warns, naming the closest pair, where parts
start inside it: with ``contact_d_hat=0.01`` a 0.2 m box of 8 kg 2 mm above the ground
is kicked up at 2.6 m/s, and two cloth sheets laid 1 mm apart with a ``d_hat``
of 7.7 mm are kicked apart at 1.8 m/s in the first step of 1/600 s.

The start is the state the first step takes. Where the model holds it, the
solver measures and moves it when it is built. The pose of a kinematic body,
and that of a link the model leaves at the identity or holds elsewhere than
forward kinematics puts it (:ref:`uipc-state`), are the caller's, written before
the first step: the pairs with such a body are not measured when the solver is
built, and the first step checks them on the device, on its ``state_in``,
captured or not, as it checks every state written between steps (below). Such a
start is not moved; place those bodies apart.

**States written between steps.** A step takes from ``state_in`` what differs
from what the solver wrote last (:ref:`uipc-state`), and the kernels that load it
note every position they take. Where a step takes a new position for a dynamic
body or particle, as after a reset, it first checks its start, on the device and
inside a captured graph too: the measurement above, of the pairs with a vertex whose
position was written. A pair that crosses, a point inside a solid, or a pair
at or inside its contact thickness (up to the rounding of float32 positions),
fails the step with
``THICKNESS_VIOLATED`` before it runs, and the bodies stay where they were
written. A captured step sets the bit; one that is not captured raises
:class:`RuntimeError` naming the pair, and with independent worlds only the
world of the pair fails. The check takes the written state as it is, with no
sweep from where the last step left it: a reset is a jump, not a motion, and a
body put back through the space another one fills is a valid reset. The moves
of kinematic bodies and particles and of a coupled solver's proxies are swept
instead (see :ref:`uipc-kinematic-bodies`), and checked as written only where a
step places them without a sweep: at the first step and at the steps after a
reset or a failed step. A step in which nothing new is written costs, besides
the comparison its loads make anyway, the reset of two small arrays of flags and
one conditional node: 12 µs on a captured step of 0.49 ms of 64 boxes resting on
the ground. A step that takes a written state searches the pairs near the
written vertices through bounding-volume trees refit to its start, those of the
written vertex's world only: one box written among the 64, or in one of 256
worlds of a box, adds 0.18 ms.

.. _uipc-tolerances:

Tolerances
~~~~~~~~~~

A step ends when the Newton update moves no vertex by more than
``newton_velocity_tolerance * dt``: the last update changes no velocity by more than
``newton_velocity_tolerance``. Its default is 0.4 ``contact_friction_epsilon``, 4e-3 m/s at the
default ``contact_friction_epsilon`` of 0.01 m/s, and at most libuipc's 0.05 m/s;
``newton_transrate_tolerance``, the same test on the rotation part of a rigid body,
takes twice that per metre, 8e-3 1/s, libuipc's ratio of 0.1 1/s to 0.05 m/s.
Every step ends on this test: libuipc's semi-implicit exit, which ends a step
after six Newton iterations whether it passed or not (below), is off by
default. The solver lowers the tolerances further in two cases: an entry of a
coupled solver with proxies takes 5e-4 m/s and 1e-3 1/s (:ref:`uipc-coupling`),
and a model with friction on its joints or tendons takes the rotation
tolerance at 0.4 ``contact_friction_epsilon`` too (:ref:`uipc-joint-terms`). A
model with capstan friction on Newton's own tendons keeps the tolerances and
takes a second Newton update in every step instead (:ref:`uipc-routed-tendons`).

The friction sets the scale. Below ``contact_friction_epsilon`` it is smoothed and stiff,
so the Newton updates of a contact or joint within that band are short, and a
loop that may end at a larger update leaves it undecided whether a contact
slides or sticks: at 0.01 m/s, ``contact_friction_epsilon`` itself, a cloth lying on a box
that jumps up 2 mm per step crumples, which it does neither in converged steps
nor at 4e-3 m/s. 0.4 ``contact_friction_epsilon`` is the largest tolerance at which a joint
loaded 1.5 times beyond its friction slides as it should whatever its axis
(:ref:`uipc-joint-terms`). A smaller ``contact_friction_epsilon`` lowers the default with
it.

What a step leaves unsolved adds up over many steps. The table gives the
largest distance of any particle or body from a run solved to 1e-6 m/s with
``pcg_tolerance`` 1e-9 and no exit, over the time given, at libuipc's
defaults, 0.05 m/s and 0.1 1/s with the semi-implicit exit, and at the
solver's, in Newton's examples that offer SolverUIPC and for a 0.2 m box sliding
down a slope of 30 degrees with a ``d_hat`` of 1 mm, with the time per frame of
the examples at both (on an RTX PRO 5000):

.. list-table::
   :header-rows: 1
   :widths: 40 18 18 24

   * - scene
     - libuipc's defaults
     - defaults
     - ms per frame
   * - ``softbody_gift``, 1 s
     - 114 mm
     - 0.30 mm
     - 157, 451
   * - ``cloth_hanging``, 2 s
     - 7.6 mm
     - 7 µm
     - 17.4, 23.9
   * - ``pyramid``, one pyramid of five rows, 2 s
     - 1.7 mm
     - 0.08 mm
     - 6.1, 6.2
   * - box sliding with friction 0.2, 1 s (1.6 m)
     - 1.59 m: it hardly slides
     - 0.78 mm
     -
   * - box sliding with friction 0.5, 1 s (0.34 m)
     - 0.34 m: it hardly slides
     - 1.5 mm
     -
   * - ``softbody_hanging``, 2 s
     - 0.21 mm
     - 0.05 mm
     - 11.3, 14.9
   * - ``robot_cartpole``, 2 s
     - 2.4 mm
     - 1.7 mm
     - 13.5, 17.5
   * - ``robot_anymal_d``, 3 s
     - 0.39 mm
     - 0.37 mm
     - 9.3, 9.9
   * - ``robot_g1``, 2 s
     - 0.17 to 0.65 mm
     - 0.25 mm
     - 77, 93

The semi-implicit exit ended the steps of ``softbody_gift`` and of the cloth
sliding against itself in ``cloth_hanging`` that needed more than six
iterations; the tolerance of 0.05 m/s left the stack of boxes off, and the
sliding boxes, which start at rest in the static range of their friction with a
``d_hat`` of 1 mm, all but stuck: each step ended after one Newton iteration. The robots' differences are those of their many rotating links and do
not shrink much below either tolerance, and two runs at libuipc's defaults part
by as much (``robot_g1`` 0.17 and 0.65 mm). The cart of ``robot_cartpole``
moves 0.2125 m in 1 s of steps of 1/600 s at either setting, SolverMuJoCo and
SolverFeatherstone move it 0.2133 m, and SolverUIPC solved to 1e-5 m/s 0.2128
m, implicit Euler's own difference; with libuipc's ``pcg_tolerance`` of 1e-3
it moved 0.272 m: the PCG left it short, not the Newton loop (below). The
converged box sliding with friction 0.5 slides 4.5% further than Coulomb's law
in that second, at any tolerance: at rest the friction rises from zero over
``contact_friction_epsilon``, and a box held by friction creeps at a speed below
``contact_friction_epsilon``.

The defaults cost time where steps need many Newton iterations: in the
examples, ``softbody_gift`` takes 451 ms per frame instead of 157 (21.5 Newton
iterations per step instead of 7.1, where libuipc's exit had ended 95% of the
steps 10 to 500 times above the tolerance), ``robot_ur10``, whose arms swing
fast, 147 instead of 85, ``softbody_dropping_to_cloth`` 64 instead of 48 and
``robot_g1`` 93 instead of 77; ``pyramid``, ``robot_anymal_d`` and
``cloth_twist`` take within 8% as long. Pass ``newton_semi_implicit=True``,
``newton_velocity_tolerance=0.05`` and ``newton_transrate_tolerance=0.1`` for libuipc's
steps.

The semi-implicit exit can end the loop before the tolerance test passes. After
the first ``newton_semi_implicit_k_min`` Newton iterations, every iteration multiplies
a factor :math:`\beta`, which starts at 1, by :math:`1 - \alpha`, where
:math:`\alpha` is the length of the step that continuous collision detection
allows the iteration's update (1 for the full update), and the loop ends once
:math:`\beta \le 10^{-3}` (libuipc's ``newton/semi_implicit/beta_tol``). The
step that ends the loop is taken at that length without the line search's test
of the energy, as libuipc takes it. So the first update after that point that
the collision detection does not shorten is taken whole and ends the loop, and
so do shorter steps whose factors :math:`1 - \alpha` multiply to
:math:`10^{-3}` or less. With the exit on, a larger ``newton_semi_implicit_k_min`` lets
more steps converge: at 12 and libuipc's tolerances, ``softbody_gift`` ends 9 mm
from the converged run after 1 s and ``cloth_hanging`` 1.5 mm after 2 s, the
latter in as much time as at 6.

Every Newton update is the result of a PCG solve. On libuipc-warp's array path,
PCG uses per-part stopping (``pcg_stop="parts"``) on both single-world and
independent-world solves (under both ``"diag"`` and ``"mas"`` preconditioners):
every statically coupled component must reduce its residual in the norm of the
preconditioner, :math:`r^T z`, to ``pcg_tolerance`` times its own first value
(floored at :math:`10^{-10}` of the world's first :math:`r^T z`), rather than
stopping on a single scene-wide sum. A stiff or heavy component therefore does
not end the linear solve while a light or uncoupled component is still
unconverged. Even within one statically coupled part, in a direction in which a
part is much stiffer than it is heavy, the update stops short of the Newton
step: with
the block-diagonal preconditioner, the motion of a light, stiff cloth as a whole
barely shows in :math:`r^T z`, most of all where that motion runs in the plane
of its triangles, as the fall of a vertical strap does. The tolerance test
measures the shortened update, so a step can pass it with the part's motion
short, and the semi-implicit exit takes such an update whole anyway: the part
loses momentum. A tight ``pcg_tolerance`` prevents this, a lower
``newton_velocity_tolerance`` only in part, since its test measures the same shortened
update. At ``dt`` = 1/600 s, a step of free fall from rest moves a vertex by
:math:`g \Delta t^2` = 27 µm, less than the 83 µm the default test lets through,
so the first update ends such a step whatever the solve reached. At libuipc's
``pcg_tolerance`` of 1e-3, a closed strap of cloth of 0.02 kg/m² with a
membrane of 1e5 N/m falls 2% slower than gravity, in libuipc too, and 0.9%
slower with a ``newton_velocity_tolerance`` of 0.005. The solver's default, 1e-6,
keeps it on implicit Euler's heights to 1e-4 of its fall. The tighter solve
takes more PCG iterations and saves Newton iterations: of the scenes of Newton's
examples that offer SolverUIPC, those of rigid bodies and rods take as long per
frame as at 1e-3, ``cloth_hanging`` and ``softbody_hanging`` less, and
``softbody_dropping_to_cloth`` 16% longer.

Newton's ``softbody_gift`` example ties two such straps around four soft blocks
of 400 kg, 5 to 15 mm from them. With libuipc's ``pcg_tolerance`` of 1e-3 and
Newton tolerances, and a ``d_hat`` of 1 cm that the straps started inside, after
one second of free fall the blocks were 0.1 to 0.5 m higher than they should be,
the straps were stretched by 14 to 45%, and two runs were 0.6 m apart; with
``pcg_tolerance`` 1e-6 the blocks fell as they should, the straps stretched by
at most 3% in the air and two runs were 0.1 m apart. At the defaults, with the
straps' ``d_hat`` below their start gap (:ref:`uipc-d-hat`), every step of the
fall reaches the tolerance, in 19 Newton iterations on average, the straps do
not stretch in the air, and the run stays within 0.3 mm of a run solved to 1e-6
m/s for its first second. For light, stiff cloth, ``pcg_preconditioner="mas"``
(:ref:`uipc-mas`) solves its motion as a whole in a few PCG iterations.

.. _uipc-d-hat:

The barrier distance d_hat
~~~~~~~~~~~~~~~~~~~~~~~~~~

``d_hat`` [m] is the distance below which the barrier acts. With the default
stiffness a surface at rest settles just inside it: the box above rests 9.3 mm
over the ground with ``d_hat`` 1 cm, and of the shapes of Newton's
``basic_shapes`` example a sphere rests 9.5 mm, a capsule 9.3 mm and a cylinder
8.5 mm above their rest heights (triangulated, with ``body_rounded_shapes="mesh"``,
the sphere and the capsule rest 5.8 mm and 6.4 mm above them: several vertices
share the weight there, where the exact shape's one point carries it). Pass a
smaller ``contact_d_hat`` for tighter contact; the solver gives a given value to
every shape and particle. A smaller value makes the
barrier steeper, which can take more Newton iterations, and leaves less room
for a kinematic jump, which fails the step when it meets a surface (see
:ref:`uipc-kinematic-bodies`).

Without a ``contact_d_hat`` every shape and particle gets a value of its own,
as a libuipc geometry gets its meta ``d_hat``. Two surfaces in contact act
below the smaller of their two values (libuipc takes their mean), and a surface
and a plane below the surface's value. A part's value is libuipc's 0.01 m,
lowered to the limit of the part itself:

- a colliding shape: a quarter of its half-size, which is a sphere's or
  capsule's radius, the smaller of a cylinder's or cone's radius and half
  height, a box's or ellipsoid's smallest half extent, half of a mesh's
  thinnest extent, or half of a finite plane's shorter side;
- a free particle that collides: a quarter of its radius;
- the particles of cloth and tetrahedra: half the median rest length of the
  edges of the cloth and tetrahedra of their world.

An infinite plane and a height field set no limit. A small part leaves the
value of what it touches as it is: a box on the ground beside a free particle of
radius 2 mm keeps 0.01 m, and the particle's pairs act below its own 0.5 mm.

Then the values follow the gaps of the start. Where two parts, or a part and a
plane, start closer than the ``d_hat`` of their pair, the barrier would start
compressed (:ref:`uipc-start`): the part with the smaller value (both of two
equal ones) takes 0.9 of the smallest gap between them, so that every pair of
their primitives starts outside its barrier, holding no energy, and a part with
the larger value keeps it. Without this,
the 52 cards that Newton's ``cloth_poker_cards`` example stacks 1 mm apart, at
5 mm by their sizes, were launched at 110 m/s, and a 0.2 m box of 8 kg 2 mm above
the ground was kicked up at 2.6 m/s; now the cards take 0.9 mm and fall as a
stack, and the box takes 1.8 mm and falls onto the ground. The gap of a pair is
its distance less its contact thickness, measured as the start is measured
(:ref:`uipc-start`), between parts of different bodies, shapes, contact elements or subscenes
that can touch. A part keeps its smaller value for all its other pairs too,
whose barrier then acts closer than before; it still keeps every pair apart. The
gaps are those of the model's state after the moves that part its surfaces
(:ref:`uipc-start`), measured whenever the solve is built, also within one cloth
or soft body (a cloth folded onto itself, a soft body whose surface comes close
to itself), whose barrier acts on its own pairs. Not measured, so not lowered
for: the bodies whose start the caller writes into the state (kinematic bodies,
and links placed by forward kinematics, :ref:`uipc-start`), and a state written
later, as by a reset to other positions than the model's: the values are those
of the solve, and a state that the solver wrote, at rest in the barrier, is not
one that starts compressed. AL-IPC, whose pairs join only when they touch, keeps
the values by size.

A part placed very close to what it rests on then also rests close to it, at the
same share of its smaller ``d_hat``. The barrier is a function of the gap
:math:`g` between the two surfaces (their distance less their contact
thicknesses), :math:`\kappa_p (g^2 - \hat d^2)^2 \log^2(g^2 / \hat d^2)`, and a
pair of ``d_hat`` :math:`\hat d` takes the stiffness
:math:`\kappa_p = \kappa\,(0.01\,\mathrm{m} / \hat d)^3`, ``contact_kappa``
the solver's (libuipc-warp's gap barrier). Its force at a gap :math:`u \hat d` is
then :math:`\kappa\,(0.01\,\mathrm{m})^3\,\psi(u)`, with
:math:`\psi(u) = -4\,\mathrm{d}/\mathrm{d}u\,[(u^2 - 1)^2 \log^2 u]`, whatever
``d_hat`` and the thicknesses are: a load :math:`F` on one pair rests at the share
:math:`u` of ``d_hat`` with :math:`\psi(u) = F / (\kappa \cdot 10^{-6}\,\mathrm{m}^3)`.
At the default ``contact_kappa`` (1000 N for the factor) a pair loaded with 1, 10, 100,
1000 and 10000 N rests at 0.975, 0.946, 0.884, 0.752 and 0.486 of its
``d_hat``: the box above rests at 0.933 of it, 9.3 mm with 1 cm and 0.42 mm with
the 0.45 mm it takes when placed 0.5 mm above the ground, and a box of 1000 kg
at 0.668. libuipc's barrier, :math:`\kappa (D - (\xi + \hat d)^2)^2 \log^2((D -
\xi^2) / (\hat d^2 + 2 \hat d \xi))` in the squared distance :math:`D` and the
thickness :math:`\xi`, pushes with :math:`\kappa \hat d^3` at a given share of
``d_hat``, so at a fixed ``contact_kappa`` the box sank to 40 µm with 0.45 mm and a box of
1000 kg to 14 µm with 1 mm, where a state written back after a step could put it
through the ground; and it grows with the thickness, so an exact sphere of 5 cm
pushed 1340 times harder than a thin pair at half of a ``d_hat`` of 1 mm.
``contact_kappa=None`` keeps libuipc's barrier, whose stiffness its range scales by
itself. A model built from a state in which parts already rest inside their
barrier, as a state saved from an earlier run, gets smaller values than that
run, and its parts settle again a little lower: pass the ``d_hat`` of that run.

A ``d_hat`` that spans a small shape lets it rest up to its own size away, and
puts more contact pairs inside ``d_hat`` than the contact lists hold. One as long
as the edges of a cloth or soft body puts its non-adjacent primitives inside
``d_hat`` at rest, and the barrier stretches it. A pair takes the smaller of its
two values, which is below both parts' limits. The particles of one cloth or
soft body take the smallest value among them, because libuipc-warp needs one
value on the corners of a contact triangle.

Every pair's energy is its own, whatever area of surface its primitives stand
for: a body resting on more pairs rests higher (the box above, resting on 4, 40
or 400 vertices of a triangulated bottom face, rests at 0.933, 0.969 and 0.985
of ``d_hat``), and ``contact_damping="material"`` adds up over the pairs of a
face.

With several worlds a world's parts get the values they would get with the
world alone, and a global shape keeps its own: every pair takes the smaller of
its two values. The values are chosen whenever
the solve is built. The solver also keeps the smallest value of all parts as
the value for the whole model, libuipc's ``contact/d_hat``, from which
libuipc's stiffness range is computed (``contact_kappa=None``, :ref:`uipc-contact`);
with independent worlds that range takes the smallest part of every world, not
only of its own.

.. _uipc-model-content:

Model content
-------------

The solver simulates:

- particles and tetrahedra, with libuipc's stable Neo-Hookean elasticity
  (:ref:`uipc-soft-bodies`);
- the activations of tetrahedra and cloth triangles, as rest shapes that
  contract or expand (:ref:`uipc-activations`);
- cloth: the triangles of :attr:`~newton.Model.tri_indices` that are on no
  tetrahedral body, as an isotropic stable Neo-Hookean membrane by default (or
  libuipc's Baraff-Witkin membrane where strain limiting is requested), and the
  bending edges of :attr:`~newton.Model.edge_indices`, as explicit
  discrete-shell hinges (:ref:`uipc-cloth`);
- springs between particles (:ref:`uipc-soft-bodies`) and particle-body
  attachments (:ref:`uipc-attachments`);
- Newton's damping of springs, attachments, tetrahedra, triangles and hinges,
  and the drag and lift of triangles (:ref:`uipc-damping`);
- rigid bodies with box, sphere, capsule, cylinder, cone, ellipsoid, mesh or
  convex mesh shapes, as affine bodies (:ref:`uipc-rigid-bodies`);
- static shapes as fixed triangle meshes, and height fields as Newton's
  collision triangles, two per cell of the grid;
- static planes: one of width and length 0, as
  :meth:`~newton.ModelBuilder.add_ground_plane` makes it, as a half space, and
  a finite one as a quad of its width and length, two triangles, so that what
  slides past its edge falls. The quad is two-sided: content that starts below
  it stays below it, where Newton's collision takes the side below a plane as
  inside it;
- contact between all of these, with friction, between the pairs that Newton's
  collision rules let collide (:ref:`uipc-contact`), and collision meshes whose
  surface moves along itself, such as a conveyor belt
  (:ref:`uipc-surface-velocity`);
- kinematic particles and bodies, which follow the poses of ``state_in``
  (:ref:`uipc-kinematic-bodies`);
- revolute, prismatic, fixed, ball, free, D6 (of any axes) and distance joints
  with drives, springs, damping, limits, armature, friction, effort and velocity
  limits and :attr:`~newton.Control.joint_f`, mimic joints and MuJoCo's fixed
  tendons (:ref:`uipc-joints`), and MuJoCo's CONNECT and WELD equality rows
  (:ref:`uipc-equality`);
- MuJoCo's spatial tendons, through sites, around spheres and cylinders and over
  pulleys (:ref:`uipc-spatial-tendons`);
- Newton's own tendons over anchors, pinholes and rollers, with capstan friction
  and dynamic rollers (:ref:`uipc-routed-tendons`);
- rods and cables: the stretch, shear, bend and twist of rod joints, with their
  damping and SolverVBD's Dahl hysteresis (:ref:`uipc-rods`);
- external forces: :attr:`~newton.State.particle_f`,
  :attr:`~newton.State.body_f` and :attr:`~newton.Control.joint_f`, each held
  constant over the step, as libuipc holds its external forces. A body wrench
  acts at the centre of mass;
- gravity per world: a particle or body falls with the
  :attr:`~newton.Model.gravity` of its world, a global one with the last entry;
- several worlds, each solved as it would be alone (:ref:`uipc-worlds`);
- as outputs: the status of every step (:ref:`uipc-status`), its contacts and
  their forces (:ref:`uipc-contact-output`), and the bodies' parent-joint
  wrenches and accelerations (:ref:`uipc-body-observables`).

It is an entry of Newton's coupled solvers (:ref:`uipc-coupling`). What it does
not simulate it refuses when it is built (:ref:`uipc-refused`), and
:ref:`uipc-not-read` lists the few inputs it takes without reading.

.. _uipc-soft-bodies:

Particles, soft bodies and springs
----------------------------------

A particle that is on no cloth triangle and no tetrahedron is a free particle:
a sphere of its :attr:`~newton.Model.particle_radius` in contact. A particle of
mass 0, or one that is not :attr:`~newton.ParticleFlags.ACTIVE`, is kinematic:
it follows ``state_in`` (:ref:`uipc-kinematic-bodies`). An inactive particle on
no cloth or tetrahedron collides with nothing, as in Newton.

A tetrahedron is libuipc's stable Neo-Hookean element. Its Lamé parameters are
``tet_materials[:, 0]`` (``k_mu``) and ``tet_materials[:, 1]`` (``k_lambda``).
libuipc's stable Neo-Hookean element takes ``mu`` and ``lambda + mu`` as its two
coefficients, whose linearization is Hooke's law with ``k_mu`` and ``k_lambda``.
``tet_materials[:, 2]`` (``k_damp``) damps the rate of the strain
(:ref:`uipc-damping`). Tetrahedra with both ``k_mu`` and ``k_lambda`` equal to 0
are kept as geometry only (contact surface and connected body, no elastic
element, matching SolverVBD); other invalid values (``k_mu < 0`` or
``k_lambda + k_mu <= 0``) raise :class:`ValueError`. Each connected group of
tetrahedra, like each connected cloth, is one body that collides with itself by
default (toggle globally with ``contact_mesh_self_collision`` or per part with
``uipc:contact_mesh_self_collision``); when self-collision is enabled, ``d_hat``
must stay below the spacing of its non-adjacent surface primitives at rest, as
the default does.

A spring is libuipc's Hookean spring, with Newton's energy
:math:`\tfrac{1}{2} k_e (l - L_0)^2` of ``spring_stiffness`` and
``spring_rest_length``. A spring of rest length 0 is libuipc's soft vertex
stitch, which has the same energy and a force along the vector between its two
particles. A spring adds no contact primitive: the particles it joins collide
as other particles do. A negative rest length or stiffness, and a spring of a
particle to itself, are refused. ``spring_damping`` damps it
(:ref:`uipc-damping`).

.. _uipc-cloth:

Cloth
~~~~~

By default (``cloth_strain_rate=None``), SolverUIPC uses libuipc-warp's isotropic
stable Neo-Hookean cloth membrane, matching :class:`~newton.solvers.SolverVBD`:

.. math::

    \Psi(F) = \frac{\mu}{2}(I_C - 2) + \frac{\lambda_{\mathrm{nh}}}{2}(J - \alpha)^2,
    \qquad \lambda_{\mathrm{nh}} = \lambda + \mu,
    \qquad \alpha = 1 + \frac{\mu}{\lambda_{\mathrm{nh}}},

integrated over each triangle's rest area with :math:`\mu` = ``tri_materials[:, 0]``
(``tri_ke``) and :math:`\lambda` = ``tri_materials[:, 1]`` (``tri_ka``), where
:math:`J = |f_0 \times f_1|` is the area ratio. The membrane is independent of
triangle orientation and thickness, linearizes to Hooke's law
:math:`\mu\,\varepsilon:\varepsilon + \tfrac{\lambda}{2}(\mathrm{tr}\,\varepsilon)^2`
with Poisson coupling :math:`\nu = \lambda / (\lambda + 2\mu)` at small strain,
and keeps a finite energy on collapsed triangles. Triangles with both ``tri_ke``
and ``tri_ka`` equal to 0 contribute no membrane elasticity.

Where strain limiting is desired, libuipc's Baraff-Witkin membrane

.. math::

    \Psi = K_a \phi(|F a|) + K_b \phi(|F b|) + K_g ((F a) \cdot (F b))^2,
    \qquad \phi(s) = (s - 1)^2 + \eta \max(s - 1, 0)^3,

with :math:`K_a = K_b = \mu + \lambda / 2` and :math:`K_g = \mu / 2`, can be
selected per triangle via the custom attribute ``uipc:cloth_strain_rate``
(:meth:`SolverUIPC.register_custom_attributes`, positive values enable
Baraff-Witkin with that :math:`\eta`), or for the whole model via
``Config(cloth_strain_rate=...)`` (0 for quadratic Baraff-Witkin, 100 for
libuipc's default). Note that the Baraff-Witkin membrane is anisotropic along
the world axes projected into each triangle's rest plane and has no Poisson
coupling.

Newton's hinge energy is :math:`\tfrac{1}{2} k_e L_0 (\theta - \bar\theta)^2`
with :math:`k_e` = ``edge_bending_properties[:, 0]``. Each interior bending row
``(o0, o1, v1, v2)`` is passed explicitly to libuipc-warp as the hinge stencil
``(o0, v1, v2, o1)`` with angular stiffness ``edge_ke`` and
:attr:`~newton.Model.edge_rest_angle` directly. Dihedral angles are evaluated
with ``atan2`` so a flat hinge reads 0 to rounding, non-manifold edges keep
every hinge authored on them, and non-orientable cloths (such as a Moebius
strip) are supported. The hinges take their rest lengths and areas from
``particle_q``. Particle masses are used as they are.

The triangle rest shapes come from :attr:`~newton.Model.tri_poses`, laid into
the plane of the triangle at :attr:`~newton.Model.particle_q`; where every
triangle's ``tri_poses`` is the float32 rounding of what Newton's builders
compute at ``particle_q``, the solver takes the rest shapes from ``particle_q``
in float64 so a cloth built at rest starts without membrane strain.

The solve holds copies of the materials and rest shapes of the tetrahedra,
triangles and hinges (``tet_materials``, ``tri_materials``,
``edge_bending_properties``, ``tet_poses``, ``tri_poses``, ``edge_rest_angle``),
the ``uipc`` custom attributes (``cloth_strain_rate``, ``contact_mesh_thickness``,
``contact_mesh_self_collision``) and :attr:`~newton.Model.particle_flags`.
Newton has no flag for a change of them, so
:meth:`~newton.solvers.SolverUIPC.notify_model_changed` compares them at every
notification, whatever its flags, and builds the solve again when one changed.

.. _uipc-activations:

Activations
~~~~~~~~~~~

:attr:`~newton.Control.tet_activations` and
:attr:`~newton.Control.tri_activations` contract or expand elements, as muscles
do; a step given no control reads the model's. Newton's other solvers take an
activation :math:`a` into an element's volume or area term: SolverXPBD's volume
constraint is :math:`J - 1 + a`, and SolverSemiImplicit's and
SolverFeatherstone's volume and area terms are
:math:`\tfrac{k_\lambda}{2}(J - \alpha + a)^2`; SolverVBD reads neither. In
each, the activation lowers the volume or area the element tends to by
:math:`a`: a free triangle of SolverSemiImplicit rests at :math:`1 - a` times
its rest area.

SolverUIPC gives the element that rest shape, with libuipc-warp's rest scales:
a tetrahedron takes its stable Neo-Hookean energy at :math:`F / s` with
:math:`s = (1 - a)^{1/3}`, a cloth triangle its membrane energy with
:math:`s = (1 - a)^{1/2}`, so that a free element rests without stress at
:math:`1 - a` times its rest volume or area (active strain). Where its
neighbours or its supports hold an element, the contraction it cannot make is a
strain, and the element carries the stress its material gives that strain. The
solver writes the scales from the step's control at every step, on the device,
so that a controller writes the activations between steps, also inside a
captured graph.

A free cube of tetrahedra with ``k_mu`` 2e4 Pa and ``k_lambda`` 2e5 Pa, every
tetrahedron activated by 0.1, rests at 0.9000 times its volume in SolverUIPC, at
0.89998 in SolverXPBD and at 0.8987 in SolverSemiImplicit, whose neo-Hookean
rest term keeps the free volume a little off :math:`1 - a`; a free strip of
cloth rests at 0.9 times its area in SolverUIPC and SolverSemiImplicit. A
cantilever of these tetrahedra whose upper half is activated by 0.05 bends its
tip up by 10.9 mm in SolverUIPC, and SolverSemiImplicit's rests within 2% of
that. A held element differs as the two elasticities do. Held at its rest shape, a
tetrahedron carries the stress :math:`(k_\lambda + 2 k_\mu / 3) a` in
SolverUIPC, its bulk modulus times the strain, and :math:`k_\lambda a` in
SolverSemiImplicit; a cloth triangle carries the tension
:math:`(k_\mu + k_\lambda) a`, its 2D bulk modulus times the strain, against
:math:`k_\lambda a` (:ref:`uipc-cloth`).

An activation of 1 or more would take the element's volume or area to 0 or
below, and is refused; so is an activation other than 0 of a triangle on a
tetrahedral body, which has no membrane in the solve. The model's activations
are checked when the solver is built, a control's in every step that is not
captured. A captured step cannot raise: the rest scale of an activation of 1 or
more is not finite, and the step fails with a non-finite bit of
:class:`~newton.solvers.SolverUIPC.StatusBits`.

.. _uipc-damping:

Damping
~~~~~~~

Newton's damping coefficients act as Newton's VBD solver defines them: each
resists the rate of change of one quantity. libuipc has no damping term; each
is a dissipation potential of libuipc-warp's ``uipc_warp.ext.damping``, which
the implicit step solves with its own estimate of the rate at the end of the
step, so damping adds no stability limit to the step.

.. list-table::
   :header-rows: 1

   * - Newton's input
     - resists the rate of
     - applies to
   * - ``spring_damping`` [N s/m]
     - a spring's length; for a spring of rest length 0, the vector between
       its particles
     - every spring
   * - ``attachment_particle_body_damping`` [N s/m]
     - the vector between the particle and its point on the body
     - an enabled attachment
   * - ``tet_materials[:, 2]`` (``k_damp``) [Pa s]
     - a tetrahedron's :math:`F^T F`, over its rest volume
     - ``k_mu`` or ``k_lambda`` above 0
   * - ``tri_materials[:, 2]`` (``tri_kd``) [Pa s m]
     - a cloth triangle's :math:`F^T F`, over its ``tri_areas``
     - ``tri_ke`` or ``tri_ka`` above 0
   * - ``edge_bending_properties[:, 1]`` (``edge_kd``) [N s]
     - a hinge's dihedral angle, times its ``edge_rest_length``
     - a hinge of positive stiffness and rest length

None of these quantities changes when the particles move as one rigid body, so
the damping exerts no net force or moment and does not slow a rigid rotation.
SolverUIPC differs from VBD in two places. VBD damps a spring of rest length 0
along its length, which has no direction where such a spring rests; SolverUIPC
damps the vector between its particles, the damper that pairs with that spring's
force. VBD ignores the damping of a hard attachment, which it holds exactly;
SolverUIPC holds a hard attachment by a penalty (:ref:`uipc-attachments`) and
damps the penalty's stretch.

Newton's builders give every cloth triangle ``tri_kd`` 10
(``ModelBuilder.default_tri_kd``), so every cloth is damped unless ``tri_kd`` is
set to 0. On a level cloth of 48 x 48 squares the damping of the triangles and
hinges makes a Newton iteration 29% slower, with the same iterations per step.

A kind of damping takes its terms when the solve is built, if one of its
coefficients is above 0 then. The coefficients are read on the device at every
step, so a captured step takes new values at its next replay.
:meth:`~newton.solvers.SolverUIPC.notify_model_changed` builds the solve again for
a changed spring, element or hinge damping, and for an attachment damping where
the solve has none. A negative or non-finite damping, and a damped hinge without
a positive ``edge_rest_length``, are refused. A step with damping terms solves a
larger system, so its rounding differs from that of a step without them, even
where every coefficient is 0.

Drag and lift, ``tri_materials[:, 3]`` (``tri_drag``) and ``[:, 4]``
(``tri_lift``), are SemiImplicit's: explicit forces of every triangle, computed
from the positions and velocities of ``state_in`` and applied to its particles
of nonzero mass as external accelerations of the step (libuipc-warp's
``uipc_warp.ext.damping.TriangleAerodynamics``). Being explicit, the drag is
stable while :math:`k_{drag} A |\bar v| \Delta t / m` stays below about 1. A
drag or lift that is not finite, or a negative drag, is refused.

.. _uipc-contact:

Contact
-------

Which pairs collide, and with which friction, is libuipc's contact table: every
vertex and half plane belongs to a contact element, and every pair of elements
has a friction coefficient and an on-off switch. Two shapes collide as
:attr:`~newton.Model.shape_contact_pairs` says: both collide with shapes, their
collision groups and worlds let them meet, and they are not a filter pair. The
contact elements follow the shapes' groups, worlds, flags and coefficients, and
the pairs of shapes that they let meet but that do not collide (the filter
pairs) are listed apart, as libuipc-warp's ``ContactExclusions`` with the shapes
as its parts, so that the tables over pairs of elements stay small however many
shapes are filtered. A pair array assigned to the model is taken as it is: its
pairs collide and the other pairs of shapes do not. Shapes of one body never
collide; a pair array that lists two of them, or two shapes of different worlds
that subscenes keep apart (:ref:`uipc-worlds`), is refused. Collide flags
(``shape_flags``), ``shape_collision_group``, collision filter pairs and custom
``shape_contact_pairs`` arrays changed while the solver runs take effect at the
next :meth:`~newton.solvers.SolverUIPC.notify_model_changed`, whatever its flags,
which builds the solve again; Newton lists the pairs when the model is
finalized, so the caller assigns ``shape_contact_pairs`` the pairs the change
gives, as Newton's explicit broad phase needs too, and the solver checks them
again. A particle collides with a shape that has
:attr:`~newton.ShapeFlags.COLLIDE_PARTICLES`. Two free particles, or a free
particle and a cloth or tetrahedron vertex, collide while the model has more
than one particle and a :attr:`~newton.Model.particle_grid`, as Newton's particle
solvers decide; setting the grid to ``None`` switches particle contact off.
Cloth and tetrahedra collide with themselves by default (configurable via
``contact_mesh_self_collision`` or ``uipc:contact_mesh_self_collision``) and
always with each other. A
shape that collides with nothing, such as one of collision group 0 (an MJCF
geom of ``contype`` and ``conaffinity`` 0) in a model without particles, is not
laid out as a contact surface at all; its volume still counts in its body's
(:ref:`uipc-rigid-bodies`).

The friction coefficient of a pair is the arithmetic mean of the two shapes'
:attr:`~newton.Model.shape_material_mu`, of :attr:`~newton.Model.soft_contact_mu`
and the shape's for a particle and a shape, as in Newton's semi-implicit,
Featherstone and XPBD solvers, :attr:`~newton.Model.particle_mu` for two free
particles, as in those solvers' particle contact, and
:attr:`~newton.Model.soft_contact_mu` for a pair with a vertex of cloth or
tetrahedra, as in the self-contact of :class:`~newton.solvers.SolverVBD` and
:class:`~newton.solvers.SolverStyle3D`. Friction is libuipc's lagged
friction: the normal force and the contact basis of a pair are taken at the
step's start, and the friction force is smoothed below the sliding speed
``contact_friction_epsilon``. Below that speed the friction force is viscous: it grows from
zero with the sliding speed :math:`v`, about as
:math:`2 \mu N v / \epsilon_v` at small speeds, with :math:`\epsilon_v` =
``contact_friction_epsilon`` and :math:`N` the normal force, and reaches :math:`\mu N` at
:math:`\epsilon_v`. Over a step this is a spring on the step's tangential
displacement of stiffness about :math:`2 \mu N / (\epsilon_v \Delta t)`. So a
body held by friction creeps at a speed below ``contact_friction_epsilon``:
under a load that is the share :math:`r` of its friction :math:`\mu N` (on a
slope of angle :math:`\theta`, :math:`r = \tan\theta / \mu`) it creeps at
:math:`v = \epsilon_v (1 - \sqrt{1 - r})`. A 0.2 m box of 8 kg with friction 0.5
creeps at 4.8 mm/s on a slope of 20 degrees and 7.4 mm/s at 25 degrees at the
default 0.01 m/s, and at 0.48 and 0.74 mm/s at 1e-3 m/s (steps solved to
1e-7 m/s; at the default tolerances, 0.4 ``contact_friction_epsilon``, 9 to 24%
slower). Where holding or standing matters, pass
``contact_friction_epsilon=1e-3``, which creeps ten times less and lowers the
default Newton tolerances with it (:ref:`uipc-tolerances`): of the scenes of
Newton's examples that offer SolverUIPC, that took 24 to 47% more Newton
iterations per step, and ``softbody_gift``, cloth straps tied around soft blocks
of 400 kg, had 38 of its 3000 steps end at the iteration limit without
converging. Newton's ``vbd_gripper_soft_grid`` example holds its grid for 12 s
at 0.01 m/s and at 1e-3 m/s alike.

A static friction coefficient above the kinetic one
(:attr:`~newton.Model.shape_material_mu_static`, combined as
``shape_material_mu`` is; a particle's is its ``soft_contact_mu`` or
``particle_mu``) is libuipc-warp's static and kinetic friction: below
:math:`\epsilon_v` the force follows the static coefficient :math:`\mu_s` as
above, and past it falls smoothly to the kinetic :math:`\mu` by
:math:`2 \epsilon_v`. A body creeps under a load below :math:`\mu_s N`, at the
speed above with :math:`\mu_s`, and slides at :math:`\mu N` past it: a 0.2 m box
with friction 0.4 and static friction 0.6 creeps on a slope of 0.5 and slides at
:math:`g (\sin\theta - 0.4 \cos\theta)` on one of 0.7. Where the force falls,
the step's energy is not convex along the slip, so a step from rest into
sliding can take more Newton iterations. ``contact_constitution="al-ipc"``
takes the kinetic coefficient alone, and a static coefficient above a kinetic
one of 0 is not read. Changes to ``shape_transform``, ``shape_scale``,
``shape_margin``, ``shape_material_mu`` or ``shape_material_mu_static``
(reported with ``SHAPE_PROPERTIES``), or to ``soft_contact_mu``,
``particle_mu``, ``particle_radius`` or ``particle_grid`` (with
``MODEL_PROPERTIES``), rebuild the solve on
:meth:`~newton.solvers.SolverUIPC.notify_model_changed`, so graphs captured
before must be captured again.

The contact thickness is the distance at which the barrier becomes infinite:

- a free particle is a sphere of its :attr:`~newton.Model.particle_radius`, so it
  rests its radius above a shape, and two free particles rest the sum of their
  radii apart;
- a shape's vertices take its :attr:`~newton.Model.shape_margin`, and an
  infinite plane's surface moves out by it, so that two shapes rest the sum of
  their margins apart;
- the vertices of cloth and tetrahedra take ``contact_mesh_thickness`` (default
  0), or ``contact_mesh_thickness="radius"`` to take each connected mesh's
  :attr:`~newton.Model.particle_radius` capped at a quarter of its shortest rest
  edge so non-adjacent faces do not overlap at rest; per-part overrides can be
  authored with ``uipc:contact_mesh_thickness``
  (:meth:`SolverUIPC.register_custom_attributes`). Self-contact on cloth and
  tetrahedral meshes is enabled by default and can be disabled globally via
  ``contact_mesh_self_collision=False`` or per part via
  ``uipc:contact_mesh_self_collision`` (trading self-intersection prevention for
  speed on garments, matching SolverVBD's default when disabled).

The contact stiffness, the barrier's :math:`\kappa`, is ``contact_kappa`` for a
pair whose ``d_hat`` is 1 cm, and :math:`\kappa\,(0.01\,\mathrm{m} / \hat d)^3`
for a pair of ``d_hat`` :math:`\hat d`, so that a load rests at one share of
``d_hat`` (:ref:`uipc-d-hat`). libuipc does not take a stiffness as given: it
clamps it
into a range it computes from the scene, here called libuipc's stiffness range,
:math:`[\kappa_{lo}, 100\,\kappa_{lo}]` with
:math:`\kappa_{lo} = c\,\bar m / \Delta t^2`, where :math:`\bar m` is the mean
mass of the vertices and :math:`c` a factor of the scene's diagonal and
``d_hat`` (libuipc-warp's
`options guide <https://github.com/OrangeEarth15/libuipc-warp/blob/v0.6.0/docs/options.md#contact-stiffness>`__
gives the formula). A scene that sets no contact model takes
:math:`\kappa_{lo}`, and a stiffness the user gives is clamped into the range.
``contact_kappa=None`` takes :math:`\kappa_{lo}` as libuipc does, with libuipc's
barrier, whose force the range scales by itself. It follows every step's ``dt``,
also in captured steps, and comes from the masses
when the solve is built: every particle, every vertex of the bodies (their
contact surfaces and anchors), and one vertex per infinite plane, each body's mass
counted once. Newton's static shapes have no mass and count with 0, as an obstacle does on
libuipc-warp's array path, where libuipc counts the mass of every body, fixed or
not. :meth:`~newton.solvers.SolverUIPC.contact_stiffness` gives the stiffness of a
step of any ``dt``, one value per world. With independent worlds every world takes the range of the
same world alone (:ref:`uipc-worlds`).

``contact_kappa=None`` is not libuipc's adaptive stiffness, which is a different
mechanism: in libuipc a contact model with a negative resistance asks for a
stiffness that starts at ``contact/adaptive/init_kappa`` and is recomputed in
every frame within the range. SolverUIPC does not offer it. Nor does it clamp a
given ``contact_kappa`` into the range, as libuipc and its pyuipc front end do:
the value is taken as given.

A face that presses on a triangulated surface is a patch of contact terms: every
pair of primitives within ``d_hat``, not only those that touch, and their sum is
not a function of the distance between the two solids. An edge that only splits
a flat face into triangles, such as the diagonal of a box's face, shows this
twice. A vertex of the other surface near the edge is held off the edge's line,
not off the face, by the edge's pairs and those of the far triangle, which push
the vertex away from the edge across the face with up to 0.39 of their normal
force; friction holds it there, and without friction a vertex that strikes such
an edge is sent sideways. And the edge pairs with edges of the other surface
that lie behind the point of contact. The tangent plane of such a pair holds
both edges, so its normal leans off the face's normal: as the two bodies close
and part along the face's normal the pair slides along its tangent plane, and
its friction, ``mu`` times its normal force, pushes nearly within the face.
Where the other surface's triangles are not mirror-symmetric about the edge,
these forces twist it about the face's normal. In Newton's
``test_box_convex_hull`` a 1 m box strikes a hull of a UV sphere of 32 by 32
triangles head on at 5 m/s, its face's diagonal over the hull's tip, and leaves
the hull turning at 4.2e-3 rad/s about the line of impact (the test allows
3e-3), where the exact contact of the face on the tip has neither torque nor
sideways force; with the face split along its other diagonal, at 1e-4 rad/s.
Steps ten times smaller leave 5.4e-3 rad/s. The twist needs the impact to bring
those edges, 4.9 mm and more behind the tip, within ``d_hat`` of the face: a
stiffer barrier stops the box further out, and at a ``contact_kappa`` of 1.5e9, which
libuipc takes for this scene, the hull turns at 2.9e-3 rad/s, on libuipc's CUDA
backend as here; at 1e10 the box stops 5.4 mm out and the hull does not turn. A
``d_hat`` of 3 mm removes the twist, but the tip then slides off the diagonal
and the hull leaves at 7.7e-3 m/s sideways. AL-IPC has neither: its constraints
hold each pair that touches at ``d_hat`` instead of adding a barrier per pair,
and the hull leaves straight.

.. _uipc-friction-relags:

Friction lagged again
~~~~~~~~~~~~~~~~~~~~~

libuipc's friction is lagged: a step takes each contact's friction pair, normal
force and basis at its start. A contact that starts within the step has no
friction in it, and while a contact unloads its friction takes the larger normal
force of the step's start. As :math:`\Delta t` shrinks this becomes Coulomb's
friction. ``contact_friction_relags=K`` takes the friction again at the end of a step
whose Newton loop converged, still measured from the step's start, and solves on,
at most K times, until one Newton iteration with the new friction converges
(IPC's lagged iterations): the step's friction then takes the step's own normal
forces. Every step with friction takes at least one more Newton iteration, and
more while its normal forces change within it.

Under implicit Euler the lag hardly matters: its damping absorbs within a step
or two what the lag gives a contact, and Newton's sliding boxes stop within
0.7% of :math:`v^2 / (2 \mu g)`. BDF2 hardly damps it: the friction of a box
that tips forward takes the larger normal force of the step's start, which tips
it further, and a 0.5 m box sliding at 2 m/s with friction 0.7 in steps of
1/1800 s rocks onto its front edge, lifts 1 cm and stops 11% short; in steps of
1/7200 s 0.24% short. With the friction lagged again it stops 0.09% long in
steps of both sizes, after one or two re-lags a step, for 28% more Newton
iterations while it slides. So under BDF2 ``contact_friction_relags`` is 4 by default,
and under implicit Euler 0, libuipc's friction, whose lag that integrator
damps; a step stops re-lagging at the first re-lag that converges at once. Contact
damping (:ref:`uipc-contact-damping`), lagged with friction, is taken again with
it. AL-IPC refuses a positive value: its friction takes the multipliers of the
frame start.

.. _uipc-contact-damping:

Contact damping
~~~~~~~~~~~~~~~

libuipc's contact has no damping: the barrier gives back the energy an impact
stores in it, and what an impact loses is the integrator's numerical damping.
Under implicit Euler at the usual step sizes that is nearly all of it; under
``integrator="bdf2"``, or with small steps, a body rebounds with most of its
impact speed. ``contact_damping`` adds a viscous force against the normal motion
of two surfaces in contact:

- ``None`` (the default): no damping, as in libuipc.
- A number :math:`c` [N s/m]: every pair in contact takes the force
  :math:`-c\, v_n \mathbf n`, :math:`v_n` the pair's velocity along its normal
  :math:`\mathbf n` over the step.
- ``"material"``: Newton's contact damping coefficients, combined as
  :class:`~newton.solvers.SolverVBD` combines them: the mean of the two shapes'
  :attr:`~newton.Model.shape_material_kd`, the mean of
  :attr:`~newton.Model.soft_contact_kd` and the shape's for a particle and a
  shape, and ``soft_contact_kd`` for two particles. It is not the default,
  because Newton's default ``kd`` is 100 N s/m on every shape, which libuipc's
  contact does not have.

The damping acts on the pairs in contact at the step's start, with their
normals and closest points taken there, as friction takes them: a pair that
comes into contact during a step is damped from the next step on. It acts while a
pair closes and while it opens, and is zero at rest, so a body settles where it
settles without it. It is the gradient of a dissipation potential that the
step's energy holds beside the barrier, so the step stays a minimization.

It lowers a rebound, the more the slower the impact. An impact over in one or
two steps keeps :math:`1 / (1 + c\, \Delta t / m)` of its rebound under implicit
Euler, :math:`m` being the mass behind the pair. So the rebound depends on the
impact speed: this is no coefficient of restitution, and
:attr:`~newton.Model.shape_material_restitution` stays unread. Every contact term
is damped, as Newton's solvers damp every contact point: a box resting on a
plane through its four corners is damped with :math:`4c`.

``"material"`` reads the coefficients when the solve is built, and
:meth:`~newton.solvers.SolverUIPC.notify_model_changed` with ``SHAPE_PROPERTIES``
or ``MODEL_PROPERTIES`` builds the solve again when they changed. A value other
than ``None``, ``"material"`` or a finite number not below 0 raises
:class:`ValueError`, and ``contact_constitution="al-ipc"`` refuses any value but
``None``. The damping's force is part of the friction rows of ``CONTACT_F``
(:ref:`uipc-contact-output`).

.. _uipc-surface-velocity:

Moving surfaces
~~~~~~~~~~~~~~~

A collision mesh with ``Mesh.enable_surface_velocity`` is a surface whose
material moves along it, such as a conveyor belt or a tank tread. The velocity
of the material at a vertex [m/s] is that vertex's entry of
``mesh.mesh.velocities``, the mesh's finalized Warp mesh, in the mesh's
coordinates; the caller may write it on the device before any step, also between
the replays of a captured graph. As Newton's collision pipeline does, the solver
scales it by the shape's scale and turns it into the world by the shape's pose
at the step's start, ``body_q * shape_transform``, so it turns with the body that
carries the mesh.

Friction then measures each contact's slip from where the material was a step
before: a box set on a static belt whose velocities are (1, 0, 0) slides at
:math:`\mu g` until it rides along at 1 m/s, and a tread on a body drives the
body. Only the part along a contact's tangent plane acts, as in Newton's other
solvers; to move a surface along its normal, move the mesh. The velocity enters
each contact through the closest point's weights, where Newton's contacts sample
it at their contact point; both interpolate it linearly over the triangles.
Coincident mesh vertices are welded into one vertex, which takes the velocity of
the vertex that the first triangle at that place uses.
``contact_constitution="al-ipc"`` refuses such a mesh.

.. _uipc-rigid-bodies:

Rigid bodies
------------

Each Newton body is a libuipc affine body: a body whose 12 degrees of freedom
are the translation :math:`p` and the matrix :math:`A` of an affine map, so that
a point of body-frame coordinates :math:`\bar x` sits at :math:`x = A \bar x + p`.
An orthogonality potential :math:`\kappa V \Delta t^2 \|A A^T - I\|_F^2`, with
:math:`V` the volume of the body's collision shapes, holds :math:`A` within a
small strain of a rotation: a near-rigid body, not an exactly rigid one. Its
collision shapes form its contact surface: a sphere its centre point and a
capsule its centre segment, each with its radius as contact thickness
(:ref:`uipc-rounded-shapes`), the other shapes triangulated, curved ones with
``body_shape_segments`` segments around, and a convex mesh
(:meth:`~newton.ModelBuilder.add_shape_convex_hull`) as the convex hull of its
vertices, as Newton's collision takes it, whatever triangles its source holds.
:math:`V` is the volume of its closed meshes, spheres and capsules.

The kinetic term uses libuipc's dyadic mass, built from
:attr:`~newton.Model.body_mass` :math:`m`, :attr:`~newton.Model.body_com`
:math:`c` and :attr:`~newton.Model.body_inertia` :math:`I`:
:math:`\sum m \bar x = m c` and
:math:`\sum m \bar x \bar x^T = \tfrac{1}{2}\mathrm{tr}(I)\,1 - I + m c c^T`, so
that the affine kinetic energy equals the rigid one for every rigid motion. That
second moment is positive definite where the largest principal moment of
:math:`I` is below the sum of the other two. An inertia past that triangle
inequality takes the correction :meth:`~newton.ModelBuilder.finalize` makes by
default (:attr:`~newton.ModelBuilder.balance_inertia`): every principal moment
raised by the difference and 1e-6 kg m², with a :class:`~newton.NewtonWarning`.
A dynamic body's inertia must be positive definite. Gravity is the exact gravity
force on the affine body. A force :math:`f` at the centre of mass is the
generalized force :math:`(f, f c^T)` on :math:`(p, A)`, and a torque
:math:`\tau` is :math:`(0, \tfrac{1}{2} [\tau]_\times A^{-T})`.

**The body stiffness.** The stiffness is ``body_stiffness`` at every step when it is
given. By default it is libuipc's 1e8 Pa, lowered per body and per step only for
a body that turns in the step, and only as far as that turn needs. The reason:
the first Newton update of a step moves a turning body along a straight line in
its 12 coordinates, which stretches it by about :math:`\theta^2 / 2` for a turn
:math:`\theta`. At libuipc's stiffness the line search cuts that update short
wherever the turn is large for the body, and at libuipc's tolerances (0.05 m/s
and 0.1 1/s with the semi-implicit exit, :ref:`uipc-tolerances`) the later
updates, held back by the stretch, pass the displacement test long before the
turn is done: a 1 m cube that a torque turns by 0.06 rad in a 0.1 s step reaches
31% of its angular velocity, and a 10 cm cube spinning at 0.6 rad/s keeps 33% of
it over six steps of 1/60 s. The default tolerances let the loop go on until the
turn is taken, in more iterations: the cube at 1e8 Pa reaches 99.7% of its
angular velocity in 10 Newton iterations, where the lowered stiffness below
takes all of it in 3. The rigid prediction (see "The rotation") does not change
this: it puts the step's aim on the rotations, but the updates still move along
straight lines.

The turn of a step is :math:`\theta = |\omega| \Delta t`, with :math:`\omega`
the body's angular velocity at the step's start plus :math:`\Delta t\, I^{-1}
\tau` of the torque :math:`\tau` of ``body_f`` and of the ``joint_f`` of its free
and ball joints. The stiffness is lowered to
:math:`I_\omega / (4 V \Delta t^2 \theta_b^2)` where that is below 1e8 Pa,
:math:`I_\omega` being the body's moment of inertia about the axis of
:math:`\omega` and :math:`\theta_b = 4 \theta`, at most 0.1 rad: the first update
then takes a turn of :math:`\theta_b` about that axis in full. A body at rest or
turning slowly keeps libuipc's stiffness, and so does a body of a structure that
joints or contact load: the lowest of five stacked 10 cm cubes is compressed by
6e-6 in steps of 1/60 s, as at 1e8 Pa, where a stiffness lowered for the step
compresses it by 4e-3, and a Y of capsules on rod joints keeps the shape it has
at 1e8 Pa (see :ref:`uipc-rods`). The torques of contact and of the joints'
penalties and drives are not known at the step's start: a body they set turning
takes the stiffness of its turn from the next step on. A thin body turning about
its long axis takes its small moment about that axis, and keeps its spin: a
1 x 0.02 x 0.02 m bar spinning at 20 rad/s about its length keeps all of it, to
1e-5, over 60 steps of 1/60 s, in 7 Newton iterations per step (99% at libuipc's
tolerances), where at 1e8 Pa it keeps none at libuipc's tolerances and 98.7% at
the default ones, in 117 iterations per step.

A segment of a rod is lowered no further than leaves it much stiffer than its
rod joints (:ref:`uipc-rods`).

At libuipc's tolerances the Newton loop leaves about
:math:`\theta^4 / \theta_b^2` of the angular velocity per step,
:math:`\theta^2 / 16` below a turn of 25 mrad per step: a sixteenth of the
:math:`\theta^2` that libuipc's straight-line step loses; at the default
tolerances it takes the whole turn (see "The rotation").
While a body turns it is softer, by the square of its angular velocity: its
strain under load grows. Pass ``body_stiffness=1e8`` for libuipc's stiffness at
every step.

**The rotation.** In libuipc's step a turning body
moves along a straight line in its 12 coordinates within the step, and the
orthogonality potential pulls it back onto the rotations. Under implicit Euler a
free spin at :math:`\omega` then keeps :math:`\operatorname{atan2}(\sin t, 2 - \cos t)`
of a turn :math:`t = \omega \Delta t` per step: it loses about :math:`t^2` of its
angular velocity per step, 1e-4 at 1 rad/s and :math:`\Delta t` = 0.01 s, and a
body tumbling about no principal axis loses angular momentum and energy alike.
The loss belongs to the integrator, not to the bodies, and Newton's rigid-body
solvers and tests expect a free body to keep its spin. So the solver predicts
every free body as a rigid body (libuipc-warp's ``affine_rotation="rigid"``). Under implicit Euler the prediction is
the flight of a rigid body, which keeps its angular momentum :math:`L` about
the centre of mass and turns at the implicit midpoint of the free rigid body;
after the step its velocity carries that momentum plus the angular impulse of
the step's contact and joint forces. A free body then keeps its angular momentum and kinetic energy, a
spin about a principal axis is the exact motion, and a torque spins a body up by
:math:`\tau / I` per second. At libuipc's tolerances the Newton loop leaves a
little of each turn: a 20 cm cube at 2.24 rad/s keeps 0.994 of its spin over 200
steps of 0.01 s, at the default tolerances all of it to 1e-6, against 0.91 in
libuipc's step at either tolerance. A pendulum on a hinge away from
its centre of mass keeps implicit Euler's damping of its swing, which in the
bodies' coordinates is that of a point on a rigid rod: besides the damping that
implicit Euler in the joint's angle has, each step bends the velocity back onto
the circle and loses about :math:`(\omega \Delta t)^2` of it. Newton's
energy-conservation pendulum (1 m, released at 1 rad) loses 0.789% of its energy
in 2 s of steps of 3e-4 s, where implicit Euler in its angle loses 0.437%; the
loss is in proportion to the step; under BDF2 the energy stays within 0.005%.
Fixed, kinematic and massless bodies keep libuipc's prediction.

Under ``integrator="bdf2"`` libuipc's step extrapolates the last two steps
along straight lines: a free spin loses about :math:`t^3` per step once the
history holds the turn, and more in the steps that start a history, 1.25e-4 of a
spin of 1 rad/s in its first 8 steps of 0.01 s. The rigid prediction under BDF2
is BDF2 of the angular momentum, :math:`\tilde L = \tfrac{4}{3} L_n -
\tfrac{1}{3} L_{n-1}` plus :math:`\tfrac{2}{3} \Delta t` times the torque,
and BDF2 of the rotation in the exponential coordinates about the body's
rotation: the step's turn :math:`e` solves
:math:`e = d / 3 + \tfrac{2}{3} \Delta t\, J_l(e)^{-1} \omega(e)`, where
:math:`d` is the last step's turn, :math:`\omega(e)` the angular velocity of
:math:`\tilde L` after the turn and :math:`J_l` the left Jacobian of the
rotation group. The implicit Euler step that starts a history takes the flight.
A free body then keeps its angular momentum, a spin about a principal axis is
the exact motion, a constant torque spins a body up by exactly
:math:`\tau / I` per second, and a body tumbling about no principal axis keeps
its energy to second order in :math:`\Delta t`: BDF2 damps the error of its
turn, 8e-4 of the energy of a 0.3 x 0.2 x 0.1 m box tumbling at 5 rad/s over 6 s
at 1/60 s, where libuipc's BDF2 loses 3%. The turn converges at second order to
the rigid body's motion. libuipc's step, which a comparison with libuipc's
trajectories needs, is libuipc-warp's own (its pyuipc front end), not an option
of the solver.

**The output.** After each step the solver writes ``body_q`` and ``body_qd``.
:math:`A` is projected onto its nearest rotation :math:`R` by the polar
decomposition :math:`A = R S`, since a quaternion holds only a rotation; the
residual stretch :math:`S - 1` is of the order of the orthogonality strain. Of
the two quaternions of :math:`R`, :math:`q` and :math:`-q`, the solver writes
the one nearer to the body's quaternion in ``state_in``
(:math:`q \cdot q_{in} \ge 0`), so that the quaternion moves on continuously
from step to step, as the ones Newton's other solvers integrate do, also inside
a captured graph and from a state written between steps.
:func:`newton.eval_ik` reads a revolute joint's angle from that sign, in
:math:`[-2\pi, 2\pi]`, and so reads the angle of a turning body without a jump
until it passes :math:`\pm 2\pi`. The
body origin is placed so that the centre of mass stays where the affine map puts
it, :math:`A c + p`, and the linear velocity is that point's,
:math:`\dot p + \dot A c`. The angular velocity is the one that carries the
body's angular momentum, :math:`(R I R^T)^{-1} L`, where libuipc's step would
take the axial vector of the skew part of :math:`\dot A A^{-1}`, which also
counts the spin of the body's strain.

.. _uipc-rounded-shapes:

Spheres and capsules
~~~~~~~~~~~~~~~~~~~~

A capsule is the set of points within its radius of a segment, and a sphere the
set of points within its radius of its centre. By default
(``body_rounded_shapes="exact"``) the solver gives contact exactly these shapes: a
capsule is one contact edge, from :math:`(0, 0, -h)` to :math:`(0, 0, h)` in
its shape frame for its half height :math:`h`, and a sphere one contact point at
its centre, and their vertices carry the radius, besides the shape's margin, as
their contact thickness. The barrier then acts on the distance of the two
segments or points less the radii, which is the distance of the two surfaces,
as libuipc takes the thickness of its rods and particles. The shape's frame on
its body (``shape_transform``) places the segment, and the body's volume is the
shape's. A capsule adds two contact vertices to the solve and a sphere one,
where a triangulated capsule of 24 segments adds several hundred, so a chain of
capsules in contact with itself, such as a cable of
:meth:`~newton.ModelBuilder.add_rod`, has a few contact candidates per segment
rather than hundreds of thousands.

A turn of a sphere about its centre, or of a capsule about its axis, moves
neither the centre nor the segment's ends. So that the Newton loop's
displacement test (``newton_velocity_tolerance``, :ref:`uipc-tolerances`) still sees
it, as it sees the vertices of a triangulated surface move, each sphere and
capsule also gives its body the points of its surface at the ends of its axes
(six for a sphere; for a capsule its two tips and four points around each end
of its segment) as libuipc-warp's anchors: points that move with the body, take
no part in contact and count in that test.

The ends of a capsule's segment and a sphere's centre are codimensional points,
as libuipc takes the vertices of a rod: besides the edge-edge pairs of two
capsules they make point-edge and point-point pairs. Two parallel capsules need
them: libuipc multiplies the edge-edge barrier by a mollifier that goes to 0 as
two edges become parallel, and the point-edge pairs of the segments' ends hold
them apart. Against a mesh a capsule's ends meet triangles and its segment meets
the mesh's edges, and against a plane its ends meet the plane, which together
give the exact distance of a segment to a convex face.

Friction acts at the surface, where the two shapes touch: it measures the slip
of the point of the body that touches the other side at the start of the step,
the closest point of the centre or segment moved by the radius toward the other
side, and applies its force there (libuipc-warp's friction of affine-body
primitives with a contact thickness), so that the force turns the body as a
rigid body's contact force does. A ball on a slope rolls without slipping where
friction can hold its contact point (:math:`\mu \cos\theta \ge \frac{2}{7}
\sin\theta`) and slides while it spins up where it cannot; a ball thrown along
the ground settles into rolling at 5/7 of its speed; a capsule rolls about its
axis; a sphere or capsule wheel on a driven revolute joint drives its body; a
cable twisted on the ground rolls off sideways. A ball of radius 0.05 m on a
slope of 20 degrees with friction 0.5 rolls 0.305 m down in 0.5 s, as a
ball rolling without slipping does in implicit Euler's steps of 0.01 s
(0.306 m). The force of such a friction term in ``CONTACT_F`` acts at that point,
and its torque about the body's centre of mass is taken there
(:ref:`uipc-contact-output`). ``body_rounded_shapes="mesh"`` triangulates spheres and
capsules with ``body_shape_segments`` segments around, as the other curved shapes,
whose friction acts at their surface vertices: the triangulated ball rolls
0.292 m, a little less, its facets knocking on the slope. A triangulated
surface lies inside the exact shape, by up to :math:`r (1 - \cos(\pi / n))`
for :math:`n` segments, 0.86% of the radius at 24.

.. _uipc-joints:

Joints
------

Revolute, prismatic and D6 joints are libuipc-warp's D6 joints between the
affine bodies of parent and child (:ref:`uipc-d6-joints`): a revolute joint the
D6 joint of its one angular axis, a prismatic joint that of its one linear axis,
at the joint frames ``joint_X_p`` and ``joint_X_c``, with Newton's coordinates
and the terms of every degree of freedom. Fixed and ball joints, and a D6 joint
of no axis, are libuipc's fixed and spherical joints: a fixed joint holds the
anchors and the rotation, a ball joint the anchors. A parent of -1 is a fixed
body without mass at the world's origin. The zero of a joint's coordinate, and
the rotation a joint holds, are where the joint frames coincide, as in Newton,
whatever the bodies' poses when the solver is built: :func:`newton.eval_fk` and
:meth:`~newton.ModelBuilder.collapse_fixed_joints` put a fixed joint's child
where its frames coincide, and Featherstone, MuJoCo, XPBD, SemiImplicit and
Kamino pull it there.
SolverVBD instead takes ``model.body_q`` as its joints' rest pose and asks for
bodies that match their joints; in a model whose bodies do not, SolverUIPC's
joints pull the frames together in the first steps.

**Joints are penalties.** A joint holds what it locks with the energy
:math:`\tfrac{K}{2}|C|^2` of its violation :math:`C`, a term of the step's
incremental potential, not a hard constraint. :math:`K` is
``joint_strength_ratio`` (default 100, libuipc's) times the mass of the bodies
the joint joins that move; the world and kinematic bodies count 0
(libuipc-warp's rule; libuipc counts every body's mass). Against a translation
of the child a joint is a spring of :math:`K/\Delta t^2` [N/m]: a load that
would move the child by :math:`\delta` in one step stretches the joint by about
:math:`\delta / \gamma`, :math:`\gamma` = ``joint_strength_ratio``, so
gravity at 1/60 s stretches a joint that holds one body by 2.7e-5 m. A larger
ratio holds the joints closer and makes the linear system stiffer. Making the
joints hard would take a formulation that changes how the Newton loop
converges, so the solver keeps the penalty, as Newton's Featherstone and MuJoCo
solvers keep their limits soft.

**A joint that looks soft is a body that strains.** ``body_q`` is the rigid pose
of the polar decomposition of an affine body, so the distance of a joint's two
anchors in ``body_q`` is the joint's own stretch plus the body's elastic strain
times its lever. That strain is the larger part: in Newton's cartpole the
anchors of a joint are 9.0e-6 m apart on average at the default stiffness, of
which the joint's own stretch is 2.5e-7 m, and 3.4e-7 m apart at
``body_stiffness=1e10``. Stiffer joints in ``body_q`` take stiffer bodies,
``body_stiffness`` (:ref:`uipc-rigid-bodies`): a pendulum at rest whose joint carries
94.34% of its weight in the first step of 5 ms at the default stiffness carries
98.96% at ``body_stiffness=1e10``, at the cost of a stiffer linear system and more
Newton iterations. ``joint_strength_ratio`` moves the joint's own part only.

**Drives, springs and damping.** The drive, passive spring and damping of a
degree of freedom,
:math:`\tau = k_e (q^* - q) + k_d (\dot q^* - \dot q) - k_s (q - q_r) - c \dot q`
(``joint_target_ke``, ``joint_target_kd``, ``joint_stiffness``,
``joint_rest_q``, ``joint_damping``, with the targets
:attr:`~newton.Control.joint_target_q` and ``joint_target_qd``), are exact for
the step's integrator: taken at the end of the step with
:math:`\dot q = (q - q_n)/\Delta t` (BDF2:
:math:`(3 q - 4 q_n + q_{n-1}) / (2 \Delta t)`), the force is minus the gradient
of a potential of the coordinate, which libuipc-warp's D6 joints take in
Newton's units and multiply by :math:`\Delta t^2` on the device. A drive
therefore rests :math:`F / k_e` from its target under a load :math:`F`, at every
step. The gains act whatever ``joint_target_mode`` says, as in Newton's other
maximal-coordinate solvers.

**Armature.** A degree of freedom's ``joint_armature`` :math:`a`, which
Featherstone and MuJoCo add to the joint's inertia, is the kinetic term of its
coordinate, :math:`\tfrac{a}{2 \Delta t^2} (q - \tilde q)^2` with
:math:`\tilde q = q_n + \Delta t \dot q_n`, :math:`\dot q_n` being the rate
the bodies' twists give at the step's start (under BDF2, 9/4 of it with BDF2's
prediction). A free joint's translation takes it the same way, its rotation as
a ball joint's (:ref:`uipc-ball`). An armature more than 1e6 times the inertia
of the joint's child about the axis is refused (:ref:`uipc-refused-joints`).

**Effort limits.** A ``joint_effort_limit`` :math:`L` below Newton's default
1e6 bounds the force of the gains as decided at the start of every step: where
:math:`|k_e (q^* - q_n) + k_d (\dot q^* - \dot q_n)| > L`, the step takes the
constant force :math:`\pm L` in place of the gains, and the passive spring and
damping remain. The bound holds at the start of every step, where MuJoCo clamps
its actuators' force. A step that starts below the bound and ends above it, or
the reverse, takes it one step late. For a hinge driven through a step change
of its target, the motion then differs from that of a force clamped at the end
of every step by 1.6e-4 of its size at steps of 10 ms, and by 4e-6 at 1 ms. A
bound inside the step would need a drive potential of another form; at the step
sizes of robot models the late bound costs little. Leave ``joint_effort_limit``
at Newton's default for a drive without a bound.

**Limits.** A limit is Newton's linear spring outside
``[joint_limit_lower, joint_limit_upper]``: past a bound by :math:`\delta` it
pushes back with :math:`k_l \delta`, :math:`k_l` = ``joint_limit_ke``, so that a
load :math:`F` rests :math:`F / k_l` past the limit at every step, as in
Featherstone and SemiImplicit (with :math:`k_l` = 1e4, 10 mm at 100 N and 0.1 mm
at 1 N). A ``joint_limit_ke`` of 0 holds nothing, and a bound at Newton's
``MAXVAL`` (1e10) is no bound. A joint whose coordinate is past one of its
limits at the start of a step takes Featherstone's and SemiImplicit's damping
:math:`-k_{ld} \dot q`, :math:`k_{ld}` = ``joint_limit_kd``, exact for the
integrator, decided at the step's start, as those solvers decide it, whatever
the limit's stiffness (a limit of stiffness 0 and Newton's default
``joint_limit_kd`` of 10 damps the coordinate past its bound). A joint
that reaches its limit within a step is damped from the next step on. A drive
whose target lies past a limit pulls toward the bound instead: its target is
clamped into ``[joint_limit_lower, joint_limit_upper]`` where the limit has a
stiffness, as SolverVBD clamps it, so that a drive never holds a joint past
its limit (a slider driven by 5000 N/m toward 0.5 m past a limit of 1e5 N/m
at 0.05 m would otherwise rest 21 mm past it). Featherstone and SemiImplicit
switch the drive off past a limit instead, which in an implicit step would
switch it on and off from step to step at the bound; MuJoCo keeps it on
against a stiff limit constraint. With ``joint_limit_kd`` 0 a body that falls
onto a limit bounces.

**Velocity limits.** A ``joint_velocity_limit`` :math:`v` below Newton's default
1e6 bounds the speed of its degree of freedom at the end of every step: nothing
acts while the coordinate's rate is within :math:`[-v, v]`, and outside it a
quadratic of the rate's excess with the joint's penalty :math:`K`, as the joint
holds what it locks. A force :math:`f` that pushes a coordinate on past the
bound holds its rate above :math:`v` by :math:`f \Delta t / K` (a hinge of 8 kg
pushed by 40 N m at steps of 10 ms: 5e-4 rad/s). The rate is the step's, from the
coordinate at the step's start (BDF2: its own estimate), so the bound is
implicit, a dissipation like the damping, and acts on every joint type that has
coordinates: revolute, prismatic, D6 and universal joints on each coordinate,
ball joints and a free joint's rotation on the angular velocity about each axis
of the parent's joint frame, a free joint's translation on each coordinate.
SolverSteel bounds the speed with constraint rows when it is asked to
(``enable_joint_velocity_limits``); Featherstone, MuJoCo and SemiImplicit do not
read the limit. Newton's URDF importer writes every ``<limit velocity>`` into it,
so URDF robots move within their joints' speeds. With
``joint_velocity_limits=False`` it is not read.

The bound needs converged steps. Nothing acts where the Newton loop starts (the
coordinate's rate there is 0), so the loop's first update goes past the bound,
and the line search backs the coordinate into it: a hinge of 4 kg pushed past its
limit of 1 rad/s by 0.5 N m at steps of 10 ms held 1.00001 rad/s with 8 Newton
iterations per step, where it took 2 below the limit. The defaults solve every
step to its tolerance, and so does AL-IPC, which held the hinge at 1.00001 rad/s
with 13 iterations per step (6 below the limit). libuipc's semi-implicit exit
(``newton_semi_implicit=True``), which takes the update after ``newton_semi_implicit_k_min``
iterations whole, ended every other step before the bound: the hinge turned at
1.0001 and 1.087 rad/s in turn.

**joint_f.** :attr:`~newton.Control.joint_f` of a revolute, prismatic or D6
joint is a generalized force on each of its coordinates (a torque about a
hinge's axis, a force along a slider's), between the two bodies; of a ball
joint a torque in the parent's joint frame on the child, the parent taking the
reaction; of a free joint a wrench at the child's centre of mass in the world
frame, the parent, if it is a body, taking the reaction.

**joint_act.** :attr:`~newton.Control.joint_act` is the feedforward input of
Newton's actuators (``newton.actuators``): an actuator's ``step`` adds it, with
the actuator's own control law, into ``joint_f``, which the solver reads. Like
every Newton solver, SolverUIPC reads ``joint_f`` and not ``joint_act``, so the
feedforward acts once, through the actuator; ``joint_act`` without an actuator
moves nothing, as in Featherstone and MuJoCo.

**What a step reads.** ``joint_enabled``, the gains, targets, springs, damping,
limits, armature, effort limits, velocity limits (with
``joint_velocity_limits=True``, the default) and forces are read on the device
at every step: a captured step takes new values at its next replay. A change of
the joints' types, bodies, frames or axes builds the solve again
(``notify_model_changed`` with ``JOINT_PROPERTIES``).

**joint_q and joint_qd.** After every step they hold the coordinates
:func:`newton.eval_ik` computes from the bodies' state, with one exception: the
angles of revolute and D6 joints go on past :math:`\pi`, as in Newton's
generalized-coordinate solvers (:ref:`uipc-d6-joints`). A joint's angle continues
from the step before; where ``state_in.joint_q`` is not what the solver wrote, it picks the
turn of the bodies' angle. :func:`newton.eval_ik` reads a revolute joint's
angle up to whole multiples of :math:`4\pi` (**The output** in
:ref:`uipc-rigid-bodies`), as it reads the bodies of SolverFeatherstone, whose
``joint_q`` also goes on past :math:`\pi`. A caller that writes :func:`newton.eval_ik`'s reading into
``joint_q`` between steps therefore leaves the motion as it is while every
angle stays within :math:`\pm 2\pi`. An angle written a turn away from the
solver's, for the same pose, is taken as it is: the drive and the limits then
act on that turn, as they do when the same value is written into the
``joint_q`` of SolverMuJoCo or SolverFeatherstone, whose state it is.

**Less than half a turn per step.** The bodies' poses give a revolute joint's
angle only up to whole turns. The joints take, at the end of every step, the
turn nearest to the angle at the step's start, and within the step their drive
and limits measure the angle the same way. A step that turns a joint by more than
:math:`\pi` therefore leaves it on another turn, from which its drive aims a
whole turn away, as if a caller had written that turn into ``joint_q``.
SolverMuJoCo and SolverFeatherstone integrate the coordinate itself and have no
such bound. Choose the step so that no joint turns by :math:`\pi` in one step.
In Newton's robot_ur10 example the last wrist link, 4.4e-4 kg m\ :sup:`2` about
its axis, is accelerated at 7.6e5 rad/s\ :sup:`2` by a drive at its effort
limit of 336 N m in the worlds whose targets start far from the joints. It turns
by up to 3.0 rad in a step of 2 ms, and SolverUIPC's wrists end up as much as a
turn from SolverMuJoCo's. In a step of 0.2 ms it turns by at most 0.03 rad, and
after 0.5 s SolverUIPC agrees with SolverMuJoCo at 0.02 ms within 0.024 rad.

A prismatic joint's coordinate, which the drive, the limits and ``joint_q``
take, is the offset of the joint frames' origins along the joint's axis in the
parent's joint frame, whatever the bodies' strain, so a drive far from the
joint's zero is implicit Euler's too; directions are measured with the rotations
of the bodies' polar decompositions, so a body's stretch and shear move no
coordinate (:ref:`uipc-d6-joints`).

**Loop joints.** Newton's MJCF and USD importers turn a CONNECT or WELD equality
into a BALL or FIXED joint outside the articulations, a loop joint, and keep the
equality row, linked to the joint (``model.mujoco.equality_constraint_target_kind``
and ``equality_constraint_target``). SolverUIPC simulates the loop joint as any
other joint and takes the row as held by it, by SolverSteel's rule: a CONNECT
row linked to a BALL joint, or a WELD row linked to a FIXED joint (to a BALL
joint when its ``torquescale`` is 0), that is in no articulation and joins the
row's two bodies, or its body and the world. A row's
``equality_constraint_enabled`` does not switch its loop joint;
``joint_enabled`` does. A CONNECT or WELD row linked to no joint is held by a
joint of its own (:ref:`uipc-equality`), and a row linked to a joint that does
not hold it is refused.

.. _uipc-equality:

MuJoCo's equality rows
~~~~~~~~~~~~~~~~~~~~~~

A CONNECT or WELD row of ``model.mujoco`` linked to no joint, as
``newton.solvers.mujoco.add_equality_connect`` and ``add_equality_weld`` and the
importers with ``convert_mjc_equality_constraints=False`` make it, is one of
libuipc's joints between the row's ``body1`` and ``body2``, either of which may
be the world (-1), with the meaning SolverMuJoCo gives its fields:

- A CONNECT row holds the point ``equality_constraint_anchor`` of ``body1``, in
  its frame, on the point of ``body2`` that coincides with it at the reference
  pose: libuipc's spherical joint between the two points. The reference pose is
  SolverMuJoCo's: forward kinematics with the coordinates of revolute, prismatic
  and D6 joints at 0, ball joints at the identity, and free and distance joints
  at the model's ``joint_q``.
- A WELD row holds the point ``relpose.p`` of ``body1`` on the point ``anchor``
  of ``body2``, and ``body2`` turned by ``relpose.q`` from ``body1``: libuipc's
  fixed joint between the two points, at the rotations where ``body2`` turns by
  ``relpose.q`` from ``body1``. A ``relpose`` quaternion of zeros, MuJoCo's
  default, which ``add_equality_weld`` writes when it is given no ``relpose``,
  takes the relative pose of the reference pose. A WELD row of ``torquescale``
  0 holds the point alone, a spherical joint, as the importers turn such a weld
  into a ball joint.

The penalties are the loop joints': ``joint_strength_ratio`` times the mass of
the dynamic bodies the row joins, updated with the masses. Like a joint, a row
gives under a load: a box of 0.5 kg hung from the world by a CONNECT row at
:math:`\Delta t` = 0.01 s sags by :math:`g \Delta t^2 / 100` = 1e-5 m.
MuJoCo's ``eq_solref`` and ``eq_solimp`` are not read, nor the value of
``torquescale`` other than 0: MuJoCo weighs a weld's rotation residual by it,
libuipc's fixed joint holds the rotation with its own penalty.

``equality_constraint_enabled`` is read at every step, on the device: a
disabled row has no stiffness, and writing the array switches the row from the
next step on, also inside a captured graph, without a notification. A new type,
body, anchor, ``relpose``, ``torquescale`` or link of a row, reported with
:meth:`~newton.solvers.SolverUIPC.notify_model_changed` and
``CONSTRAINT_PROPERTIES``, builds the solve again.

The JOINT rows that repeat a linear mimic relation are held by it
(:ref:`uipc-joint-terms`). Every other enabled row is refused, when the solver is
built and when :meth:`~newton.solvers.SolverUIPC.notify_model_changed` reports
``CONSTRAINT_PROPERTIES``: a row linked to a joint that does not hold it, a
JOINT row of higher order or of other coefficients, a TENDON row, and a row
whose sides are not two bodies of the model.

.. _uipc-ball:

Ball joints
~~~~~~~~~~~

A ball joint holds its anchors and lets the bodies turn freely about them. Its
drives, springs, damping, armature, friction, limits and velocity limits are
libuipc-warp's ball terms (``uipc_warp.ext.ball``), since libuipc has none. They
act per degree of freedom, an axis of the parent's joint frame, on the joint's
rotation: the rotation of the child's joint frame in the parent's, which
``joint_q`` holds as a quaternion, measured with the rotations of the bodies'
affine maps (their polar decompositions), so that a body's stretch and shear do
not turn the joint. A free joint's rotation takes the same terms from its
degrees of freedom 3 to 5 and its quaternion.

- The drive pulls the rotation vector of the joint's rotation toward that of
  :attr:`~newton.Control.joint_target_q` (the four entries at the joint's
  coordinates, a quaternion, converted as SolverMuJoCo converts it, to at most a
  half turn) with ``joint_target_ke``, and the joint's angular velocity toward
  ``joint_target_qd`` (in the parent's joint frame) with ``joint_target_kd``.
- ``joint_stiffness`` pulls the rotation from ``joint_rest_q``, a quaternion,
  back to zero, per axis of the child's joint frame.
- ``joint_damping`` damps the joint's angular velocity, and ``joint_armature``
  adds an inertia to its rotation.
- ``joint_friction`` bounds a dry friction torque about each axis, the smoothed
  friction of :ref:`uipc-joint-terms`.
- ``joint_effort_limit`` below 1e6 bounds the drive's torque about each axis,
  decided at the start of every step as for a revolute joint.
- The limits ``joint_limit_lower`` and ``joint_limit_upper`` bound each component
  of the rotation vector of the joint's rotation, as SolverKamino bounds a
  spherical joint's: Newton's linear limit of ``joint_limit_ke``, with
  ``joint_limit_kd`` past it (:ref:`uipc-joints`). ``add_joint_ball`` takes no
  limits and Featherstone and MuJoCo read none; the model's arrays give them.
- ``joint_velocity_limit`` bounds the joint's angular velocity about each axis
  (:ref:`uipc-joints`).

Each is a term of the step's energy, so the step is implicit in all of them. The
degrees of freedom are the axes of the parent's joint frame, as in ``joint_qd``;
MuJoCo's per-axis actuators act about the child body's axes instead. With equal
gains on the three axes, which ``add_joint_ball`` writes, that changes nothing:
the drive is MuJoCo's ball actuators' to first order in the rotation (MuJoCo's
torque is not the gradient of an energy), and the spring and damping are
MuJoCo's and Featherstone's. With unequal gains it does, where ``joint_X_c``
turns the child body's axes away from the joint frame's; such a drive differs
from MuJoCo's. ``joint_target_mode`` is not read: the gains act, as for revolute
joints. The rates the damping, the drive's velocity gain, the friction and the
velocity limit resist count the move of a kinematic body that the caller wrote
since the step before, as a joint's own motion.

The rotation vector flips where the rotation crosses a half turn from the
identity (the drive) or from the rest (the spring), as MuJoCo's does; the line
search shortens an update that would cross it. A ball joint whose terms are all
0 gets none, and one given a term after the solver was built gets its terms when
:meth:`~newton.solvers.SolverUIPC.notify_model_changed` reports
``JOINT_DOF_PROPERTIES``, which builds the solve again.

**A driven free body.** A free joint with terms on its rotation takes them as a
ball joint's, and one with terms on its translation the terms of a D6 joint's
linear coordinates along x, y and z of its parent's joint frame, ``joint_q``
0 to 2 (:ref:`uipc-d6-joints`): drives toward ``joint_target_q`` (a position and
a quaternion), springs, damping, armature, friction, limits and velocity limits.
The linear terms act on the offset of the child's joint frame, whose rate is the
velocity of the child's joint frame's origin; ``joint_qd`` 0 to 2 is the velocity
of its centre of mass, the same where the two coincide. Featherstone, MuJoCo and
SemiImplicit do not read a free joint's drives (MuJoCo warns), and SolverKamino
reads its limits only.

.. _uipc-d6-joints:

D6 joints
~~~~~~~~~

libuipc's joints free no axis, one rotation, one translation or every rotation
about a point. Every D6 joint of an axis, of up to three linear and three angular
axes, is libuipc-warp's D6 joint (``uipc_warp.ext.joints.D6Joints``), and so are
revolute and prismatic joints, D6 joints of one axis (:ref:`uipc-joints`): a
slider that keeps its rotation (three linear axes, as the RJ45 plug of
``contacts_rj45_plug`` moves), a planar, a cylindrical or a universal joint, a
gimbal of three angular axes, a joint of all six. A D6 joint of no axis is
libuipc's fixed joint.

**The coordinates are Newton's.** The child's joint frame moves relative to the
parent's by :math:`\sum_i q_i l_i` along the linear axes and turns by
:math:`R(a_0, q) R(a_1, q') R(a_2, q'')` about the angular axes, intrinsically,
as Newton's :func:`~newton.eval_fk`, Featherstone and MuJoCo move it. The joint
holds what its axes do not free with a ball joint's penalty (:ref:`uipc-joints`):
the offset off the linear axes, the joint frames' origins together where it has
none, and the rotation off the angular axes, as stiffly as a fixed joint.
``joint_q`` holds the coordinates, the angles multi-turn (but the middle one of
three), and ``joint_qd`` the rates :func:`newton.eval_ik` computes; on
orthonormal axes ``joint_q`` is ``eval_ik``'s to a turn of each angle. The
directions are measured with the rotations of the bodies' affine maps, so that a
body's stretch and shear move no coordinate.

**Axes.** Linear axes may be any independent directions, not orthonormal ones
too: the coordinates are those of the forward kinematics, the projections on
orthonormal axes. Of angular axes, one may be any; two any that are not parallel;
three any whose middle axis is perpendicular to the other two, which every
orthonormal set is: then every rotation has the three angles (Davenport's).
Three orthonormal axes give Newton's angles, the middle within
:math:`[-\pi/2, \pi/2]`, also for a left-handed triple; at :math:`\pm\pi/2`
the first and the last are not defined (gimbal lock), as in every solver that
measures them from the bodies' poses, and drives or limits on them there are
stiff. Newton's :func:`~newton.eval_fk` orthonormalizes a pair of angular axes
that is not orthonormal, and :func:`~newton.eval_ik` takes every angular set as
orthonormal; SolverUIPC moves a pair that is not by :math:`R(a_0, q_0) R(a_1,
q_1)`, MuJoCo's meaning, and writes its coordinates, whose forward kinematics
by those axes are the bodies' poses.

**The terms.** Every coordinate takes its degree of freedom's terms
(:ref:`uipc-joints`), in Newton's units, which libuipc-warp multiplies by the
step's :math:`\Delta t^2` on the device: the drive (``joint_target_q`` at the
coordinate, ``joint_target_qd``), the passive spring and damping, exact for the
integrator; the armature; the friction, libuipc's smoothed friction on the
step's motion of the coordinate (below); the effort limit, decided at the start
of every step; the limits, Newton's linear spring with ``joint_limit_kd``; the
velocity limit; and ``joint_f``, a
generalized force on the coordinate: a force along the linear axes on the child's
joint frame's origin, the parent taking the reaction on the same line, and the
torque that drives an angle, Featherstone's generalized force. ``joint_target_mode``
is not read. The rates count the move of a kinematic body that the caller wrote
since the step before as the joint's own motion.

Refused (:class:`NotImplementedError`): linear axes that are not independent,
two parallel angular axes, and three angular axes whose middle one is not
perpendicular to the other two or whose first and last are parallel. Three
hinges whose middle axis is not perpendicular to the others reach only some
rotations; holding the joint to them would take a limit of the angle between its
outer axes, which SolverUIPC does not have. Parallel first and last axes put the
joint at gimbal lock where its angles are 0.

.. _uipc-universal-joints:

Universal joints
~~~~~~~~~~~~~~~~

A D6 joint of two angular axes and no linear one is a universal (Cardan) joint:
the child turns about the parent's ``axis_0`` by the angle :math:`q_0`, then about
the carried ``axis_1`` by :math:`q_1`. It holds the joint frames' origins
together, as a ball joint does, and keeps the child's ``axis_1`` at its angle to
the parent's ``axis_0`` with the energy :math:`K (u_0 \cdot w_1 - a_0 \cdot
a_1)^2` of the two axes as the bodies carry them, :math:`K` being a ball joint's.
Against a turn about ``axis_0 x axis_1`` it is as stiff as a fixed joint. Each
angle takes the terms of a D6 joint's coordinate, multi-turn: ``joint_q``
continues them past :math:`\pi`, and ``joint_qd`` holds :func:`newton.eval_ik`'s
rates.

.. _uipc-distance-joints:

Distance joints
~~~~~~~~~~~~~~~

libuipc has no distance joint. The bounds of a distance joint are those of its
first degree of freedom, a negative bound being none.

- Equal bounds :math:`L \ge 0` (one length): the origins of the two joint
  frames are held :math:`L` apart by libuipc's soft vertex stitch of rest length
  :math:`L` between two anchors of the bodies (the world's fixed body for a
  parent of -1), with a ball joint's penalty, ``K/2 (|x_c - x_p| - L)^2``.
- A range ``[lower, upper]``, or one bound: the distance is free inside the
  range and pushed back outside it by the linear limit of every SolverUIPC joint,
  of stiffness ``joint_limit_ke``, with ``joint_limit_kd`` while the distance
  starts a step outside the range. Newton's default ``limit_ke`` 1e4 N/m lets a
  weight of 78 N rest 7.8 mm past a bound.
- Both bounds negative: nothing is held, as Featherstone and SemiImplicit take
  every distance joint.

A disabled distance joint holds nothing, and a lower bound above the upper is
refused. Every distance joint takes ``joint_q``, ``joint_qd`` and ``joint_f`` as
a free joint does; drives, springs, damping, armature, friction, velocity limits
and limits of its other degrees of freedom are refused, since it holds a distance
and has no coordinate for them to act on. A change of the bounds
that turns a range into one length or none, or back, builds the solve again; a
change within a range is read at the next step.

.. _uipc-rods:

Rods and cables
~~~~~~~~~~~~~~~

A rod or cable that :meth:`~newton.ModelBuilder.add_rod` builds is a chain of
capsule bodies joined by joints of type ROD
(:meth:`~newton.ModelBuilder.add_joint_rod`). libuipc's rods are finite
elements of points without a twist; SolverUIPC gives every rod joint
libuipc-warp's rod joints (``uipc_warp.ext.rods``), which act between the two
bodies with Newton's strain, each component a spring toward its rest and a
damping of its rate:

- the stretch and shear, the child's anchor in the parent's anchor frame: the
  springs are ``joint_target_ke`` of the degrees of freedom ``shear_x``,
  ``shear_y`` and ``stretch``, their damping ``joint_target_kd``, and the
  translation of ``joint_rest_q`` is the rest (SolverKamino reads it too;
  ``add_rod`` writes 0, so a rod it builds behaves as in SolverVBD);
- the bend, the curvature binormal of the two segments' tangents in the parent's
  frame (``2 tan(theta / 2)`` for a bend by :math:`\theta`), and the twist,
  after the parent's frame is carried to the child's tangent, against the
  rotation of ``joint_rest_q``: the degrees of freedom ``bend_x``, ``bend_y``
  and ``twist``. A twist beyond a half turn at one joint wraps, as in SolverVBD
  and SolverKamino. X and Y may differ, as for a flat ribbon (SolverVBD refuses
  that).

Every term is part of the step's energy, so the step is implicit in all of
them, with the damping on the rate of the strain as SolverVBD's. The rate of a
joint to a kinematic body that the caller moves (one of mass 0,
:ref:`uipc-kinematic-bodies`) is measured from where the step's sweep of that move
starts, so the damping resists the rod's own motion and not the move: in
Newton's ``cable_torsion_material_mapping`` example a damped rod turned by its
end shares the twist evenly among its joints, as an undamped one does. Newton caps the
bend at 20 (168.6 degrees per joint), a guard of its own solvers past which its
energy is flat; SolverUIPC does not, so a joint with bend stiffness keeps from
folding. Toward a fold the twist is undefined: past 168.6 degrees the twist's
terms and the bend's damping fade smoothly to 0, and a joint without bend
stiffness folds freely, as a chain of hinges does. The two differ only past
168.6 degrees at one joint.

With :meth:`~newton.solvers.SolverVBD.register_custom_attributes`,
``model.vbd.dahl_eps_max`` and ``dahl_tau`` both above 0 on a rod joint give its
bend and twist SolverVBD's Dahl hysteresis: a stress that lags the strain, so
that a rod bent and released keeps part of its bend. Within a step the stress is
linear in the strain, from its value and slope at the step's start; at its end
it follows the step's own change of strain, as in SolverVBD. A
:meth:`~newton.solvers.SolverUIPC.reset` starts it anew, also per world. On
other joints SolverVBD leaves the attributes unread; SolverUIPC refuses them
there, other than 0, as it refuses a negative one on a rod joint.

``joint_q`` and ``joint_qd`` of a rod joint are a free joint's (the child's
anchor frame in the parent's), as :func:`newton.eval_ik` computes them, and
``joint_f`` is a world wrench at the child's centre of mass with its reaction on
the parent, as SolverVBD applies it. ``joint_enabled``, the gains, the rest and
the Dahl attributes are read at every step, also in graphs captured before. A
rod joint's terms are part of its child's ``BODY_PARENT_F``
(:ref:`uipc-body-observables`). Each capsule is its centre segment with its
radius as contact thickness (:ref:`uipc-rounded-shapes`), and the filters of
``add_rod`` (the joints' parents, ``junction_collision_filter``) leave their
pairs out of contact.

The segments are affine bodies (:ref:`uipc-rigid-bodies`), near-rigid rather
than rigid. A joint measures its bend and twist with each segment's frame turned
by the segment's rotation, the rotation :math:`R` of the polar decomposition
:math:`A = R S` of its affine map, so that a segment's stretch and shear change
neither and relieve no joint, however soft the segment is. (Measured with the
columns of :math:`A` instead, a shear of a segment that turns its axes against
its own centreline would bend the joint it is the parent of and no other, as a
spring of :math:`4 \kappa V` in series with the joint, :math:`\kappa` the
segment's body stiffness and :math:`V` its volume: 5400 N m/rad for a capsule of
3 cm and radius 1 cm at libuipc's 1e8 Pa, about a rod's own stiffness.) In
Newton's ``cable_y_junction`` (capsules of 3 cm and radius 1 cm, bend stiffness
5000 N m/rad, steps of 1/1200 s) the free tips hang 4.97 mm below their start,
where SolverKamino's hang 4.98 mm; in Newton's bend-stiffness sweep (segments of
0.2 m and radius 0.05 m, bend stiffness 50, 500 and 5000 N m/rad, steps of
1/60 s) the segments rest within 2 mm of SolverVBD's.

A segment that turns fast is lowered for that step (:ref:`uipc-rigid-bodies`) no
further than :math:`\kappa \ge 10 \sum_j k_j l_j^2 / V`, :math:`k_j` the largest
of the stretch and shear springs of its rod joint :math:`j` and :math:`l_j` the
distance of the joint's anchor from the segment's centre of mass: a shear
:math:`\epsilon` of the segment moves the anchor by :math:`\epsilon l_j` at the
cost of :math:`2 \kappa V \epsilon^2`, so the segment stays 40 times as stiff at
its anchors as the springs it is held by, and does not give under their loads
instead of turning. libuipc-warp's ``uipc_warp.ext.body_stiffness.TurnStiffness``
holds the same rule and floor, which its tests hold to their closed forms.

Under ``integrator="bdf2"``, Newton's twisted cable, whose anchor capsule is
turned by half a turn at once, sets its joint, which has no damping, oscillating
at 77 Hz, a period of 7.8 steps: BDF2 damps that little, from 170 mm to 67 mm
over the case's 200 steps, and its last step finds the attachment 24 mm open,
over the case's 10 mm. Implicit Euler damps it within 50 steps.

What it costs: the bend and twist of a joint take the polar decompositions of
its two segments and the projection of a 6 x 6 matrix in every Newton iteration;
with the stretch and shear, about 0.11 ms for one joint, 0.13 ms for 64 and
0.61 ms for 2000 on an RTX PRO 5000.

.. _uipc-joint-terms:

Mimic joints, fixed tendons and joint friction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Two inputs act on combinations of joint coordinates rather than on one joint's
bodies: a mimic relation and MuJoCo's fixed tendon. libuipc's joints have
neither. The solver gives each to libuipc-warp as a potential of a linear
combination :math:`L = c_0 + \sum_t c_t q_t` of the coordinates of revolute,
prismatic and D6 joints, as libuipc-warp's D6 joints measure them, which are
Newton's ``joint_q``. The friction of a joint is a term of its own coordinates.

- **A mimic relation**, :attr:`~newton.Model.joint_mimic_joint` with
  :attr:`~newton.Model.joint_mimic_coeffs`
  (:meth:`~newton.ModelBuilder.set_joint_mimic`), or a row of the deprecated
  ``constraint_mimic_*``, is the penalty :math:`\tfrac{K}{2} L^2` of
  :math:`L = q_f - c_1 q_r - c_0`, with a joint's :math:`K`, on every coordinate
  of the follower and the matching one of the reference, componentwise as
  Newton defines it (a D6 joint of two linear axes mimics another of two; a row
  of ``constraint_mimic_*`` joins joints of one coordinate). Like a joint it
  gives under a load: a torque :math:`\tau` on the follower moves it off the
  relation by :math:`\tau \Delta t^2 / K`. It acts while both joints, and its
  row, are enabled, and holds the multi-turn coordinates, so a gear follows its
  reference through any number of turns. A follower keeps its own drive, which
  adds to the relation, as in Newton's other solvers but Featherstone. MuJoCo's
  JOINT equality rows that the importers turned into mimic relations are held by
  them where a row repeats its relation: the same two joints and the same linear
  coefficients. Other JOINT rows are refused.
- **A fixed tendon of MuJoCo** (``model.mujoco.tendon_*``, which the MJCF and USD
  importers fill) is :math:`L = \sum_i c_i q_i` over its joints. Its
  ``stiffness`` is a spring toward its ``springlength``, with no force inside
  the length's range when it is one, as SolverMuJoCo reads it. Its ``damping``,
  ``armature`` and ``frictionloss`` act on :math:`L` as a joint's do on its
  coordinate. Its limit (``limited``, ``range``) is a joint's limit, Newton's
  linear spring, with the stiffness ``tendon_limit_ke`` where it is given so, and otherwise the one
  Newton's MuJoCo solver reports for its ``solreflimit`` :math:`(T, \zeta)` and
  ``solimplimit``, :math:`1 / (T^2 \zeta^2 w)` with :math:`w` the tendon's
  inverse inertia at ``model.joint_q`` times one less the impedance's width;
  it is damped with :math:`2 / (T w)` past a bound. ``solreffriction`` and ``solimpfriction`` are not read: the friction is
  smoothed below ``contact_friction_epsilon`` instead. Where a tendon with a friction loss
  sets either to other than Newton's default, the solver warns once with
  :class:`~newton.NewtonWarning` when it is built.
- **The friction of a joint**, the ``joint_friction`` of a degree of freedom
  (MuJoCo's ``frictionloss``), is a term of the joint's coordinate
  (:ref:`uipc-d6-joints`): a force against the joint's motion of that magnitude,
  libuipc's smoothed friction on the step's increment of the coordinate. Below
  ``contact_friction_epsilon``, taken in rad/s for an angle, it is viscous, so a
  joint under a load below its friction creeps at about
  ``contact_friction_epsilon`` times the load over twice the friction. A ball
  joint takes it about each axis (:ref:`uipc-ball`).

**Friction and the Newton tolerances.** The Newton loop ends when its update is
below ``newton_velocity_tolerance`` :math:`\Delta t` (for a rigid body's rotation,
``newton_transrate_tolerance`` :math:`\Delta t`). Within its smoothing band the
friction is stiff, :math:`2 F / (\epsilon_v \Delta t)` on the coordinate with
:math:`\epsilon_v` = ``contact_friction_epsilon``, so the Newton updates there are short. At
libuipc's tolerances (0.05 m/s and 0.1 1/s, against ``contact_friction_epsilon`` 0.01) the
loop would end inside the band, and a joint loaded beyond its friction would
creep instead of sliding: a box on a hinge with a friction of 2 N m under 3 N m
would turn at 7.5e-3 rad/s instead of speeding up. The default velocity
tolerance is 0.4 ``contact_friction_epsilon`` for this reason (:ref:`uipc-tolerances`), and
a model with friction on any joint (a ``joint_friction`` other than 0 on any
degree of freedom, whatever the joint's type) or on a tendon, fixed or spatial,
takes the rotation tolerance at 0.4 ``contact_friction_epsilon`` too (4e-3 by default) where
it is left at its default. That is the largest at which a hinge or slider under
1.5 times its friction slides at :math:`(f - F) / I` within 1% whatever its
axis: 0.7 ``contact_friction_epsilon`` suffices along a coordinate axis, and a diagonal axis
needs 0.4. A load nearer the friction needs a lower tolerance: 1.2 times the
friction needs 0.25 ``contact_friction_epsilon``, 1.1 times needs 0.1, so no single value
serves every load above the friction. The cost is Newton iterations: a chain of
hinged links with friction falling next to a box resting on the ground took 5.5
per step instead of 4.0 at libuipc's tolerances, with the semi-implicit exit.
The solver lowers the tolerances without a warning. A tolerance passed to the
constructor is kept, also when it equals the default, and one above 0.4
``contact_friction_epsilon`` gets a :class:`~newton.NewtonWarning`.

New coefficients of the mimic relations and tendons (``CONSTRAINT_PROPERTIES``,
``TENDON_PROPERTIES``), and the mimic penalties of new masses, take effect in
place at ``notify_model_changed``, also in graphs captured before; a change of
which joints they hold, or of which joints have friction, builds the solve
again. The terms' forces through each joint are part of its ``BODY_PARENT_F``
(:ref:`uipc-body-observables`).

Refused: an actuator that drives a fixed tendon (those of spatial tendons are
:ref:`uipc-spatial-tendons`), a tendon's limit ``margin`` other than 0, of fixed
and spatial tendons, a fixed tendon over a joint of other coordinates than one
angle or one distance, a mimic row of ``constraint_mimic_*`` of a joint of more
than one coordinate, a mimic relation of D6 joints of no axis, and the friction
of distance joints. Newton's own tendons are :ref:`uipc-routed-tendons`.

.. _uipc-spatial-tendons:

MuJoCo's spatial tendons
~~~~~~~~~~~~~~~~~~~~~~~~

A spatial tendon of MuJoCo is a cable whose length is that of a path: through
sites, around spheres and cylinders on its way, and over pulleys. It pulls on
every body it touches according to its length, as a robot hand's finger tendons
do. The solver takes every tendon of type 1 of ``model.mujoco``
(:func:`newton.solvers.mujoco.add_tendon_spatial`, and the MJCF and USD
importers) as libuipc-warp's spatial tendons, whose length and moment arms are
MuJoCo's.

- **The path** is MuJoCo's: a site of a body, or of the world for a site of
  body -1; a sphere or cylinder geom between two sites, which the path wraps
  around where the straight line between them would cut the geom's circle,
  around the shorter side, or with a ``sidesite`` on the side site's side, the
  long way round if need be; and a pulley, whose ``divisor`` divides the length
  of the branch after it.
- **The coefficients** are a fixed tendon's (:ref:`uipc-joint-terms`): the
  ``stiffness`` toward the ``springlength`` (the length at the model's pose for
  -1), the ``damping``, ``armature`` and ``frictionloss``, and the limit with
  its stiffness and damping. The inverse inertia :math:`w` that a limit's
  ``solreflimit`` needs is the tendon's :math:`J H^{-1} J^T` at the model's
  pose, MuJoCo's ``tendon_invweight0``, with :math:`J` its moment arms in joint
  space and :math:`H` the joint-space inertia. A tendon's friction loss lowers
  the default rotation tolerance as a joint's friction does.
- **The forces.** A tendon under tension pulls each site toward its neighbours
  along the path, and a geom's body at the points where the path touches the
  geom. Every force is an energy of the step, so the step is implicit in all of
  them. A tendon whose sites and geoms are all of the world has a constant
  length and no force, as in MuJoCo.
- **The actuators.** A MuJoCo actuator that drives a spatial tendon (a
  ``<position>``, ``<motor>`` or ``<general>`` actuator with ``tendon=``) gives
  it, every step, MuJoCo's force on its length :math:`g L`, :math:`g` the first
  entry of its ``gear``: :math:`g (\mathrm{gain}\, u + b_0 + b_1 g L + b_2 g
  \dot L)`, with :math:`u` the actuator's entry of ``control.mujoco.ctrl``,
  clamped to its ``ctrlrange`` where the control is limited, and :math:`b` its
  bias. Its parts are energies of the step: a drive of stiffness
  :math:`-g^2 b_1` toward the length where they cancel (a position actuator's
  ``kp`` toward its control), a constant force where :math:`b_1` is 0 (a
  motor's), and a damping :math:`-g^2 b_2` beside the tendon's own (a position
  actuator's ``kv``). The control is read on the device, so a captured step
  follows it.

On the same models the lengths and moment arms agree with MuJoCo's to 2e-7 m,
and the inverse weights with MuJoCo's ``tendon_invweight0`` to 3e-7 of
themselves, over random poses of sphere and cylinder wraps with and without side
sites, pulleys and sites of the world; a tendon spring that holds a hinged arm
up against gravity rests it at MuJoCo's angle to 1e-6 rad. MuJoCo's limit and
friction loss are soft constraints of its own solver; here the limit is
Newton's linear spring in physical units (``limit_ke`` [N/m] and ``limit_kd``
[N s/m], scaled by :math:`\Delta t^2` on the device so a load :math:`F` rests
:math:`F / k_l` past the bound independent of :math:`\Delta t`;
:ref:`uipc-joints`) and the friction libuipc's smoothed friction, as for a fixed
tendon.

New coefficients (``TENDON_PROPERTIES``), the limits' stiffness that new
masses give (``BODY_INERTIAL_PROPERTIES``), and the actuators' new gains,
biases and control ranges (``ACTUATOR_PROPERTIES``) take effect in place at
``notify_model_changed``, also in graphs captured before; a change of a path,
of a site or geom it names (``SHAPE_PROPERTIES``), or of which actuators drive
which tendons builds the solve again.

Refused (:class:`NotImplementedError`): a spatial tendon that wraps a geom other
than a sphere or a cylinder,
whose path MuJoCo's compiler refuses (a geom not between two sites, a site whose
neighbours are pulleys only, two pulleys in a row, a pulley at the end or with a
divisor that is not positive), or whose side site lies inside the geom it wraps
at the model's pose: there MuJoCo wraps inside the geom, and SolverUIPC wraps
around its outside only. A side site of another body that comes inside the geom
later keeps the outside wrap. Of an actuator that drives a spatial tendon:
activation dynamics (``dyntype``), a gain that depends on the length or its
rate, a bias other than an affine one, a bias coefficient :math:`b_1` above 0,
which pushes the length away from where the force cancels and has no convex
energy, a ``dampratio`` (a :math:`b_2` above 0, which MuJoCo resolves from the
inertia the actuator drives; give it a ``kv``), a ``forcerange``, a damping or
armature of the actuator's own (put them on the tendon), and control from joint
targets.

.. _uipc-routed-tendons:

Newton's tendons
~~~~~~~~~~~~~~~~

Newton's own tendons (:meth:`~newton.ModelBuilder.add_tendon`) are massless
cables routed over guides on bodies: anchors, where the cable is fixed; pinholes,
points it slides through; and rollers, circles it wraps on the side of their
``orientation``. The solver takes every tendon as libuipc-warp's routed tendons
(``uipc_warp.ext.routed_tendons``), a term of the implicit step:

- **The spans.** Between two guides the cable is a straight span from tangent
  point to tangent point, holding a length of cable material. Its tension is
  :math:`\max(k e + c \dot e, 0)`, :math:`e` its stretch (its length less its
  material), :math:`k = 1 / \mathrm{compliance}` and :math:`c` its
  ``damping``: a cable pulls and does not push. A span of compliance 0, which
  SolverXPBD solves as inextensible, takes the stiffness of a compliance of
  1e-8 m/N, SolverVBD's floor. A ``rest_length`` of -1 is the span's length at
  the model's pose.
- **The sliding cable.** Within the step the cable slides through pinholes and
  over rollers, its material moving from span to span. While it grips a roller,
  the cable in contact turns with the roller, so a roller that turns feeds cable
  from one span into the next. A guide's ``mu`` is its capstan friction over the
  angle the cable turns through there (a roller's wrap, a pinhole's bend): where
  the cable slides, its tensions on either side keep Euler and Eytelwein's ratio
  :math:`T_{tight} / T_{slack} = e^{\mu \theta}`, and a smaller difference holds.
  The bound is lagged at the step's start, from the sum of the two spans'
  forces :math:`k e + c \dot e` there, a slack span's negative: the sum of the
  tensions once the cable has slid, so that a span slack after a kinematic
  body's jump does not raise the bound, and a slack side holds no tight one.
  The first step of a cable that starts unloaded is frictionless. ``mu = 0``
  gives the two spans one tension. Unlike contact and joint friction, this
  friction is not smoothed over ``contact_friction_epsilon`` but over a millionth of the
  spans' stretch, so that even a stiff cable keeps its tensions where it grips;
  a creep of ``contact_friction_epsilon`` would let a stiff cable's tensions out.
- **Two Newton updates.** A step's friction acts on the cable's slide since the
  step's start, so the step's first Newton update holds the cable fast at every
  guide, and on a stiff cable that update lies below the tolerance even where
  the cable slides: 10 g and 30 g on a cable of 5e7 N/m over a roller of
  ``mu = 0.08``, which drop 0.12 m in 0.25 s, would move 6 mm. A model with capstan
  friction therefore takes at least two Newton updates in every step, the last
  computed where every guide grips or slides as it does in the step; the
  tolerances stay the defaults (:ref:`uipc-tolerances`). The updates see the
  friction as the energy has it: updates that saw it smoothed over
  ``contact_friction_epsilon`` would give a stiff cable that grips the update of one that
  slides, and Newton's capstan of nine pinholes on a cable of 5e7 N/m ended with
  its tensions reversed.
- **The material** of a span does not go below 0: a span that runs out of cable,
  such as one of length 0 between two pinholes at the same point, passes the
  tension on.
- **The energy.** The step minimizes, with the bodies' motion, the spans'
  springs and dampers and the friction of the slides, the slides solved within
  every evaluation; the step is implicit in all of it, and a step's slides and
  rolling conserve the cable's material.
- **Dynamic rollers** join the route where the straight cable past them would
  cross them and leave it where it clears them, by Newton's test at the step's
  start with the solver's ``tendon_activation_tol``; the material moves as in
  SolverXPBD (the merged span holds both spans and the cable that was wrapped;
  the two new spans share it less the new wrap in proportion to their lengths).

On closed forms the solver is exact to its tolerances: Atwood's machine through
frictionless pinholes accelerates at :math:`(m_2 - m_1) g / (m_1 + m_2)` with
one tension, a cable sliding over a fixed roller keeps the ratio
:math:`e^{\mu\pi}` to 1e-4 and accelerates at
:math:`g (m_2 - m_1 e^{\mu\pi}) / (m_2 + m_1 e^{\mu\pi})`, a cable gripping a
pulley on a hinge moves with its rim at
:math:`(m_2 - m_1) g / (m_1 + m_2 + I / R^2)`, and the five tendon examples run
with ``--solver uipc``.

The solver has the attributes SolverXPBD and SolverVBD have for the tendons'
state and diagnostics, after every step and before the first:
``tendon_segment_attachment_l`` and ``_r`` (the spans' tangent points),
``tendon_segment_attachment_l_local`` and ``_r_local``,
``tendon_segment_rest_length``, ``tendon_segment_length``,
``tendon_segment_material_tension`` (:math:`k \max(e, 0)`),
``tendon_segment_damping_tension``, ``tendon_segment_active`` with
``tendon_segment_active_guide_l`` and ``_r``, ``tendon_segment_guide_l``,
``tendon_guide_active``, ``tendon_total_cable`` and ``tendon_activation_tol``.
The tendons' history follows the states, as with SolverXPBD: a step writes the
spans' material, their tangent points in the bodies' frames and the rollers'
activity to ``state_out``, takes ``state_in``'s where it differs from what the
solver wrote, and the tendons' initial state where ``state_in`` has none;
:meth:`~newton.solvers.SolverUIPC.reset` writes the reset history into the state
it is given. New compliance, damping and ``mu`` (``TENDON_PROPERTIES``) take
effect in place at ``notify_model_changed``, also in graphs captured before, and
a new ``rest_length`` becomes the state a reset restores; a change of a route or
of its geometry raises :class:`ValueError`, as with SolverXPBD.

What differs from SolverXPBD and SolverVBD, which solve the same routes by
projection: the damper acts on the rate of a span's stretch, which is the rate
of its length where no cable slides through its ends; the material's floor is 0
rather than 1e-6 m; between two coincident pinholes the bend of the cable at that
point sets no friction.
Not simulated: a tendon whose guides are all of the world has no term, since
nothing of it moves, and its material stays as made (SolverXPBD and SolverVBD let
its cable slide through its frictionless guides).

.. _uipc-refused-joints:

Refused joints
~~~~~~~~~~~~~~

Refused with :class:`NotImplementedError` when the solver is built; the message
names the joint and its degree of freedom, and says what to change:

- D6 joints of linear axes that are not independent, of two parallel angular
  axes, and of three angular axes whose middle one is not perpendicular to the
  other two or whose first and last are parallel (:ref:`uipc-d6-joints`);
- a distance joint whose lower bound is above its upper, and on a distance joint
  drives, springs, damping, a target mode other than ``NONE``, armature,
  friction, a velocity limit, and limits of its degrees of freedom after the
  first (whose bounds are the distance);
- a negative ``joint_armature``, and one more than 1e6 times the inertia of
  the joint's child body about the degree of freedom's axis (its mass for a
  linear degree of freedom; also checked when the bodies' inertia changes).
  SolverUIPC adds the armature to the step's energy as an inertia, and far
  beyond the bodies' own the step's linear system is too ill-conditioned to
  solve: MuJoCo's way of freezing a joint, an armature of 1e12, makes the step
  diverge beside bodies of 1 kg. Hold such a degree of freedom still with a
  joint that does not free it (a fixed joint, or a D6 joint without the axis);
- a negative ``joint_effort_limit`` on a driven degree of freedom;
- a ``joint_velocity_limit`` that is not positive, with
  ``joint_velocity_limits``;
- on a rod joint's degrees of freedom, as SolverKamino refuses them: joint
  friction, armature, limits, a ``joint_stiffness`` or ``joint_damping`` other
  than 0, a target mode other than ``NONE``, a negative ``joint_target_ke`` or
  ``joint_target_kd``, a ``joint_effort_limit`` below Newton's default 1e6,
  which would bound a drive and a rod has none, and a ``joint_velocity_limit``
  below Newton's default; and a rod joint not of the layout
  :meth:`~newton.ModelBuilder.add_joint_rod` makes (:ref:`uipc-rods`);
- SolverVBD's Dahl attributes (``model.vbd.dahl_eps_max``, ``dahl_tau``) other
  than 0 on a joint that is not a rod joint, which SolverVBD leaves unread, and
  negative on a rod joint.

.. _uipc-kinematic-bodies:

Kinematic bodies
----------------

A kinematic body (:attr:`~newton.BodyFlags.KINEMATIC`, or of mass 0) follows the
poses the caller writes into ``state_in``; forces and contacts do not change its
motion. To drive a kinematic root of an articulation from its joint coordinates,
write them with ``newton.eval_fk(model, joint_q, joint_qd, state,
body_flag_filter=BodyFlags.KINEMATIC)``: without the filter ``eval_fk`` rewrites
the dynamic links as well, which the solver then takes as new states, without
their friction (:ref:`uipc-state`). The solver moves it in one of two ways, chosen by ``kinematic_motion``:

- ``"aim"``: the body moves inside the step toward the pose ``state_in``
  prescribes. CCD sweeps the motion, so surfaces stay apart, and friction acts
  on it: a platform sliding under a box carries the box, a pusher drives a stack
  of boxes, and two fingers that close on a box lift it.
- ``"jump"``: before the step the solver writes the pose of ``state_in`` into a
  fixed body. CCD sweeps the jump first, and a jump that meets a surface fails
  the step. Friction does not act on the jump.

The default, ``None``, picks ``"aim"`` on the barrier pipeline when every
kinematic body with mass and colliding shapes can aim, and ``"jump"``
otherwise: under ``contact_constitution="al-ipc"``, with independent worlds when
such a body belongs to the global world, and when such a body has a singular
inertia. It picks without a warning (the choice is logged at the debug level),
and ``solver.config.kinematic_motion`` gives the choice. The aim
is the default where it works because it is the motion IPC can guarantee:
surfaces stay apart and friction sees it. An explicit ``"aim"`` where a body
cannot aim is refused, naming the body.

**Aims.** A body that aims is an unknown of the step, pulled toward its aim by
libuipc's soft transform constraint with the strength ratio :math:`\eta` =
``kinematic_strength_ratio`` (default 100, the value libuipc's motors use) times
the mass :math:`m_a` of its aim. Its aim is the pose of ``state_in`` advanced
over the step by its twist (``body_qd``). What the caller writes sets the aim:
``body_q`` and ``body_qd`` at every step give the next pose of that motion,
``body_q`` alone the written pose, and nothing lets the body move on at its
twist: a body whose ``state_in`` pose is the one the step wrote, which the
caller left as it was, aims on from its last aim. The pull is soft: a body that
contact blocks stops short of its aim, and under a load :math:`F` it lags its
aim by about :math:`F \Delta t^2 / ((1 + \eta) m_a)`, 2.8e-5 m for 10 N on 1 kg
at 1/60 s. The lag does not add up: a loaded body the caller leaves alone stays
that lag below the aim it had, where an aim taken from the pose it reached would
let the load push it on by its lag at every step.

The aim's mass :math:`m_a` is the larger of the body's mass and the mass of the
unknowns that can load it: the dynamic bodies and the particles that are not
fixed of its world and of the global world (of every world, for a body of the
global world). So a load of the weight and the acceleration :math:`a` of
everything the body can push lags it by at most
:math:`(g + a) \Delta t^2 / (1 + \eta)`, whatever mass the model gives the body
itself: a kinematic body is driven, and its own mass does not resist the loads
of what it drives. A kinematic body of mass 0 that no joint joins to another
body (a gripper's finger, a pusher of density 0) aims too, with that mass spread
over the volume of its colliding shapes; with nothing to load it, it takes the
mass of that volume at 1000 kg/m^3, Newton's default density. A body whose aim
is held inside what it cannot move, as a gripper closing past the width of what
it holds, presses on it with :math:`(1 + \eta) m_a \delta / \Delta t^2` for an
overlap :math:`\delta` of its aim: a position servo of that stiffness, and the
friction of that grip holds what it closes on.

``state_out`` holds the pose the body reached and the twist of ``state_in``,
which the step passes through, as Newton's other solvers do for kinematic
bodies. Each step starts from the pose the body reached, so the move from there
to the aim is swept, even when the caller writes a pose far away. The first
step after the solver is built, and the first step after a
:meth:`~newton.solvers.SolverUIPC.reset` that selects the body's world, take the
pose of ``state_in`` without a sweep: use them to place a body elsewhere. A
first step that the start check refuses does not count. A body that
``notify_model_changed`` makes kinematic does not move on at the twist the
solver wrote for it while it was dynamic: it stays where it is until the caller
writes a twist, as in Newton's other solvers.

**Kinematic particles.** A kinematic particle (of mass 0, or not
:attr:`~newton.ParticleFlags.ACTIVE`) of a mesh that the caller moves as a whole,
a vertex of cloth or tetrahedra whose every triangle, tetrahedron, spring and
hinge holds kinematic particles only (a roller, a belt, a moving obstacle made
of particles), aims as a body does, pulled by libuipc's soft position
constraint with the same ratio :math:`\eta` and the mass of the unknowns that
can load it (at least its own): its aim is its ``state_in`` position advanced by
its velocity, it goes on from its last aim where the caller left it, and
``state_out`` holds the position it reached and the velocity of ``state_in``.
Such a mesh meets what cloth meets, but static shapes, kinematic bodies and
other such meshes. A sheet of kinematic particles sliding at 0.5 m/s under a box
carries it by friction. The kinematic particles that pin a mesh with free
particles jump, as do a coupled solver's proxies, attached particles and, with
independent worlds, those of the global world: a soft aim would let a pin sag,
and the jump holds it exactly.

**Jumps.** Kinematic particles that pin a mesh jump. So do kinematic bodies
without colliding shapes, and those of mass 0 that a joint joins to another
body, such as a link of density 0 that anchors joints or a cable's kinematic
end: the jump holds the joint where the caller puts the body, where an aim would
let the joint's load move and turn it by its lag. So do those of mass 0 whose
shapes enclose no volume (a single triangle, an open mesh), whose aim would have
nothing to spread its mass over, and, with independent worlds, those of mass 0
of the global world. Before the step the solver sweeps every jump with
CCD, from where the last step left the body to its new pose, where the model
has something to collide with. A jump that meets a surface fails the step with
``INVALID_CCD_STEP`` before the solve runs: an eager step raises, and a captured
step sets the bit. Without the sweep, a box on a platform that rose at 0.5 m/s,
120 steps per second, fell through it. A jump that meets no surface is taken,
but it is not part of the step's motion: the barrier has one step to push away
what the jump brought close, and the Newton loop, which ends on the size of its
update, can end that step before the barrier has pushed back. A box of 8 kg on a
platform that jumps up 4.2 mm per step (0.5 m/s at 120 steps per second) falls
behind at the default tolerances, 8.8 mm above the platform after the first
jump and 4.1 mm after the eighth, and the ninth jump meets it; with
``newton_velocity_tolerance=1e-3`` it rides 9.44 mm above the platform, where it rests
and where converged steps carry it. When the platform aims, the box rides
9.48 mm above it at the default tolerances. The first step after the solver is built, the
step after a ``reset`` that selects the body's world and the step after a
failed step take the new poses without a sweep. Under AL-IPC the step's own
collision-free updates carry the jump and push what it meets
(:ref:`uipc-al-ipc`).

Two shapes that are each kinematic or static never collide, as Newton's
collision pipeline can filter such pairs
(``include_static_kinematic_pairs=False``); the solver checks its pairs against
:attr:`~newton.Model.shape_contact_pairs` without them.

.. _uipc-attachments:

Attachments
-----------

A particle-body attachment
(:meth:`~newton.ModelBuilder.add_attachment_particle_body`) is libuipc's soft
vertex stitch of rest length 0 between the particle and an anchor of the body
at ``attachment_particle_body_body_point`` in Newton's body frame. The anchor
moves with the body and is no contact primitive, as the interior vertices of an
affine-body mesh are in libuipc; attachments at one point of one body share it.
Its energy in the step is :math:`\tfrac{1}{2} k \Delta t^2 |x_p - x_a|^2`, the
spring :math:`\tfrac{1}{2} k |x_p - x_a|^2` of implicit Euler with :math:`k` =
``attachment_particle_body_stiffness``: the particle and the body take equal and
opposite forces, the body with the torque of the anchor's offset. A disabled
attachment (``attachment_particle_body_enabled``) takes none. The stiffness and
the enabled flags are read at every step, so a captured step takes new values at
its next replay.

libuipc has no hard constraint, so a hard attachment (infinite stiffness) takes
the penalty of a ball joint: :math:`K/\Delta t^2` with :math:`K` =
``joint_strength_ratio`` times the masses of the particle, if it is not fixed,
and of the body, if it is dynamic. It holds a load :math:`F` within
:math:`F \Delta t^2 / K`. Its damping acts on the vector between particle and
anchor (:ref:`uipc-damping`).

An attached particle does not collide with the body it is attached to, whether
or not the attachment is enabled, and neither do the edges and triangles of
cloth or a soft body that hold it, since libuipc lets a primitive collide only
where each of its vertices may. So a particle may be attached at a point on the
body's surface, which would otherwise be a start in contact, which the solver
moves apart. The particle collides with every other body and shape. Newton's other
solvers keep this contact, which does them no harm; in IPC an anchor on the
surface would be a pair at distance 0.

.. _uipc-worlds:

Worlds
------

Particles, bodies and colliding shapes in more than one local world are
simulated as independent worlds, Newton's meaning of worlds: every world takes
the step it would take alone, with its own Newton iterations, line searches,
convergence test, linear solves and status. libuipc solves the subscenes of a
scene together; the independent worlds are libuipc-warp's own. Every local world
is a libuipc subscene of its own and the global entities (world -1) one more,
which meets every world: no contact pair joins two worlds, also where the worlds
overlap in space, and a global ground or static shape acts in every world.

The worlds share one CUDA graph, one collision detection and one set of contact
lists. A step runs as many Newton iterations as its slowest world, and a world
that has converged waits where it is while the others iterate. A world takes the
Newton iterations of the same world alone and agrees with it to the rounding of
the solver's sums, which add in another order; where a step carries rounding
far, as a stiff landing does at the default tolerances, the two part as far as a
run alone parts from one started a rounding error away.

**Failures.** A world that fails (a non-finite value, a contact pair at or inside
its thickness, a time of impact that is not positive) fails alone: it is put
back at its state at the step's start, its friction discarded and its BDF2
history started anew, and the other worlds take their step. ``STATUS`` and
``SOLVER_RESIDUAL`` hold every world's own bits and residual at its entry; the
entries of the global world and of worlds that hold no unknowns stay 0. A step
that is not captured and fails in some worlds writes ``state_out`` (those worlds
at the step's start, the others at their step) and raises
:class:`RuntimeError` naming the worlds; ``check_status`` names them too. Every
world has a quota of the shared contact lists, sized as for that world alone
and bounded by static contact masks and ``ContactExclusions`` so batched models
stay compact in device memory: a
world whose contact asks for more fails alone in the same way, while the others
keep every pair. An eager step then grows that world's quota in place and
solves the step again; a captured step sets ``OVERFLOW`` in that world's entry
alone, and :meth:`~newton.solvers.SolverUIPC.grow` grows its quota in place
(requiring any captured graph that holds ``step`` to be captured again).

**Resets and options.** :meth:`~newton.solvers.SolverUIPC.reset`
(``reset(state, world_mask, flags)``) runs on the device with no host
synchronization, so it can be captured inside a rollout's CUDA graph. It resets
the selected :class:`~newton.StateFlags` attributes of ``state`` back to the
model's initial values (or ``flags=0`` to reset solver history alone), discards
those worlds' friction, restarts their BDF2 history and rod Dahl hysteresis,
and leaves the other worlds as they were, bit for bit; the mask's global entry
selects nothing. Writing a new state for one world likewise isolates its
friction and BDF2 restart to that world.
:meth:`~newton.solvers.SolverUIPC.frame_stats` gives the counts
of the step's loops: the Newton iterations of its slowest world. PCG uses
per-part stopping (``pcg_stop="parts"``) per world under both ``"diag"`` and
``"mas"`` preconditioners, matching each world run alone. With
``contact_kappa=None`` every world takes the lower bound of libuipc's stiffness
range of the same world alone, from the mass and extent of its own vertices and the global ones
and from the model's ``d_hat`` (:ref:`uipc-d-hat`);
``contact_stiffness(dt)`` then gives each world its own value. MAS preconditions every
world as the same world alone (:ref:`uipc-mas`), and AL-IPC runs every world's
augmented-Lagrangian loop as the same world alone (:ref:`uipc-al-ipc`).

**Domain randomization and captured-graph rollouts.** In a batched RL loop,
inputs that every step reads directly on the device—joint drives
(``joint_target_ke``, ``joint_target_kd``), passive springs and damping, joint
limits, armature, effort and velocity limits, ``joint_enabled``,
``equality_constraint_enabled``, attachment stiffness and enabled flags, and
:class:`~newton.Control` inputs (``joint_target_q``, ``joint_target_qd``,
``joint_f``, ``tri_activations``, ``tet_activations``)—take effect on the next
graph replay with no host call. Outside capture,
:meth:`~newton.solvers.SolverUIPC.notify_model_changed` updates per-world
gravity (``MODEL_PROPERTIES``, restarting BDF2 history in changed worlds),
dynamic body masses, centres of mass and inertias on the barrier pipeline
(``BODY_INERTIAL_PROPERTIES``, updating dependent joint, mimic, attachment,
tendon-limit, kinematic-aim and default body-stiffness penalties together),
joint friction (``JOINT_DOF_PROPERTIES``), mimic coefficients
(``CONSTRAINT_PROPERTIES``), and tendon and actuator coefficients
(``TENDON_PROPERTIES``, ``ACTUATOR_PROPERTIES``) in place, keeping captured
CUDA graphs valid without re-capture. Changes that alter the contact layout or
geometry—shape friction (``shape_material_mu``, ``shape_material_mu_static``),
shape transforms, scales or margins (``SHAPE_PROPERTIES``), collision flags,
groups, filter pairs or custom ``shape_contact_pairs``, particle friction,
radii or masses, elastic materials or rest shapes, kinematic/dynamic body flag
changes, and body mass changes under ``"al-ipc"``—rebuild the solve, so graphs
captured before must be captured again.

**What is refused.** Global entities must not move, because every world would
push them and so join the worlds. The solver refuses a global free particle (one
with mass that is :attr:`~newton.ParticleFlags.ACTIVE`), a global dynamic body, a
global proxy of a coupled solver, and a global kinematic body that an explicit
``kinematic_motion="aim"`` would move; the default makes such a body jump, as a
fixed body. Newton's implicit MPM solver refuses global colliders backed by
dynamic bodies with ``separate_worlds`` in the same way. A triangle,
tetrahedron or spring that joins two worlds is refused too. Global static
shapes and planes, kinematic particles and kinematic bodies that jump act in
every world. Each refusal names ``separate_worlds=False``, which takes them.

**separate_worlds=False** solves the worlds as one, with the same subscenes: one
step length (the smallest time of impact over all worlds, and a line search on
the sum of their energies), one convergence test, one PCG solve and one set of
contact lists. A world's result then depends on the other worlds through the
iteration counts and step lengths, and a failure or an overflow in one world
fails the step in every world. Copies of one world take the iterations of one
copy and follow its run alone to the rounding of the shared sums. Global
particles and bodies may move, as unknowns of the one solve that meet every
world. A reset of one world, or a new state written for it, still discards only
that world's friction and history; a reset of the global entities discards the
friction of every pair with a global entity. With ``contact_kappa=None`` the
stiffness range is that of the whole scene. Use it for a model whose global
entities move; otherwise the independent worlds give every world its own result.

A model with content in one local world is solved as one world either way. The
engine takes up to 32,768 subscenes, and its contact elements times the subscene
count, rounded up to a power of two, must stay below :math:`2^{31}`.

.. _uipc-bdf2:

BDF2
----

``integrator="bdf2"`` is libuipc's second-order backward differentiation
formula. The step predicts

.. math::

    \tilde x = \tfrac{4}{3} x_n - \tfrac{1}{3} x_{n-1}
        + \tfrac{2}{9} \Delta t (4 v_n - v_{n-1}) + \tfrac{4}{9} \Delta t^2 a,

weighs the inertia :math:`\tfrac{9}{4}` times as much against the potentials as
implicit Euler does, and ends at
:math:`v_{n+1} = (3 x_{n+1} - 4 x_n + x_{n-1}) / (2 \Delta t)`. It damps far less
than implicit Euler: Newton's energy-conservation test passes under it, where
implicit Euler loses 0.79% of the pendulum's energy against the test's 0.5%. The
price is that contact keeps more energy and bodies take longer to settle: a
cube dropped onto the ground in steps of 1/1800 s rebounds at 0.93 of its impact
speed under BDF2 and at 0.47 under implicit Euler, on libuipc as here.
libuipc's friction is lagged: a step's friction takes the normal force of the
step's start, which is larger than the one the step ends with while a contact
unloads, so that friction can tip a sliding body onto its leading edge.
Implicit Euler damps that rocking within a step or two; BDF2 hardly damps it,
so under BDF2 the solver takes each step's friction again at its end by default
(``contact_friction_relags``, :ref:`uipc-friction-relags`): a 0.5 m box sliding at 2 m/s
with friction 0.7 in steps of 1/1800 s then stops 0.09% long, where libuipc's
lagged friction rocks it onto its front edge and stops it 11% short.

The history :math:`(x_{n-1}, v_{n-1})` is the solver's, not the state's. A step
from the state the solver wrote last continues it; every other step is an
implicit Euler step whose start becomes the history: the first step, a step from
a state the solver did not write last, the step after
:meth:`~newton.solvers.SolverUIPC.reset`, a step after a change of gravity, and
a step whose ``dt`` differs from the step before's.
A step from a new state therefore applies the whole impulse of its forces, as in
Newton's other solvers, which are one-step methods. libuipc instead fills the
history with the start state, and libuipc-warp's pyuipc front end defaults to
``bdf2_start="history"`` (putting it one step back at the start velocity,
:math:`x - \Delta t\,v`). From rest the two are the
same: the history holds no acceleration, so a constant force gets two thirds of
its impulse in the first step, and the velocity stays half a step's impulse
behind from then on. From a moving start libuipc's history also loses a third of
the first step's motion, :math:`\tfrac{2}{3} \Delta t\,v` instead of
:math:`\Delta t\,v`. libuipc-warp's array path—and SolverUIPC—defaults to
``bdf2_start="bdf1"``, the implicit Euler start.

A change of gravity (:meth:`~newton.solvers.SolverUIPC.notify_model_changed` with
``MODEL_PROPERTIES``) starts the history anew in the worlds whose gravity
changed: the next step compares every world's gravity with the step before's, on
the device, also inside a captured graph. Without it the velocity would lag
:math:`\Delta t\,\Delta g / 2` behind for good. Gravity is a parameter of the
model that jumps between steps; the external forces and the drives are inputs of
every step, and BDF2 takes them as they come, as libuipc does: a force that
jumps within a history leaves the velocity half a step's impulse of the jump
behind. With several worlds a new state in one world, or its reset, makes the
step an implicit Euler step of that world alone. When a step's ``dt`` differs
from the step before's, libuipc-warp's array path automatically restarts every
row's history on the device (``bdf2_dt_restart=True``) and takes an implicit
Euler step at the new ``dt``, avoiding the equal-step BDF2 coefficient mismatch
on changing step sizes.

Joint drives, springs and damping take BDF2's velocity at the end of the step
(:ref:`uipc-joints`). Rigid bodies take BDF2's rigid prediction, which keeps
the spin of a free body (:ref:`uipc-rigid-bodies`). Proxies of a coupled solver
are refused with BDF2, since the coupler's write of a proxy's state at every step would restart its
history every time.

.. _uipc-al-ipc:

AL-IPC contact
--------------

``contact_constitution="al-ipc"`` is libuipc's augmented-Lagrangian contact,
the method of Zheng, Luo and Li, "Robust and Efficient Penetration-Free
Elastodynamics without Barriers". Each Newton iteration linearizes the
constraint :math:`d \ge \hat d + \text{thickness}` of the active contact pairs,
with a penalty that follows the masses and multipliers that converge to the
contact forces, and a collision-free sweep moves the configuration toward the
solution. Contact rests at ``d_hat`` beyond the contact thickness, where the
barrier rests inside ``d_hat``: two free particles that meet are held ``d_hat``
beyond the sum of their radii.

**Masses.** A pair's penalty scales with the smallest mass of its vertices. A
vertex without mass never moves (the vertices of static shapes of every type,
primitives, meshes and height fields alike, which have no mass in Newton, of
particles without mass and of bodies without mass), and it adds no penalty of
its own: its pairs take the penalty of their side that moves, so a box resting
on a static box or a static mesh takes the penalty of the box. AL-IPC therefore
takes all of them. A change of the
bodies' masses builds the solve again, since the penalty follows the masses the
solve was built with.

**Rebounds.** A pair joins the active set only when a sweep finds its two
primitives touching, and the step that solves its constraint ends with the gap at
``d_hat``: a body whose step began a gap :math:`g` from a surface leaves it at
about :math:`(\hat d - g) / \Delta t`, whatever its speed of impact. This is the
method's own, in the paper, the authors' code and libuipc alike, and it gains
energy where ``d_hat`` exceeds the distance a body travels in a step: a cube
dropped 0.4 m onto the ground in steps of 1/1800 s leaves at 4.4 times its impact
speed of 2.8 m/s with ``d_hat`` 1 cm, at 0.7 times with 1 mm, and in steps of
1/100 s at 0.33 times (0.93 m/s) with 1 cm; libuipc's CUDA backend throws the
first cube 7.74 m high, as SolverUIPC's engine does. A contact comes to rest only
where such a rebound lands again while the active set still holds the opened
pair: 43 outer updates (the decay factor 0.9), about seven steps at
``newton_semi_implicit_k_min`` 6. That takes :math:`\hat d \lesssim 3.5\, g\, \Delta t^2`
for a body resting under gravity :math:`g`: 1.1e-5 m in steps of 1/1800 s,
1.4e-4 m in steps of 2 ms, 3.4e-3 m in steps of 10 ms, and less in proportion
with more outer updates per step. Above it every landing is pushed out anew and
a body keeps bouncing, at about two thirds of :math:`\hat d / \Delta t` whatever
height it fell from. The default ``d_hat``, 1 cm lowered for small parts, is the
barrier's and lies far above this bound at the step sizes Newton's examples
use: under AL-IPC pass a ``d_hat`` that keeps it. Below the bound an impact
still rebounds, for another reason of the method: the step that stops a body
ends with its pairs' multipliers at the impulse of the stop, the next steps
start from them, and their first-order updates do not bring them down to the
weight within ``newton_semi_implicit_k_min`` outer updates, so the excess throws the
body up. A 4 kg ball dropped 0.4 m in steps of 1/1800 s with ``d_hat`` 1e-5 m
leaves at 1.84 m/s, 66% of its impact speed; with ``newton_semi_implicit_k_min=30``
at 0.60 m/s, after which it rests. With ``d_hat`` 1e-5 m and
``newton_semi_implicit_k_min=30`` every body of Newton's ``test_shapes_on_plane``
rests within 40 frames of 1/60 s.

**Friction.** A pair's friction takes its normal force from the pair's
multiplier as the last outer update of the step before left it. With ``d_hat``
1e-5 m in steps of 1/1800 s, all 25 cells of Newton's
``test_rigid_friction_ramp`` ramp behave (the static ones under 0.006 m/s, the
sliding ones within 3% of :math:`g (\sin\theta - \mu \cos\theta) t`) and its
stopping distances are within 0.5%. A pair that joins starts with a multiplier
of 0, and where ``d_hat`` is below how far the penalty then gives way (about
2.5e-5 m for a body on four contact points at that step), the multipliers do not
settle in the ``newton_semi_implicit_k_min`` outer updates of a step: with ``d_hat``
1e-6 m the sliding cells slide at about a third of their rate. With
``newton_semi_implicit_k_min=30`` they slide at their rate and the stopping distances
are within 0.2%, at 30 Newton iterations per step.

**Resting contact.** libuipc's default decay of an opened pair's weight, 0.3,
keeps an opened pair in the active set for three outer updates and drops it at
the fourth, so a
resting contact that opens for a moment joins again at the surface and is pushed
out again: a stack of two 0.1 m boxes in steps of 1/100 s keeps rocking with
``d_hat`` 5 mm or 2 mm, in most runs until its upper box falls off, on libuipc as
here. SolverUIPC (and libuipc-warp's array path) takes the paper's decay factor 0.9
instead, which keeps an opened pair for 43 outer updates and drops it at the
44th: such a stack came to rest in eight runs of eight, where 0.3 brought it to
rest in none. libuipc-warp's pyuipc front end keeps libuipc's 0.3 for libuipc's
scenes.

**Kinematic bodies.** A kinematic body moved between steps is swept from where
the last step left it to its pose in ``state_in``, the method's moving
boundaries, which libuipc's own frame lacks: what it meets joins the active set
and is pushed, and one that contact holds back ends the step short of its pose
and goes on toward it in the next. ``state_out`` holds the pose it reached and
the twist of ``state_in``, as for a body that aims (:ref:`uipc-kinematic-bodies`). A step whose kinematic body stays held back
runs to ``newton_max_iterations`` Newton iterations (``NEWTON_LIMIT``), and since the
collision-free state advances by one step length for the whole model, nothing
else moves in it either: AL-IPC holds contact at ``d_hat`` as a hard
constraint, so a kinematic body driven where nothing can make room, such as two
kinematic fingers closed to less than the width of what they hold plus twice
``d_hat``, has no solution. Newton's
``test_cable_kinematic_gripper_picks_capsule`` closes its fingers 2 mm inside
its capsule: under AL-IPC every step from the grip on takes 1024 iterations and
the capsule stays where it is. The first step, the step after a ``reset`` that
selects its world and the step after a failed one place it at its pose without
a sweep. Kinematic bodies do not aim under AL-IPC: its frame checks
animated aims with a test of its own that the solver does not run.

**Convergence.** The step ends on AL-IPC's own criterion, the paper's progress
weight; ``SOLVER_RESIDUAL`` reports how far the last Newton step was from the
Newton tolerance. Without
contact a step takes ``newton_semi_implicit_k_min`` Newton iterations (the paper's
:math:`K_{min}`), and one with ``newton_semi_implicit=False``, which makes AL-IPC's
steps the least converged, so the solver keeps libuipc's ``newton_semi_implicit=True``
under AL-IPC by default: with libuipc's body stiffness a free cube spinning at
1.08 rad/s keeps 6% of its spin after 100 steps of 0.01 s. A larger
``newton_semi_implicit_k_min`` converges the steps further.

**Worlds.** With independent worlds every world runs the augmented-Lagrangian
loop of the same world alone: its own Newton iterations, line searches and outer
updates, its own active pairs and quota of them. A world that fails is put back
with the active pairs it started the step with. A kinematic body of the global
world has one pose for every world, which no world's contact may hold back: it
jumps, swept before the step, and a world whose surfaces the move meets fails the
step with ``INVALID_CCD_STEP``. A kinematic body of a local world is carried by
that world's sweeps, as alone. This costs time: with 64 worlds a step takes 1.27
to 2.29 times as long as the same worlds solved as one AL-IPC solve, since every
step waits for its slowest world and every world's PCG solves to its own
tolerance.

**Not offered under AL-IPC**: ``contact_kappa`` other than its default, also
``None`` (no barrier), a positive ``contact_friction_relags``,
``kinematic_motion="aim"``, ``contact_damping``, collision meshes with a surface
velocity, the observable ``CONTACT_F`` (and
:meth:`~newton.solvers.SolverUIPC.get_max_contact_count` and
:meth:`~newton.solvers.SolverUIPC.get_max_soft_contact_count`, the capacities of
``CONTACT_F``'s rows, which raise :class:`ValueError`), and proxies of a coupled
solver.

.. _uipc-mas:

MAS
---

``pcg_preconditioner="mas"`` is libuipc's multilevel additive Schwarz
preconditioner on the vertices of particles, cloth and tetrahedra; bodies keep
their 12 x 12 blocks, and particles on no element their 3 x 3 blocks. It inverts
the system exactly on clusters of up to 16 vertices and corrects between them on
coarser levels made of neighbouring clusters. libuipc takes the clusters from
METIS; libuipc-warp's array path makes them itself, by recursive inertial
bisection of every connected cloth, soft body and spring network at its rest
positions, the same on every machine and without libuipc. The preconditioner is
libuipc's on another partition: the PCG iterations differ from libuipc's, and
the result is the same to the tolerance of the linear solve.

With independent worlds every world is preconditioned as the same world alone,
so it takes the PCG iterations of its run alone: libuipc-warp builds the levels
once per world, from that world's own particles.

.. _uipc-contact-output:

Contact output
--------------

Request ``SolverBase.ObservableKind.CONTACT_F`` with
:meth:`~newton.solvers.SolverUIPC.observables`, passing the
:class:`~newton.Contacts` that sizes ``contact_f``, and pass the container and a
``Contacts`` to :meth:`~newton.solvers.SolverUIPC.step`. The step writes its own
contacts into that buffer and their forces into ``contact_f``, as a native
collision backend does (SolverMuJoCo with its own collision detection). Do not
run ``CollisionPipeline.collide`` into the buffer: the step overwrites its rows.

**Rows.** Each contact term of the step with a force is one row: a
point-triangle, edge-edge, point-edge, point-point or vertex and half-plane pair
of the final active set (its barrier) or of the step's friction pairs (its
lagged friction). A pair in both gives two rows, one normal and one tangential.
A term between two shapes is a rigid row. A term between a particle feature (a
particle, or an edge or a face of cloth or tetrahedra) and a shape is a soft row,
with the particle, edge or face record of
:attr:`~newton.Contacts.soft_contact_indices` and the weights of its contact
point. So one shape pair in contact is several rows: two resting boxes give a row
for every term between their primitives within ``d_hat``. The rows carry the
distribution of the contact over the surface, which
:class:`~newton.sensors.SensorContact` and Newton's force-based conveyor read; a
consumer that sums the rows of a body or a shape pair, as ``SensorContact``
does, gets the totals. A consumer that expects one row per shape pair does not,
as for the two boxes. Newton's ``test_native_solvers_follow_step_contacts``
counts one row for a ball on the ground, a property of its analytic
sphere-plane contact, which SolverUIPC's ball, its centre point, has too; a
triangulated ball (``body_rounded_shapes="mesh"``) has several. Terms between particle features (cloth
self-contact, particles among themselves) are not exported, since Newton's
:class:`~newton.Contacts` has no row of that kind.

**Forces.** The forces are those at the end of the step: minus the gradient of
the term's energy in the step's incremental potential at the final positions,
over :math:`\Delta t^2`, which the step balanced to the Newton tolerance. A box
resting on the ground reports its weight. On a body of mass ``m`` whose step
ended on the displacement test, the forces can be off by up to about
``m * newton_velocity_tolerance / dt``: a box creeping down a ramp under friction
reports its weight within 1.3% at the default tolerances (1.7% at libuipc's),
and within 1e-4 with
``newton_velocity_tolerance=1e-4``, ``pcg_tolerance=1e-10`` and
``newton_semi_implicit=False``. A rigid row's ``contact_f`` is the force on the body of
shape 0 by the body of shape 1, the sum of the forces on its vertices, with their
torque about that body's centre of mass at the end of the step (about the world
origin for a static shape), in the world frame, each force taken where it acts:
at its vertex, and for the friction of a sphere or capsule at the point of its
surface that touches the other side (:ref:`uipc-rounded-shapes`). A soft row's is
the force on the shape's body by the particle feature, with its torque about
that body's centre of mass.

**Geometry.** The points are written in the body frames of ``state_out``, so pass
``state_out`` to a consumer such as :class:`~newton.sensors.SensorContact`. Each
side's point is the force-weighted mean of its vertices, the closest point of
its primitive on the shape's contact surface: on a triangulated surface, or on
the centre of a sphere or capsule (:ref:`uipc-rounded-shapes`). The normal points
from shape 0 toward shape 1, a soft row's from the shape toward the particle
feature: against the force on shape 0 for a barrier term, and from shape 0's
point to shape 1's for a friction term, whose force is tangential. The margins
are the shapes' ``shape_margin``, plus the radius of a sphere or capsule, and
the offsets the normal times each margin toward the other side, as Newton's
collision pipeline writes them, whose narrow phase also takes a sphere or
capsule at its centre with its radius in the margin. A soft row's body point is
on the shape's surface: on a sphere or capsule, the radius out from its centre
along the normal.
``rigid_contact_surface_velocity`` (when allocated) and ``soft_contact_body_vel``
are zero, and ``soft_contact_rigid_indices`` is ``-1``.

**Capacity.** The counts are true counts. Rows past the buffer's capacity are
dropped, as Newton's collision pipeline drops them, and a ``rigid_contact_count``
or ``soft_contact_count`` above the capacity tells it; a buffer of any size is
taken. :meth:`~newton.solvers.SolverUIPC.get_max_contact_count` and
:meth:`~newton.solvers.SolverUIPC.get_max_soft_contact_count` give capacities that
drop none: every slot of the solver's contact lists, a worst case several times
the usual count. The order of the rows changes from run to run (atomic counters);
their set and values do not. A step that failed writes no rows. With several
worlds the rows of every world share the buffer; with independent worlds a step
in which some worlds failed writes the rows of the others only. Not offered with
``contact_constitution="al-ipc"``. The output costs, only when requested, a pass
over the step's contact terms and one over its rows, and 64 bytes per slot of the
contact lists.

.. _uipc-body-observables:

Parent wrenches and accelerations
---------------------------------

Request ``SolverBase.ObservableKind.BODY_PARENT_F`` or ``BODY_QDD`` with
:meth:`~newton.solvers.SolverUIPC.observables` and pass the container to
:meth:`~newton.solvers.SolverUIPC.step`. The step writes, per body, the wrench
its parent joint passes to it into ``body_parent_f`` and its acceleration into
``body_qdd``, on the device, also during graph replay. Both are in the world
frame, as in Newton's other solvers: the force or the linear acceleration of the
centre of mass first, then the torque about the centre of mass or the angular
acceleration. :class:`~newton.sensors.SensorIMU` reads ``body_qdd``.

``body_parent_f`` is the force of the parent joint's terms at the end of the step,
with the ``joint_f`` the solver applies to the child. The terms are those of the
libuipc joint the joint maps onto (its penalty, drive and limit), of a D6 joint
(its hold and the terms of its coordinates, ``joint_f`` among them), the stitch of
a distance joint, and the ball terms, mimic relations, fixed tendons, friction and
velocity limits through the joint; a spatial tendon and Newton's tendons pull on the bodies
themselves, as a contact does.
A joint is a penalty (:ref:`uipc-joints`), so this is the force that holds the
body where the step moved it: the body's momentum balance, to the Newton
tolerance, not a rigid joint's force at every step. A 0.2 m box released 1 m
below a hinge pulls on it with 94% of its weight in the first step of 5 ms, and
within 1e-4 of the weight from the sixth step on: in the first steps the hinge
also pulls on the box's affine stretch. Newton's ``test_parent_force``, which
expects the weight from the first step, fails with SolverUIPC for this reason.

A body's parent joint is the joint of an articulation whose child it is, or else
the first joint whose child it is: a loop joint is no body's parent joint, a free
joint passes its ``joint_f`` only, and a body that is no joint's child gets zero.
The records of the joints' forces take about 2.8 KB per joint, allocated when a
container first requests ``BODY_PARENT_F``, and a step that requests it
evaluates the joints' forces once more.

``body_qdd`` is the finite difference of the twists over the step,
``(qd_out - qd_in) / dt``, as SolverKamino computes it: for the linear part the
velocity of the centre of mass, for the angular part the angular velocity, the one
that carries the angular momentum.
``state_in`` may be ``state_out``.

With independent worlds a world whose step failed gets zero in both, and a step
that raises leaves no result in them. Both are offered under
``contact_constitution="al-ipc"`` too, where the joint's force balances the
step's motion as far as AL-IPC's step converges.

.. _uipc-coupling:

Coupling
--------

The solver is a :class:`~newton.solvers.experimental.coupled.CouplingInterface`:
an entry of Newton's coupled solvers (``SolverCoupled``, ``SolverCoupledProxy``,
``SolverCoupledADMM``), built on the entry's ``ModelView``. It reads a view as a
model, and three things that only a view holds take their meaning from the
coupler:

- a body of positive mass whose inverse mass is 0, which the view makes of a
  body another entry owns, is a kinematic body: a fixed affine body whose pose
  follows ``state_in``, and whose shapes, which the view hides, collide with
  nothing;
- a triangle, tetrahedron or spring whose particles are all disabled (mass 0
  and not :attr:`~newton.ParticleFlags.ACTIVE`), as the view disables another
  entry's particles, is that entry's: not simulated here, its particles fixed
  points that collide with nothing;
- the view's :attr:`~newton.Model.shape_contact_pairs`, which the coupler
  filters, is the set the solver's rules give (:ref:`uipc-contact`).

An entry therefore steps its own content as the solver alone does, to the
rounding of its sums. A particle-body attachment whose particle and body the
entry owns is in its view, and the solver applies it: ``SolverCoupledADMM``
leaves such an attachment to the entry, a hard one too, as it does for
SolverVBD, since the solver reports
``coupling_supports_particle_body_attachments()``.

**Proxies.** A proxy body or particle (:attr:`~newton.BodyFlags.PROXY`,
:attr:`~newton.ParticleFlags.PROXY`), another entry's object that this entry
moves with the view's scaled mass, is an unknown of the step. It does not collide
with another proxy, with a static shape or with a body of inverse mass 0, as the
interface's default ``coupling_prepare_proxy_contacts`` drops Newton's contacts
of those pairs. The coupler writes a proxy's pose and twist at every step. Unlike
any other new state, that write keeps the friction of the proxy's contacts, where
libuipc discards friction after any write of a state: it continues the same
motion, and a proxy would otherwise never have friction. The solver sweeps a
proxy's new pose from where the last step left it, as it sweeps a kinematic
jump, and a source solver that moves a proxy into this entry's content fails the
step with ``INVALID_CCD_STEP``, because IPC does not take a state in which
surfaces cross.

**Feedback.** A proxy's feedback is the force of the step's contact terms on it
at the end of the step, a wrench about its centre of mass for a body
(``coupling_harvest_proxy_wrenches``,
``coupling_harvest_proxy_particle_forces``), as SolverVBD harvests it, rather
than its change of momentum. The barrier's force rises steeply as surfaces
approach, so the feedback is only as accurate as the step's convergence. An entry
with proxies therefore takes converged steps by default:
``newton_velocity_tolerance`` 5e-4 m/s, ``newton_transrate_tolerance`` 1e-3 1/s
and ``newton_semi_implicit=False``. The Newton criterion bounds a position, each
step's end within ``newton_velocity_tolerance`` times ``dt`` of the converged
step's, and the feedback's error is the barrier's stiffness times the
position's, which is large where a pair's ``d_hat`` is small (the barrier holds
a load at one share of any ``d_hat``, :ref:`uipc-d-hat`). A 1 kg box thrown at
0.5 m/s onto a box that starts 0.5 mm above the ground, whose pairs take a
``d_hat`` of 0.45 mm, in steps of 1/60 s: the steps end within 1 µm of the
converged ones, the feedback at rest is the converged one within 0.05% of the
weight, and in the three steps of the impact it is off by 14%, 10% and 2.5% of
the impact's peak (3.4 times the weight); at 1e-4 m/s by 0.6%, at 1e-3 m/s and
at libuipc's tolerances with the semi-implicit exit by 91%. Pass the three
options to choose other values: a tighter ``newton_velocity_tolerance`` where
the feedback of impacts on surfaces close to each other matters. The harvest
reads the contact records of the last step. The solver counts its steps on the
device and updates the records once per step, so a harvest outside the graph
that holds the step, after a replay, reads the records of that replay.

**Lagged and staggered passes.** With ``SolverCoupledProxy``'s lagged transfer,
its default, a proxy resting on this entry's content does not come to rest with
one pass per step: the feedback of a contact this stiff reaches the source one
step late and keeps the proxy bouncing, though its average holds the proxy up.
Several lagged passes per step converge: four bring a box resting on a cloth to
rest with its weight as feedback within 0.1%. Use several lagged passes. Several
staggered passes (``mode="staggered"``) alternate, since each pass's feedback
undoes the motion that made it, unless the coupler relaxes them
(``proxy_relaxation=0.5`` settles them in one pass). How a coupler relaxes its
passes by default is the coupler's choice. Proxies are refused with
``integrator="bdf2"``, whose history the coupler's writes would leave behind, and
with ``contact_constitution="al-ipc"``, which neither sweeps a proxy's synced
pose into its active set nor exports its contact forces. The effective masses,
gravity and the rewinds of the proxies take the interface's defaults.

**Restarted passes.** A coupler that solves a step more than once (a
``SolverCoupledProxy`` or ``SolverCoupledADMM`` with more than one iteration)
starts every pass after the first from the step's start. The solver keeps that
start on the device: libuipc-warp's frame restart (the float64 positions and
velocities, the BDF2 history, the active contact set the step takes its friction
from, the joints' angles) and what the solver carries from step to step. The
step after a coupler's write of the input state copies the start, and the step
after a restart's notification copies it back, inside a captured graph too.
Every pass therefore starts from the same float64 state with the same friction,
and a pass with the inputs of the one before repeats it, bit for bit where a step
repeats itself. With independent worlds every world starts again, also one that
failed in the pass before. A solver whose coupler does not restart allocates none
of this.

**Status.** The coupler steps its entries without observables, so the solver as
an entry keeps the status bits of its steps, captured or not, with independent
worlds a word for every world. :meth:`~newton.solvers.SolverUIPC.check_status`
without a container reports them, naming the worlds, and clears them; a restarted
pass replaces the bits of the pass before it, so a coupled step reports its last
pass. A reset through the coupler is :meth:`~newton.solvers.SolverUIPC.reset`
with the coupler's world mask.

.. _uipc-refused:

Refused content
---------------

The solver refuses what it cannot simulate, when it is built, rather than ignore
it. :class:`NotImplementedError`, with a message that names the item and says
what to change:

- the CPU device: libuipc-warp runs on CUDA devices only;
- gradients (``model.requires_grad``): the solver computes none;
- body variants (:meth:`~newton.ModelBuilder.add_body_variants`): the solver
  lays out the shapes when it builds the solve and finds its own contacts,
  so it cannot follow a variant row's shape;
- muscles, and the tendons and mimic relations that :ref:`uipc-joint-terms` and
  :ref:`uipc-spatial-tendons` list;
- enabled MuJoCo equality rows that SolverUIPC does not hold: TENDON rows, JOINT
  rows that repeat no linear mimic relation, and rows linked to a joint that does
  not hold them (:ref:`uipc-equality`);
- activations of 1 or more, and activations other than 0 of triangles on a
  tetrahedral body (:ref:`uipc-activations`); a step that is not captured checks
  those of its :class:`~newton.Control` (a captured step cannot raise);
- the joints and joint properties :ref:`uipc-refused-joints` lists;
- springs of a negative rest length or stiffness or that join a particle to
  itself, and a negative particle-body attachment stiffness;
- a damping, drag or lift :ref:`uipc-damping` refuses;
- shape types without a triangulation, such as Gaussian shapes, a plane on a
  body (libuipc's half planes do not move), and a plane with a width but no
  length or a length but no width;
- with independent worlds, a moving global entity and an element between two
  worlds (:ref:`uipc-worlds`);
- a :attr:`~newton.Model.shape_contact_pairs` array assigned to the model
  that lists two shapes of one body, a shape that has no contact surface, or
  two shapes of different worlds that subscenes keep apart;
- more contact elements times worlds than the engine takes (:ref:`uipc-worlds`);
- under AL-IPC, what :ref:`uipc-al-ipc` lists; with proxies, BDF2 and AL-IPC.

:class:`ValueError` for an option out of range (:ref:`uipc-arguments`), for a
start in contact (:ref:`uipc-start`), for invalid elastic parameters or custom
``uipc:*`` attributes (:ref:`uipc-soft-bodies`, :ref:`uipc-cloth`,
:ref:`uipc-contact`), and for a dynamic body whose inertia is not positive
definite.

:meth:`~newton.solvers.SolverUIPC.notify_model_changed` checks the model again,
and builds the solve again, with the same refusals. A notification that raises
leaves the solver as it was: it keeps the solve it had, and its next steps go on
with it.

.. _uipc-not-read:

Inputs not read
---------------

The solver reads every input of Newton's model, state and control that its
features use. It takes these without reading them:

- the penalty contact parameters of shapes and particles: ``ke``, ``kf``,
  ``ka``, ``particle_cohesion`` and ``particle_adhesion``, since ``contact_kappa`` holds
  for every pair, and ``kd`` but with ``contact_damping="material"``;
- restitution (``shape_material_restitution``, ``soft_contact_restitution``),
  static friction above a kinetic friction of 0 (``shape_material_mu_static``;
  when ``shape_material_mu > 0`` on the default barrier pipeline it is read,
  :ref:`uipc-contact`, while ``contact_constitution="al-ipc"`` uses kinetic
  ``mu`` alone), and torsional and rolling friction
  (``shape_material_mu_torsional``, ``shape_material_mu_rolling``): its contact
  has no restitution, static friction requires a non-zero kinetic ``mu``, and
  its friction acts on the slip of its contact points, which a body's turn
  about a contact point does not slip. The solver warns once per coefficient,
  with :class:`~newton.NewtonWarning`, when it is built and at a
  ``SHAPE_PROPERTIES`` or ``MODEL_PROPERTIES`` notification after it, where a
  colliding shape or the particles set one of them to other than Newton's
  default (for ``shape_material_mu_static``, only when ``shape_material_mu`` is
  0); MJCF's default friction holds Newton's defaults and draws no warning;
- ``shape_gap``: not read, with no warning (the solver's ``contact_d_hat`` is
  its detection distance, and models authored for other solvers routinely set
  per-shape gaps);
- hydroelastic contact: the ``HYDROELASTIC`` shape flag and
  ``shape_material_kh``; such shapes take the barrier as every shape does;
- :attr:`~newton.Model.particle_radius` of cloth and tetrahedron vertices when
  ``contact_mesh_thickness`` is numeric (by default 0); pass
  ``contact_mesh_thickness="radius"`` to use ``particle_radius`` capped at a
  quarter of each connected mesh's shortest rest edge (:ref:`uipc-contact`);
- ``particle_max_velocity``: the solver does not clamp particle velocities;
- ``spring_control``, as Newton's other solvers;
- ``joint_target_mode``, whose gains act whatever it says, as in Newton's other
  maximal-coordinate solvers (on a distance joint a mode other than ``NONE`` is
  refused);
- ``joint_velocity_limit`` with ``joint_velocity_limits=False``;
- ``Control.joint_act``, which Newton's actuators add into ``joint_f``
  (:ref:`uipc-joints`);
- MuJoCo's ``eq_solref`` and ``eq_solimp`` of the equality rows, and a weld's
  ``torquescale`` beyond whether it is 0 (:ref:`uipc-equality`);
- the tendons' ``solreffriction`` and ``solimpfriction``, fixed and spatial; the
  solver warns once of a fixed tendon's, as of the contact coefficients above,
  where a tendon with a friction loss sets one to other than Newton's default.

.. _uipc-newton-tests:

Scores on the Newton test suite
-------------------------------

SolverUIPC's own tests (35 files in ``newton/tests/uipc/``) all pass under
Newton's test runner with ``--strict-warnings``, which turns every warning of
Newton's into an error. SolverUIPC is also registered in 39 multi-solver test
files in ``newton/tests/`` that run several solvers on one model—38 test
modules plus 55 registered example cases in ``test_examples.py``—in cases whose
names or classes' names hold ``_uipc`` or ``UIPC`` (``-k _uipc -k UIPC`` selects
them; ``test_tendon_state.py`` also runs SolverUIPC in its parameterized tendon
subtests). A case the solver cannot pass is an expected
failure, with its cause, in ``newton/tests/uipc/expected_failures.py``, which
holds one list per configuration of the solver's options, so that a case that
starts to pass fails the run; a case that a configuration cannot pass and that
costs too much to fail is skipped there, with its reason. A runner that builds
every SolverUIPC of these tests with more options, such as BDF2 or AL-IPC, sets
the environment variable ``NEWTON_UIPC_TEST_OPTIONS`` to them
(``integrator=bdf2``, ``contact_constitution=al-ipc``; unset, the defaults),
and the tests take that configuration's lists. libuipc-warp's
``tools/ci.sh gpu`` runs these cases with the defaults, the examples aside,
which its ``tools/ci.sh fork-examples`` runs.
``python -m newton.tests.uipc.suite_tables SUITE --write`` writes the tables
below from a run of every configuration. By default, and with every SolverUIPC
of those tests built with BDF2 or with AL-IPC:

.. BEGIN GENERATED: newton-scores (python -m newton.tests.uipc.suite_tables SUITE --write)

The cases of 39 test files, on CUDA. The 55 cases of ``test_examples.py`` run
Newton's examples in processes of their own, which the options do not reach:
they run by default only.

.. list-table::
   :header-rows: 1

   * - configuration
     - cases
     - pass
     - expected failure
     - unexpected success
     - failure
     - error
     - skipped
   * - default
     - 269
     - 250
     - 19
     - 0
     - 0
     - 0
     - 0
   * - ``integrator="bdf2"``
     - 214
     - 192
     - 22
     - 0
     - 0
     - 0
     - 0
   * - ``contact_constitution="al-ipc"``
     - 214
     - 160
     - 53
     - 0
     - 0
     - 0
     - 1

The cases that neither pass nor fail as expected:

.. list-table::
   :header-rows: 1
   :widths: 20 25 55

   * - configuration
     - outcome
     - cases
   * - ``contact_constitution="al-ipc"``
     - skipped: the fingers close inside the capsule, which AL-IPC's contact cannot reach: every
       step runs to newton_max_iterations
     - ``test_cable``: ``test_cable_kinematic_gripper_picks_capsule_uipc``

.. END GENERATED: newton-scores

The expected failures by cause, and the configurations in which each case fails
as expected:

.. BEGIN GENERATED: newton-causes (python -m newton.tests.uipc.suite_tables SUITE --write)

.. list-table::
   :header-rows: 1
   :widths: 40 20 40

   * - cause
     - configurations
     - cases
   * - the case asks for what AL-IPC does not take (contact damping, a moving surface, contact
       forces), which the solver refuses
     - ``contact_constitution="al-ipc"``
     - ``test_conveyor_forces``: ``test_backend_parity_uipc``, ``test_constant_speed_forward_uipc``,
       ``test_contact_data_consistency_uipc``, ``test_contact_loss_no_force_uipc``,
       ``test_curved_velocity_field_uipc``, ``test_differential_belts_rotate_uipc``,
       ``test_load_invariance_uipc``, ``test_long_running_stability_uipc``,
       ``test_multi_belt_handoff_uipc``, ``test_multi_belt_not_doubled_uipc``,
       ``test_reversed_speed_uipc``, ``test_rotated_belt_direction_uipc``,
       ``test_timestep_stability_uipc``, ``test_zero_speed_no_drift_uipc``;
       ``test_mesh_surface_velocity``: ``test_mesh_surface_velocity_moves_rigid_body_uipc``,
       ``test_normal_surface_velocity_does_not_affect_contact_uipc``; ``test_rigid_contact``:
       ``test_box_drop_contact_damping_uipc``; ``test_sensor_contact``: ``test_parallel_scenario``,
       ``test_stacking_friction``, ``test_stacking_scenario``; ``test_solver_observables``:
       ``test_native_solvers_follow_step_contacts_uipc``
   * - a joint is a penalty on an elastic affine body, which carries part of the load in the first
       step
     - all
     - ``test_parent_force``: ``test_apply_body_f_uipc``, ``test_parent_force_centrifugal_uipc``,
       ``test_parent_force_solver_observables_uipc``, ``test_parent_force_static_pendulum_uipc``
   * - a fixed joint holds its two frames together, as Newton defines it, where the test expects the
       frames' initial turn
     - all
     - ``test_cable``: ``test_cable_world_joint_attaches_rod_endpoint_uipc``
   * - a free axis lets the cable's top slide as a frictionless slider does, so the cable turns with
       its tilting anchor
     - all
     - ``test_cable``: ``test_cable_d6_joint_attaches_rod_endpoint_uipc``
   * - a CONNECT row is a penalty, as the solver's joints are, which does not bring the anchors back
       from the case's full start
     - all
     - ``test_equality_connect_constraint_with_sim_step``:
       ``test_connect_constraint_from_the_full_perturbation``
   * - the solver keeps a joint's drive on past bounds of no stiffness (it clamps the target into a
       limit that has one), where the test expects it off
     - all
     - ``test_joint_springs``:
       ``test_passive_spring_preload_and_drive_outside_limit_prismatic_uipc``,
       ``test_passive_spring_preload_and_drive_outside_limit_revolute_uipc``
   * - implicit Euler in the bodies' coordinates damps the swing
     - default, ``contact_constitution="al-ipc"``
     - ``test_physics_verification``: ``test_energy_conservation_uipc``
   * - the contact dissipates nothing but implicit Euler's numerical damping, and contact damping at
       Newton's ``kd`` does not settle the box either
     - default
     - ``test_rigid_contact``: ``test_box_drop_contact_damping_uipc``, ``test_box_drop_uipc``
   * - the barrier's contact is elastic and BDF2 hardly damps it: a struck body leaves too fast, or
       a dropped one still bounces when the test checks for rest
     - ``integrator="bdf2"``
     - ``test_collision_pipeline``: ``test_box_convex_hull_uipc``, ``test_mesh_convex_hull_uipc``,
       ``test_sphere_capsule_uipc``, ``test_sphere_cylinder_uipc``; ``test_heightfield``:
       ``test_heightfield_uniform_data_normalization_contract_uipc``; ``test_import_mjcf``:
       ``test_hfield_row_orientation_matches_mujoco_uipc``; ``test_rigid_contact``:
       ``test_shapes_on_plane_uipc``; ``test_sensor_contact``: ``test_stacking_scenario``
   * - BDF2 hardly damps an undamped spring or penalty loop, so the bodies are still swinging when
       the test checks for rest
     - ``integrator="bdf2"``
     - ``test_equality_connect_constraint_with_sim_step``: ``test_connect_constraint``;
       ``test_tendon_capstan``: ``test_simple_cable_gravity_balances_mass_load_uipc``
   * - the case turns AL-IPC's delay off (``newton_semi_implicit=False``), so a step ends after one
       Newton iteration, which does not converge a large turn of an affine body
     - ``contact_constitution="al-ipc"``
     - ``test_joint_drive``: ``test_joint_drive_revolute``
   * - AL-IPC pushes a pair that joins its active set out to ``d_hat``, far above the bound ``3.5 g
       dt^2`` of the case's step, so the body is thrown up at every landing
     - ``contact_constitution="al-ipc"``
     - ``test_cable``: ``test_two_layer_cable_pile_collision_uipc``; ``test_heightfield``:
       ``test_heightfield_uniform_data_normalization_contract_uipc``; ``test_hydroelastic``:
       ``test_stacked_primitive_cubes_hydroelastic_uipc_no_reduction``,
       ``test_stacked_small_mesh_cubes_hydroelastic_uipc``,
       ``test_stacked_small_primitive_cubes_hydroelastic_uipc``; ``test_import_mjcf``:
       ``test_hfield_constant_inline_data_matches_mujoco_uipc``,
       ``test_hfield_row_orientation_matches_mujoco_uipc``; ``test_mesh_backface``:
       ``test_sim_on_flat_heightfield``, ``test_sim_on_large_mesh``,
       ``test_sim_sphere_on_box_mesh``, ``test_sim_valley_sphere``; ``test_rigid_contact``:
       ``test_box_drop_uipc``, ``test_shapes_on_plane_uipc``; ``test_rigid_friction_ramp``:
       ``test_friction_ramp_uipc``, ``test_friction_stopping_distance_uipc``;
       ``test_shapes_no_bounce``: ``test_shapes_never_exceed_initial_z_uipc``
   * - the case moves a kinematic body of mass 0 by its twist alone and expects it to move inside
       the step, where the solver takes the poses written into the state
     - all
     - ``test_tendon_capstan``: ``test_frictionless_pinhole_equalizes_damped_tension_uipc``,
       ``test_tendon_damping_does_not_generate_compression_uipc``
   * - the case bounds a heavy pulley's travel below its exact value
     - all
     - ``test_tendon_capstan``: ``test_pulley_inertia_limit_locks_cable_travel_uipc``
   * - the overdamped dead-band limit spring approaches the bound monotonically from outside
       (rounding to the bound in float32), where the test asks for a length strictly inside
     - default, ``contact_constitution="al-ipc"``
     - ``test_fixed_tendon``: ``test_lower_tendon_limit_breach_from_above_uipc``,
       ``test_upper_tendon_limit_breach_from_below_uipc``
   * - the overdamped dead-band limit spring approaches the bound monotonically from outside
       (rounding to the bound in float32), where the test asks for a length strictly inside
     - default
     - ``test_fixed_tendon``: ``test_lower_tendon_limit_breach_from_below_uipc``,
       ``test_upper_tendon_limit_breach_from_above_uipc``

.. END GENERATED: newton-causes

Touching starts. The four stacked-cube cases of ``test_hydroelastic``, three of
``test_mesh_surface_velocity``, which start 1 cm inside the belt, and the
two-layer cable pile of ``test_cable``, whose capsules start 4e-9 m apart, pass
by default and under BDF2 since the solver moves such a start apart
(:ref:`uipc-start`). Under BDF2 the cable pile, which falls 68 mm and still
bounces when the test reads it after 1/3 s, ends at the upper edge of the test's
band (0.0528 m), where the same pile placed apart by hand passes or fails with
the rounding of its start: it is no listed failure, and it may pass.

Under BDF2 the barrier's contact shows what implicit Euler's damping hides. The
barrier is a potential and the solver adds no damping, so a converged impact is
elastic: three shape pairs of ``test_collision_pipeline`` (the sphere against
the capsule and against the cylinder, a box mesh against a convex hull) and the
box against the hull send the struck body off faster than the 5 m/s it was
struck at, which only a restitution below the mass ratio allows. In one
dimension, with these masses and the default ``d_hat``, the restitution is 0.25
under implicit Euler and 0.75 under BDF2 at the test's step of 1/600 s, and both
reach 1 as the step shrinks (0.57 and 0.95 at 1/2400 s); the solver's sphere
against the capsule bounces at 0.07, 0.26 and 0.61 under implicit Euler at
1/600, 1/2400 and 1/9600 s, so implicit Euler too breaks the test's bound at the
smallest step. For the same reason ``test_shapes_on_plane``, the sphere of
``test_heightfield`` and the height-field case of ``test_import_mjcf`` still
bounce when they are checked for rest. ``contact_damping`` is the solver's way
to make impacts lose energy (:ref:`uipc-contact-damping`). The energy test and
both box drops pass under BDF2, where their expected failures describe implicit
Euler; the joint-damping cases, the angular cases of ``test_body_force``, a rod
joint's ``joint_f`` and the friction stopping distance pass since the solver
predicts rigid bodies as rigid bodies under BDF2 and takes each step's friction
again at its end (:ref:`uipc-bdf2`, :ref:`uipc-friction-relags`).

Under AL-IPC the cases that need a body at rest under gravity are thrown up
again at every landing by the push-out to ``d_hat`` (:ref:`uipc-al-ipc`), which
libuipc's CUDA backend gives on the same scenes: ``test_shapes_on_plane`` (7.2
m/s at the end where 0.2 m/s is allowed), the sphere of ``test_heightfield``
(0.34 m up where 0.1 m is expected) and the two height-field probes of
``test_import_mjcf``, the friction ramp and stopping distance of
``test_rigid_friction_ramp`` (boxes hopping up to 1.8 cm), ``test_box_drop``,
the cable pile and the hydroelastic stacks. Their ``d_hat``, the default 1 cm or
the ramp's 5e-4 m, is 50 to 1000 times the bound ``3.5 g dt^2`` of their steps;
with a ``d_hat`` below it the height field's sphere rests at 0.1001 m, both
probes pass, all 25 cells of the ramp behave and the stopping distances are
within 0.5%, and the box drop and the cable pile pass. The exact spheres of
``test_shapes_on_plane`` still rebound there, from multipliers that six outer
updates leave at the impulse of their impact; with
``newton_semi_implicit_k_min=30`` as well every body of that case rests within 40 frames. AL-IPC refuses contact
damping, moving surfaces and ``CONTACT_F``. The kinematic gripper of
``test_cable`` is skipped: its massless fingers close 2 mm inside the capsule,
which AL-IPC's contact at ``d_hat`` cannot do, and every step from the grip on
runs to ``newton_max_iterations`` (46 minutes for the case). The box against
the hull passes under AL-IPC, whose pairs join only when they touch.

In ``test_fixed_tendon``, the spring-length case passes in every configuration;
the four limit-breach cases have an overdamped dead-band limit spring
(:math:`\zeta_{\mathrm{eff}} = 10`) with no interior restoring spring, so under
default implicit Euler the length approaches the bound monotonically from
outside (rounding to :math:`\pm 1.0` in float32, where the test asks for strict
:math:`-1 < L < 1`), while under BDF2 the backward-difference damping base dips
just inside and all four pass.

One feature has no multi-solver Newton test that sets it: MAS with independent
worlds (no multi-solver test sets ``pcg_preconditioner="mas"``). SolverUIPC's
own tests hold it to results, failing when it is broken: every independent
world under MAS takes the Newton and PCG iterations of the same world alone,
its positions within 1e-6 m, and fewer PCG iterations than with the
block-diagonal preconditioner (``test_uipc_worlds.py``).

Examples
--------

Newton's ``cloth_uipc`` example drapes a cloth over a pile of boxes, captures its
substeps in a CUDA graph and checks every substep's status:

.. code-block:: console

   python -m newton.examples cloth_uipc

Fifty-seven other examples take ``--solver uipc`` (58 examples in total
including ``cloth_uipc``, of which 55 are registered in ``test_examples.py``),
for example ``python -m newton.examples basic_pendulum --solver uipc``:

- rigid bodies and joints: ``basic_dzhanibekov``, ``basic_joints``,
  ``basic_mimic_joint``, ``basic_pendulum``, ``basic_shapes``, ``basic_urdf``,
  ``basic_heightfield``, ``basic_conveyor``, ``basic_conveyor_forces``,
  ``balance_bird``, ``domino_spiral``, ``newton_cradle``, ``pyramid``,
  ``adaptive_collision``, ``contacts_rj45_plug``, ``sensor_contact``,
  ``sensor_imu`` and ``vbd_rigid_rigid_contact``;
- robots: ``robot_cartpole``, ``robot_ur10``, ``robot_anymal_d``,
  ``robot_g1`` and ``robot_h1``;
- rods and cables: ``cable_initial_rest_pose``, ``cable_pile``,
  ``cable_plectoneme``, ``cable_y_junction``, ``cable_twist``,
  ``cable_bundle_hysteresis``, ``cable_bend_stiffness``,
  ``cable_bend_twist_analytic``, ``cable_michell_threshold``,
  ``cable_torsion_material_mapping``, ``cable_twist_buckling`` and
  ``cable_twist_transfer``;
- tendons: ``tendon_pulley``, ``tendon_pinhole``, ``tendon_capstan_friction``,
  ``tendon_mujoco_switch`` and ``tendon_3d_routing``;
- cloth: ``cloth_hanging``, ``cloth_bending``, ``cloth_franka``,
  ``cloth_rollers``, ``cloth_twist``, ``cloth_poker_cards``,
  ``cloth_stiff_material_hanging``, ``cloth_stiff_material_stretch``,
  ``vbd_gripper_soft_grid`` and ``vbd_gripper_soft_triangle``;
- soft bodies and mixed scenes: ``softbody_hanging``, ``softbody_franka``,
  ``softbody_dropping_to_cloth``, ``softbody_gift``, ``rigid_soft_contact``
  (also as the soft entry of its coupled mode), ``vbd_soft_rigid_contact`` and
  ``vbd_soft_rigid_mix_contact``.

With SolverUIPC they step without a CUDA graph, so that a step grows its contact
lists in place when they overflow and raises when it fails, and they skip
Newton's collision pipeline. Where an example would otherwise start bodies in
contact, on the ground or on each other, its SolverUIPC path either places them
apart (typically by 1 cm, the largest default ``d_hat``) or relies on
SolverUIPC's start separation (:ref:`uipc-start`).
Add ``--viewer null`` to run an example without a display.
