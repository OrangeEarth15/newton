# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""SolverUIPC's cases of Newton's multi-solver tests that are expected to fail, per configuration of its options.

Newton's tests that run several solvers on one model (``newton/tests/test_*.py``) register SolverUIPC cases, whose names
or classes' names hold ``_uipc`` or ``UIPC`` (``-k _uipc -k UIPC`` selects them). A runner may build every SolverUIPC of
those tests with options the test does not give (BDF2, AL-IPC contact) by adding them to the solver's constructor. The
environment variable ``NEWTON_UIPC_TEST_OPTIONS`` tells the tests which: comma-separated ``key=value`` items,
``integrator=bdf2`` or ``contact_constitution=al-ipc``; unset or empty, SolverUIPC's defaults. The variable does not
change the solver: whatever adds the options sets it.

``EXPECTED_FAILURES`` holds, per configuration, the cases that fail there, each with its cause (a key of ``CAUSES``, the
details in a comment), and ``SKIPPED`` the few that cannot pass in a configuration and cost too much to fail. A module
that registers one of them calls ``mark_expected_failures(__name__)`` after its registrations, which marks the cases of
the active configuration's lists as expected failures and skips: a case that starts to pass then fails the run, and a
case that fails in a configuration whose list does not name it fails as any case does. A configuration without a list of
its own takes the default's.

A case is ``module.Class.name``: the test module, the test class and the name the module registers (which may hold dots,
as an example's does), without the device suffix that ``add_function_test`` appends (``_cuda_0``). This module imports
nothing of Newton or Warp when it is loaded, so that tools can read the lists.
"""

import os
import re
import sys
import types
import unittest

OPTIONS_VARIABLE = "NEWTON_UIPC_TEST_OPTIONS"

# Why a case fails, as a phrase. The details of each case are in the comment above its entry.
CAUSES = {
    "al-ipc-refuses": "the case asks for what AL-IPC does not take (contact damping, a moving surface, contact "
    "forces), which the solver refuses",
    "joint-penalty": "a joint is a penalty on an elastic affine body, which carries part of the load in the first step",
    "fixed-joint-frames": "a fixed joint holds its two frames together, as Newton defines it, where the test expects "
    "the frames' initial turn",
    "d6-free-axis": "a free axis lets the cable's top slide as a frictionless slider does, so the cable turns with its "
    "tilting anchor",
    "connect-penalty": "a CONNECT row is a penalty, as the solver's joints are, which does not bring the anchors back "
    "from the case's full start",
    "drive-past-limit": "the solver keeps a joint's drive on past bounds of no stiffness (it clamps the target into a "
    "limit that has one), where the test expects it off",
    "implicit-euler": "implicit Euler in the bodies' coordinates damps the swing",
    "elastic-barrier": "the contact dissipates nothing but implicit Euler's numerical damping, and contact damping at "
    "Newton's `kd` does not settle the box either",
    "bdf2-elastic": "the barrier's contact is elastic and BDF2 hardly damps it: a struck body leaves too fast, or a "
    "dropped one still bounces when the test checks for rest",
    "bdf2-undamped": "BDF2 hardly damps an undamped spring or penalty loop, so the bodies are still swinging when the "
    "test checks for rest",
    "al-one-iteration": "the case turns AL-IPC's delay off (`newton_semi_implicit=False`), so a step ends after one "
    "Newton iteration, which does not converge a large turn of an affine body",
    "al-push-out": "AL-IPC pushes a pair that joins its active set out to `d_hat`, far above the bound `3.5 g dt^2` of "
    "the case's step, so the body is thrown up at every landing",
    "kinematic-twist": "the case moves a kinematic body of mass 0 by its twist alone and expects it to move inside the "
    "step, where the solver takes the poses written into the state",
    "pulley-inertia": "the case bounds a heavy pulley's travel below its exact value",
    "damped-deadband-limit": "the overdamped dead-band limit spring approaches the bound monotonically from outside "
    "(rounding to the bound in float32), where the test asks for a length strictly inside",
}

# Fails in every configuration: the solver refuses the model when it is built
_REFUSED: dict[str, str] = {}

# Fails in every configuration, by what the solver does
_BY_DESIGN = {
    # each case checks a rigid joint's force after one step; SolverUIPC's joint is a penalty on elastic affine bodies,
    # whose strain takes part of the load in the first steps: the static pendulum's hinge carries 94.34% of its weight
    # in the first step of 5 ms and the weight to 1e-4 from the sixth on, 98.96% in the first at body_kappa=1e10
    # ("A joint that looks soft is a body that strains" and "Parent wrenches and accelerations" in docs/solvers/uipc.rst)
    "test_parent_force.TestParentForce.test_parent_force_static_pendulum_uipc": "joint-penalty",
    "test_parent_force.TestParentForce.test_parent_force_solver_observables_uipc": "joint-penalty",
    "test_parent_force.TestParentForce.test_parent_force_centrifugal_uipc": "joint-penalty",
    "test_parent_force.TestParentForce.test_apply_body_f_uipc": "joint-penalty",
    # SolverUIPC's fixed joint holds its frames together, as Newton defines a fixed joint (eval_fk,
    # collapse_fixed_joints) and Featherstone, MuJoCo, XPBD, SemiImplicit and Kamino pull them there; the case measures
    # the turn from the frames' initial relative rotation, 90 degrees here, which SolverVBD keeps since it takes
    # model.body_q as the joints' rest pose
    "test_cable.TestCable.test_cable_world_joint_attaches_rod_endpoint_uipc": "fixed-joint-frames",
    # the cable's top slides along the anchor's tilting free X axis as a frictionless slider does (61 mm in 0.33 s,
    # where SolverVBD's ten iterations slide it 5 mm), so the hanging cable turns with the axis and its rotation about
    # the free Y axis relative to the anchor falls to 0.004 rad, under the 0.01 the case asks
    "test_cable.TestCable.test_cable_d6_joint_attaches_rod_endpoint_uipc": "d6-free-axis",
    # the full start puts the anchors up to 6.6 m apart, 3.7 m from the leaf joints' axes: the CONNECT rows' penalties,
    # as stiff as the leaf joints', tear revolute leaf joints or leave the bodies at another local minimum of the
    # anchors' distance, and 10 of the 60 rows are still off, by up to 7.4 m, after 2000 steps, where SolverMuJoCo
    # solves the row as a constraint; the class's own case starts from a tenth of it
    "test_equality_connect_constraint_with_sim_step.TestConnectConstraintJointUIPC."
    "test_connect_constraint_from_the_full_perturbation": "connect-penalty",
    # past a limit Featherstone and SemiImplicit switch the drive off, and the check expects that of bounds whose
    # limit_ke is 0; SolverUIPC clamps a drive's target into a limit that has a stiffness, as SolverVBD does, and keeps
    # the drive on past bounds of none ("Joints", Limits, in docs/solvers/uipc.rst)
    "test_joint_springs.TestJointSpringDynamics.test_passive_spring_preload_and_drive_outside_limit_revolute_uipc": (
        "drive-past-limit"
    ),
    "test_joint_springs.TestJointSpringDynamics.test_passive_spring_preload_and_drive_outside_limit_prismatic_uipc": (
        "drive-past-limit"
    ),
    # the two cases give a kinematic body of mass 0 a twist (body_qd) and expect the step to stretch the span at that
    # rate: SolverXPBD and SolverVBD advance kinematic bodies by their twist inside the step, where the tests' SolverUIPC
    # (kinematic_motion="jump") moves them only to the poses written into state_in, so nothing moves inside the step
    "test_tendon_capstan.TestTendonCapstan.test_frictionless_pinhole_equalizes_damped_tension_uipc": "kinematic-twist",
    "test_tendon_capstan.TestTendonCapstan.test_tendon_damping_does_not_generate_compression_uipc": "kinematic-twist",
    # the pulley of I / R^2 = 2500 kg under 1 kg and 3 kg weights (with their boxes' 1.7 kg each) accelerates the cable
    # at 2 g / 2507.5 = 7.8e-3 m/s^2 without slip, 7.0 mm of rim travel over the case's 80 frames; the case asks for
    # less than 5 mm, which SolverXPBD's compliant, relaxed iterations meet, and SolverUIPC's rim travels 7.04 mm
    "test_tendon_capstan.TestTendonCapstan.test_pulley_inertia_limit_locks_cable_travel_uipc": "pulley-inertia",
}

_ENERGY = "test_physics_verification.TestPhysicsVerification.test_energy_conservation_uipc"
_BOX_DROP = "test_rigid_contact.TestRigidContact.test_box_drop_uipc"
_BOX_DROP_DAMPED = "test_rigid_contact.TestRigidContact.test_box_drop_contact_damping_uipc"
_PIPELINE = "test_collision_pipeline.TestCollisionPipeline"

EXPECTED_FAILURES = {
    "default": {
        **_REFUSED,
        **_BY_DESIGN,
        # implicit Euler in the bodies' coordinates damps the swing, as it does a point on a rigid rod: 0.789% of the
        # energy in 2 s of steps of 3e-4 s, over the bound of 0.5%, in proportion to the step (0.437% in the joint
        # angle; the rest from bending the velocity back onto the circle at every step)
        _ENERGY: "implicit-euler",
        # IPC's contact dissipates nothing but implicit Euler's numerical damping (a box dropped flat rebounds with 0.25
        # of its speed at this step, 0.78 at a sixteenth of it), and after 1 s the box that landed on an edge of the
        # other is rolling off it at 1.05 m/s, over the bound of 1; at 32 substeps its roll ends sooner (0.17 m/s), as
        # with SolverMuJoCo (0.64 m/s). Newton's kd as contact damping, 100 N s/m per pair, absorbs 2e-4 of the speed
        # of these 1000 kg boxes per step: 1.12 m/s
        _BOX_DROP: "elastic-barrier",
        _BOX_DROP_DAMPED: "elastic-barrier",
        # MuJoCo's solreflimit="0.004 1", solimplimit="0.95 0.99 0.001" maps to a dead-band linear spring of
        # ke = 1.227e6 N/m and limit_kd = 9.817e3 N s/m (effective damping ratio zeta_eff = 10 on m_eff = 0.19635 kg)
        # with no interior spring (stiffness=0, damping=0): implicit Euler approaches the limit +-1 monotonically from
        # outside (|L| = 1 + 1.27e-12 from above and 1 + 1.22e-9 from below after 20 steps of 0.02 s, matching the 1D
        # recurrence 1 + 1.271e-12), rounding in float32 to +-1.0 where the test requires strict -1.0 < L < 1.0. Under
        # BDF2 the backward-difference damping base (4 L_n - L_{n-1})/3 dips slightly inside (-1, 1) so all four pass
        "test_fixed_tendon.TestFixedTendonUIPC.test_upper_tendon_limit_breach_from_above_uipc": "damped-deadband-limit",
        "test_fixed_tendon.TestFixedTendonUIPC.test_upper_tendon_limit_breach_from_below_uipc": "damped-deadband-limit",
        "test_fixed_tendon.TestFixedTendonUIPC.test_lower_tendon_limit_breach_from_below_uipc": "damped-deadband-limit",
        "test_fixed_tendon.TestFixedTendonUIPC.test_lower_tendon_limit_breach_from_above_uipc": "damped-deadband-limit",
    },
    # BDF2 keeps the pendulum's energy (within 0.005%) and ends the box drops' roll sooner (0.19 m/s), so those pass.
    # The barrier is a potential and the solver adds no damping: a converged impact is elastic, and BDF2 hardly damps
    # it. In one dimension, with these masses and the default d_hat, the restitution is 0.75 under BDF2 at the
    # pipeline's step of 1/600 s and reaches 1 as the step shrinks, as implicit Euler's does (0.25 at 1/600 s)
    "integrator=bdf2": {
        **_REFUSED,
        **_BY_DESIGN,
        # the struck body leaves at 6.97, 7.07 and 5.85 m/s, faster than the 5 m/s it was struck at, which only a
        # restitution below the mass ratio allows; the box against the hull leaves too fast before its twist is checked
        f"{_PIPELINE}.test_sphere_capsule_uipc": "bdf2-elastic",
        f"{_PIPELINE}.test_sphere_cylinder_uipc": "bdf2-elastic",
        f"{_PIPELINE}.test_mesh_convex_hull_uipc": "bdf2-elastic",
        f"{_PIPELINE}.test_box_convex_hull_uipc": "bdf2-elastic",
        # still bouncing when checked for rest: 1.29 m/s after 2 s (0.2 allowed); the height field's sphere 0.123 m up
        # (0.1 +- 0.02 expected) and the probe at (1.5, 1.5) 0.450 m up (below 0.3 expected), a ball dropped on the gap
        # barrier rebounding to about half of its drop at their step of 2 ms. Which of the bouncing probes is still in
        # the air when the case checks is a matter of phase: the constant-data probes are down at that moment
        "test_rigid_contact.TestRigidContact.test_shapes_on_plane_uipc": "bdf2-elastic",
        "test_heightfield.TestHeightfield.test_heightfield_uniform_data_normalization_contract_uipc": "bdf2-elastic",
        "test_import_mjcf.TestImportMjcfHeightfieldOrientation.test_hfield_row_orientation_matches_mujoco_uipc": (
            "bdf2-elastic"
        ),
        # 10 kg on a single span of 1000 N/m without damping, from its rest length: BDF2's recurrence (an implicit-Euler
        # first step) gives the span 29.0 N at the 300th step of 1/60 s, swinging between 6.5 and 189 N, as SolverUIPC
        # does (29.0 N); implicit Euler's numerical damping brings it to 96.9 N, within the case's 5% of m g = 98.1 N
        "test_tendon_capstan.TestTendonCapstan.test_simple_cable_gravity_balances_mass_load_uipc": "bdf2-undamped",
        # the rebounding box a (45 kg, 1.31 m/s up) strikes the falling box b (4 kg, 2.49 m/s down) within a step at
        # 0.25 s and throws it up at 3.74 m/s: b gains 27 J where a loses 15 J (implicit Euler: b leaves at 0.07 m/s and
        # both rest by 0.26 s; a Newton tolerance of 1e-5 m/s changes nothing). b rises 1 m and lands beside a, and
        # a's sensor reads 390 to 506 N over the last 10 steps against its weight of 441 N
        "test_sensor_contact.TestSensorContactUIPC.test_stacking_scenario": "bdf2-elastic",
        # the closed-loop penalty has no damping: from kinetic energy 7.4e4 after perturbation, implicit Euler damps it
        # to 1.6e-4 and 1.2e-6 by step 1000 (dt 2 ms), where BDF2 still holds 182 and 479 (1D linear oscillator at
        # omega*dt = 0.15: after 1000 steps E/E0 is 2.2e-10 under implicit Euler vs 0.76 under BDF2) so the anchors
        # still swing 5e-3 to 7e-2 m apart (5e-3 allowed)
        "test_equality_connect_constraint_with_sim_step.TestConnectConstraintJointUIPC.test_connect_constraint": (
            "bdf2-undamped"
        ),
    },
    # AL-IPC changes the contact only: the pendulum, which touches nothing, loses its energy as by default. A pair that
    # joins the active set leaves at about (d_hat - g) / dt, which libuipc's CUDA backend gives bit for bit on the same
    # scenes; with a d_hat below 3.5 g dt^2 the cases that need a body at rest pass. The box against the hull passes
    "contact_constitution=al-ipc": {
        **_REFUSED,
        **_BY_DESIGN,
        _ENERGY: "implicit-euler",
        # contact_damping="material", enable_surface_velocity=True and CONTACT_F are refused under AL-IPC (the third
        # surface-velocity case has no moving surface and passes)
        _BOX_DROP_DAMPED: "al-ipc-refuses",
        "test_mesh_surface_velocity.TestMeshSurfaceVelocity.test_mesh_surface_velocity_moves_rigid_body_uipc": (
            "al-ipc-refuses"
        ),
        "test_mesh_surface_velocity.TestMeshSurfaceVelocity.test_normal_surface_velocity_does_not_affect_contact_uipc": (
            "al-ipc-refuses"
        ),
        "test_solver_observables.TestContactObservableOwnership.test_native_solvers_follow_step_contacts_uipc": (
            "al-ipc-refuses"
        ),
        # the contact sensor sizes its contacts with get_max_contact_count(), the capacity of CONTACT_F's rows, which
        # raises ValueError under AL-IPC as the CONTACT_F request does
        "test_sensor_contact.TestSensorContactUIPC.test_stacking_scenario": "al-ipc-refuses",
        "test_sensor_contact.TestSensorContactUIPC.test_stacking_friction": "al-ipc-refuses",
        "test_sensor_contact.TestSensorContactUIPC.test_parallel_scenario": "al-ipc-refuses",
        # the force-based conveyor sizes contacts with get_max_contact_count() and reads CONTACT_F every substep, both
        # of which raise ValueError under AL-IPC
        "test_conveyor_forces.TestConveyorForcesUIPC.test_zero_speed_no_drift_uipc": "al-ipc-refuses",
        "test_conveyor_forces.TestConveyorForcesUIPC.test_constant_speed_forward_uipc": "al-ipc-refuses",
        "test_conveyor_forces.TestConveyorForcesUIPC.test_reversed_speed_uipc": "al-ipc-refuses",
        "test_conveyor_forces.TestConveyorForcesUIPC.test_rotated_belt_direction_uipc": "al-ipc-refuses",
        "test_conveyor_forces.TestConveyorForcesUIPC.test_curved_velocity_field_uipc": "al-ipc-refuses",
        "test_conveyor_forces.TestConveyorForcesUIPC.test_contact_loss_no_force_uipc": "al-ipc-refuses",
        "test_conveyor_forces.TestConveyorForcesUIPC.test_long_running_stability_uipc": "al-ipc-refuses",
        "test_conveyor_forces.TestConveyorForcesUIPC.test_multi_belt_handoff_uipc": "al-ipc-refuses",
        "test_conveyor_forces.TestConveyorForcesUIPC.test_multi_belt_not_doubled_uipc": "al-ipc-refuses",
        "test_conveyor_forces.TestConveyorForcesUIPC.test_differential_belts_rotate_uipc": "al-ipc-refuses",
        "test_conveyor_forces.TestConveyorForcesUIPC.test_load_invariance_uipc": "al-ipc-refuses",
        "test_conveyor_forces.TestConveyorForcesUIPC.test_timestep_stability_uipc": "al-ipc-refuses",
        "test_conveyor_forces.TestConveyorForcesUIPC.test_contact_data_consistency_uipc": "al-ipc-refuses",
        "test_conveyor_forces.TestConveyorForcesUIPC.test_backend_parity_uipc": "al-ipc-refuses",
        # thrown up by the push-out: d_hat 1 cm (the ramp's 5e-4 m) is 50 to 1000 times 3.5 g dt^2. shapes_on_plane
        # 7.2 m/s after 2 s (0.2 allowed); shapes_no_bounce hops to 2.19 m at step 140 (2.0 allowed, passes at d_hat
        # 1e-5 m); the height field's sphere 0.34 m up (0.1 expected) and both probes high; ramp boxes hopping up to
        # 1.8 cm; the box drop's lower box hopping up to 1.28-1.66 m/s; the cable pile's top layer at 0.134 m
        # (0.024 to 0.048 expected); the hydroelastic stacks 0.28 to 1.1 m up
        "test_rigid_contact.TestRigidContact.test_shapes_on_plane_uipc": "al-push-out",
        "test_shapes_no_bounce.TestShapesNoBounce.test_shapes_never_exceed_initial_z_uipc": "al-push-out",
        "test_heightfield.TestHeightfield.test_heightfield_uniform_data_normalization_contract_uipc": "al-push-out",
        "test_import_mjcf.TestImportMjcfHeightfieldOrientation.test_hfield_constant_inline_data_matches_mujoco_uipc": (
            "al-push-out"
        ),
        "test_import_mjcf.TestImportMjcfHeightfieldOrientation.test_hfield_row_orientation_matches_mujoco_uipc": (
            "al-push-out"
        ),
        "test_rigid_friction_ramp.TestRigidFrictionRamp.test_friction_ramp_uipc": "al-push-out",
        "test_rigid_friction_ramp.TestRigidFrictionStoppingDistance.test_friction_stopping_distance_uipc": "al-push-out",
        _BOX_DROP: "al-push-out",
        "test_cable.TestCable.test_two_layer_cable_pile_collision_uipc": "al-push-out",
        "test_hydroelastic.TestHydroelastic.test_stacked_mesh_cubes_hydroelastic_uipc": "al-push-out",
        "test_hydroelastic.TestHydroelastic.test_stacked_small_primitive_cubes_hydroelastic_uipc": "al-push-out",
        "test_hydroelastic.TestHydroelastic.test_stacked_small_mesh_cubes_hydroelastic_uipc": "al-push-out",
        "test_hydroelastic.TestHydroelastic.test_stacked_primitive_cubes_hydroelastic_uipc_no_reduction": "al-push-out",
        # the spheres ride the push-out, steps of 5 ms: a pair that joins the active set at the gap g leaves at
        # (d_hat - g) / dt (1.957 m/s from 0.21 mm, 1.113 m/s from 4.43 mm) and d_hat 1 cm is 12 times 3.5 g dt^2
        # (0.86 mm), so they still hop 4 to 7 cm at the end (z 0.121 to 0.154, 0.110 allowed) and the valley's sphere
        # hops off its bottom (x 0.048, 0.02 allowed). With d_hat 0.5 mm all four rest (z 0.1005, the valley's at x 0)
        "test_mesh_backface.TestTerrainSimulationUIPC.test_sim_sphere_on_box_mesh": "al-push-out",
        "test_mesh_backface.TestTerrainSimulationUIPC.test_sim_on_flat_heightfield": "al-push-out",
        "test_mesh_backface.TestTerrainSimulationUIPC.test_sim_on_large_mesh": "al-push-out",
        "test_mesh_backface.TestTerrainSimulationUIPC.test_sim_valley_sphere": "al-push-out",
        # the case asks for steps solved to the Newton tolerance with semi_implicit=False, which under AL-IPC sets
        # K_min to 1: AL-IPC's step ends on its progress weight, not on the tolerance (libuipc's advance_al and the
        # paper's Algorithm 1; differences-from-libuipc.md, "An AL-IPC step is not solved to the Newton tolerance"),
        # so a step takes one Newton iteration. The hinge turns 0.34 rad in the step, which one iteration of the
        # affine body's 12 coordinates does not converge: 19.39 rad/s (18.52 with libuipc's revolute joint) where
        # implicit Euler gives 34.06; at AL-IPC's default K_min of 6 the same step gives 34.056, as the barrier
        # pipeline's 34.057, and a turn of 0.01 rad converges in one iteration. The prismatic case is linear and passes
        "test_joint_drive.TestJointDriveUIPC.test_joint_drive_revolute": "al-one-iteration",
        # AL-IPC uses implicit Euler on the same overdamped dead-band limit spring as default (|L64| = 1 + 1.9e-13
        # after 20 steps with q = (+-1.15, -+0.15) and v = (+-0.5, -+0.5), identical to default), rounding in float32
        # to +-1.0 where the test asks for strict -1.0 < L < 1.0 (the two from-outside starts have q = (+-1.05, -+0.05)
        # and |L64| = 1 + 1.27e-12, whose float32 sum happens to round 1 ULP below 1.0 to +-0.99999994 and pass)
        "test_fixed_tendon.TestFixedTendonUIPC.test_upper_tendon_limit_breach_from_below_uipc": "damped-deadband-limit",
        "test_fixed_tendon.TestFixedTendonUIPC.test_lower_tendon_limit_breach_from_above_uipc": "damped-deadband-limit",
    },
}

# Skipped per configuration, each with its reason: a case that cannot pass there and costs too much to fail
SKIPPED = {
    "contact_constitution=al-ipc": {
        # the target is 2 mm narrower than the capsule, which AL-IPC's hard contact at d_hat cannot reach: from the grip
        # on, every step runs to newton_max_iterations, 46 minutes for the case
        "test_cable.TestCable.test_cable_kinematic_gripper_picks_capsule_uipc": "the fingers close inside the capsule, "
        "which AL-IPC's contact cannot reach: every step runs to newton_max_iterations",
    },
}

_DEVICE_SUFFIX = re.compile(r"_(?:cpu|cuda_\d+)")


def options() -> dict[str, str]:
    """The SolverUIPC options that ``NEWTON_UIPC_TEST_OPTIONS`` names, by key; empty for the defaults."""
    out = {}
    for item in (text.strip() for text in os.environ.get(OPTIONS_VARIABLE, "").split(",")):
        if not item:
            continue
        key, sep, value = item.partition("=")
        if not sep or not key.strip() or not value.strip():
            raise ValueError(f"{OPTIONS_VARIABLE}: '{item}' is no key=value item")
        out[key.strip()] = value.strip()
    return out


def configuration() -> str:
    """The configuration of SolverUIPC's options that the tests run in: ``"default"``, or the items of
    ``NEWTON_UIPC_TEST_OPTIONS`` ordered by key, ``"key=value,key=value"``."""
    given = options()
    return ",".join(f"{key}={given[key]}" for key in sorted(given)) or "default"


def expected_failures(config: str | None = None) -> dict[str, str]:
    """The cases expected to fail in ``config`` (default: the active configuration), each with its cause."""
    config = configuration() if config is None else config
    return EXPECTED_FAILURES.get(config, EXPECTED_FAILURES["default"])


def skipped(config: str | None = None) -> dict[str, str]:
    """The cases skipped in ``config`` (default: the active configuration), each with its reason."""
    config = configuration() if config is None else config
    return SKIPPED.get(config, {})


def _copy_function(func):
    """Return a distinct callable copy of ``func`` so ``unittest.expectedFailure`` does not mutate a function shared
    across subclasses (inheritance) or aliases."""
    if isinstance(func, types.FunctionType):
        copy = types.FunctionType(func.__code__, func.__globals__, func.__name__, func.__defaults__, func.__closure__)
        copy.__kwdefaults__ = func.__kwdefaults__
        copy.__dict__.update(func.__dict__)
        copy.__doc__ = func.__doc__
        copy.__qualname__ = func.__qualname__
        copy.__module__ = func.__module__
        copy.__annotations__ = dict(func.__annotations__)
        return copy

    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)

    wrapper.__name__ = getattr(func, "__name__", "wrapper")
    wrapper.__doc__ = getattr(func, "__doc__", None)
    return wrapper


def mark_expected_failures(module: str) -> None:
    """Mark the cases of ``module`` that the active configuration's lists name: expected failures, and skips.

    Call it with ``__name__`` after the module's last registration. A listed case that the module does not have raises
    ``LookupError`` when the module has CUDA test devices, on which every SolverUIPC case is registered; without them
    the cases that ``add_function_test`` registers per device are absent and nothing is checked.
    """
    from newton.tests.unittest_utils import get_cuda_test_devices  # noqa: PLC0415

    namespace = vars(sys.modules[module])
    name_of_module = module.rpartition(".")[2]
    marks = [(case, unittest.expectedFailure) for case in expected_failures()]
    marks += [(case, unittest.skip(f"under {configuration()}: {reason}")) for case, reason in skipped().items()]
    for case, mark in marks:
        file, class_name, name = case.split(".", 2)
        if file != name_of_module:
            continue
        cls = namespace.get(class_name)
        methods = (
            [m for m in dir(cls) if m == name or (m.startswith(name) and _DEVICE_SUFFIX.fullmatch(m[len(name) :]))]
            if isinstance(cls, type)
            else []
        )
        if not methods and get_cuda_test_devices():
            raise LookupError(
                f"{module} has no SolverUIPC case {class_name}.{name}, which the lists of the configuration "
                f"'{configuration()}' in newton/tests/uipc/expected_failures.py name; correct or remove the entry"
            )
        for method in methods:
            func = getattr(cls, method)
            if not getattr(func, "__unittest_skip__", False):  # a skipped case stays skipped
                if mark is unittest.expectedFailure:
                    func = _copy_function(func)
                setattr(cls, method, mark(func))
