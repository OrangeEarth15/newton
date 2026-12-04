# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest
from itertools import product

import warp as wp

import newton
from newton import ModelFlags
from newton.solvers import SolverMuJoCo
from newton.tests.uipc.expected_failures import mark_expected_failures
from newton.tests.unittest_utils import MUJOCO_MODULES, requires


@requires(*MUJOCO_MODULES)
class TestJointDrive(unittest.TestCase):
    def compute_expected_velocity_outcome(
        self,
        world_id,
        g,
        dt,
        joint_type,
        free_axis,
        pos_targets,
        vel_targets,
        target_kes,
        target_kds,
        joint_qs,
        joint_qds,
        masses,
        inertias,
        implicit=False,
    ) -> float:
        pos_target = pos_targets[world_id]
        vel_target = vel_targets[world_id]
        ke = target_kes[world_id]
        kd = target_kds[world_id]
        q = joint_qs[world_id]
        qd = joint_qds[world_id]
        mass = masses[world_id]
        inertia = inertias[world_id]

        M = 0.0
        if joint_type == newton.JointType.PRISMATIC:
            M = mass
        elif joint_type == newton.JointType.REVOLUTE:
            M = inertia[free_axis][free_axis]
        else:
            print("unsupported joint type")

        pos_err = pos_target - q
        vel_err = vel_target - qd
        F = ke * pos_err + kd * vel_err

        F += M * g

        if implicit:
            # implicit Euler, which takes the drive at the end of the step, at q + dt qdNew and qdNew:
            # M (qdNew - qd) / dt = ke (pos_target - q - dt qdNew) + kd (vel_target - qdNew) + M g
            return (M * qd / dt + ke * pos_err + kd * vel_target + M * g) / (M / dt + ke * dt + kd)

        qdNew = qd + F * dt / M
        return qdNew

    @staticmethod
    def _delta(expected, implicit):
        """The tolerance of a velocity after one step: 1e-4, and with SolverUIPC 5e-3 of it. SolverUIPC turns its
        near-rigid affine body along a straight line in its 12 coordinates and back onto the rotations, which adds a
        term of order (omega dt)^3 to a step (test_drives_are_implicit_euler in newton/tests/uipc/test_uuipc_joints.py):
        the revolute joints here turn by 0.34 rad and 0.56 rad in a step, and end it 1.9e-4 and 2.2e-3 of their
        velocity short of implicit Euler's."""
        return max(1.0e-4, 5.0e-3 * abs(expected)) if implicit else 1.0e-4

    def run_test_joint_drive_no_limits(
        self, is_prismatic: bool, world_up_axis: int, joint_motion_axis: int, solver_name: str = "mujoco"
    ):
        g = 0.0
        if is_prismatic and world_up_axis == joint_motion_axis:
            g = 5.0

        dt = 0.01

        joint_type = newton.JointType.PRISMATIC
        if is_prismatic:
            joint_type = newton.JointType.PRISMATIC
        else:
            joint_type = newton.JointType.REVOLUTE

        nb_worlds = 2
        body_masses = [10.0, 20.0]
        body_coms = [wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 0.0)]
        body_inertias = [
            wp.mat33(4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 4.0),
            wp.mat33(8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0),
        ]
        joint_start_positions = [100.0, 205.0]
        joint_start_velocities = [10.0, 25.0]
        joint_pos_targets = [200.0, 300.0]
        joint_vel_targets = [0.0, 0.0]
        joint_drive_stiffnesses = [100.0, 200.0]
        joint_drive_dampings = [10.0, 20.0]

        gravity_vector = tuple(component * g for component in newton.Axis.from_any(world_up_axis).to_vector())
        main_builder = newton.ModelBuilder(gravity=gravity_vector, up_axis=world_up_axis)
        for i in range(0, nb_worlds):
            body_mass = body_masses[i]
            body_com = body_coms[i]
            body_inertia = body_inertias[i]
            drive_stiffness = joint_drive_stiffnesses[i]
            joint_pos_target = joint_pos_targets[i]
            joint_vel_target = joint_vel_targets[i]
            joint_drive_damping = joint_drive_dampings[i]
            joint_start_position = joint_start_positions[i]
            joint_start_velocity = joint_start_velocities[i]

            # Create a single body jointed to the world with a prismatic joint
            # Make sure that we use the mass properties specified here by setting shape density to 0.0
            world_builder = newton.ModelBuilder(gravity=gravity_vector, up_axis=world_up_axis)
            bodyIndex = world_builder.add_link(mass=body_mass, inertia=body_inertia, com=body_com)
            world_builder.add_shape_sphere(
                radius=1.0, body=bodyIndex, cfg=newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False)
            )
            if is_prismatic:
                world_builder.add_joint_prismatic(
                    axis=joint_motion_axis,
                    parent=-1,
                    child=bodyIndex,
                    target_q=joint_pos_target,
                    target_qd=joint_vel_target,
                    target_ke=drive_stiffness,
                    target_kd=joint_drive_damping,
                    armature=0.0,
                    effort_limit=1000000000000.0,
                    velocity_limit=100000000000000000.0,
                    friction=0.0,
                    actuator_mode=newton.JointTargetMode.POSITION_VELOCITY,
                )
            else:
                world_builder.add_joint_revolute(
                    axis=joint_motion_axis,
                    parent=-1,
                    child=bodyIndex,
                    target_q=joint_pos_target,
                    target_qd=joint_vel_target,
                    target_ke=drive_stiffness,
                    target_kd=joint_drive_damping,
                    armature=0.0,
                    effort_limit=1000000000000.0,
                    velocity_limit=100000000000000000.0,
                    friction=0.0,
                    actuator_mode=newton.JointTargetMode.POSITION_VELOCITY,
                )

            # Add the joint to an articulation
            world_builder.add_articulation([0])

            main_builder.add_world(world_builder)

            # Set the start pos and vel of the dof.
            main_builder.joint_q[i] = joint_start_position
            main_builder.joint_qd[i] = joint_start_velocity

        # Create the MujocoSolver instance
        model = main_builder.finalize()
        state_in = model.state()
        state_out = model.state()
        control = model.control()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()
        collision_pipeline.collide(state_in, contacts)
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
        implicit = solver_name == "uipc"
        if implicit:
            # converged to the solve's round-off, so that the velocity is the step's own (the defaults end the Newton
            # loop on an update below 0.1 rad/s per step, as "Tolerances" in docs/solvers/uipc.rst describes)
            solver = newton.solvers.SolverUIPC(
                model,
                newton.solvers.SolverUIPC.Config(
                    newton_velocity_tolerance=1e-6,
                    newton_transrate_tolerance=1e-6,
                    pcg_tolerance=1e-12,
                    newton_semi_implicit=False,
                ),
            )
        else:
            solver = SolverMuJoCo(
                model, iterations=1, ls_iterations=1, disable_contacts=True, use_mujoco_cpu=False, integrator="euler"
            )

        # Compute the expected velocity outcome after a single sim step.
        vNew = [0.0] * nb_worlds
        for i in range(0, nb_worlds):
            vNew[i] = self.compute_expected_velocity_outcome(
                world_id=i,
                g=g,
                dt=dt,
                joint_type=joint_type,
                free_axis=joint_motion_axis,
                pos_targets=joint_pos_targets,
                vel_targets=[0.0, 0.0],
                target_kes=joint_drive_stiffnesses,
                target_kds=joint_drive_dampings,
                joint_qs=joint_start_positions,
                joint_qds=joint_start_velocities,
                masses=body_masses,
                inertias=body_inertias,
                implicit=implicit,
            )

        # Perform 1 sim step.
        solver.step(state_in=state_in, state_out=state_out, contacts=contacts, control=control, dt=dt)
        for i in range(0, nb_worlds):
            self.assertAlmostEqual(vNew[i], state_out.joint_qd.numpy()[i], delta=self._delta(vNew[i], implicit))
        state_in, state_out = state_out, state_in

        #########################

        # Update the stiffness and damping values and reset to start state stored in model.joint_q and model.joint_qd
        joint_drive_stiffnesses[0] *= 2.0
        joint_drive_stiffnesses[1] *= 2.5
        joint_drive_dampings[0] *= 2.75
        joint_drive_dampings[1] *= 3.5
        model.joint_target_ke.assign(joint_drive_stiffnesses)
        model.joint_target_kd.assign(joint_drive_dampings)
        state_in.joint_q.assign(joint_start_positions)
        state_in.joint_qd.assign(joint_start_velocities)
        control.joint_target_q.assign(joint_pos_targets)
        control.joint_target_qd.assign(joint_vel_targets)
        newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)

        # Recompute the expected velocity outcomes
        for i in range(0, nb_worlds):
            vNew[i] = self.compute_expected_velocity_outcome(
                world_id=i,
                g=g,
                dt=dt,
                joint_type=joint_type,
                free_axis=joint_motion_axis,
                pos_targets=joint_pos_targets,
                vel_targets=[0.0, 0.0],
                target_kes=joint_drive_stiffnesses,
                target_kds=joint_drive_dampings,
                joint_qs=joint_start_positions,
                joint_qds=joint_start_velocities,
                masses=body_masses,
                inertias=body_inertias,
                implicit=implicit,
            )

        # Run a sim step with the new values of ke and kd
        solver.notify_model_changed(ModelFlags.JOINT_DOF_PROPERTIES)
        solver.step(state_in=state_in, state_out=state_out, contacts=contacts, control=control, dt=dt)
        for i in range(0, nb_worlds):
            self.assertAlmostEqual(vNew[i], state_out.joint_qd.numpy()[i], delta=self._delta(vNew[i], implicit))
        state_in, state_out = state_out, state_in

        ################################
        # Change to velocity control and reset to start state
        joint_vel_targets = [20.0, 300.0]
        joint_drive_stiffnesses = [0.0, 0.0]
        joint_drive_dampings = [10.0, 20.0]
        joint_start_positions = [0.0, 0.0]
        joint_start_velocities = [0.0, 0.0]

        model.joint_target_ke.assign(joint_drive_stiffnesses)
        model.joint_target_kd.assign(joint_drive_dampings)
        control.joint_target_qd.assign(joint_vel_targets)
        state_in.joint_q.assign(joint_start_positions)
        state_in.joint_qd.assign(joint_start_velocities)
        newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)

        # Recompute the expected velocity outcomes
        for i in range(0, nb_worlds):
            vNew[i] = self.compute_expected_velocity_outcome(
                world_id=i,
                g=g,
                dt=dt,
                joint_type=joint_type,
                free_axis=joint_motion_axis,
                pos_targets=[0.0, 0.0],
                vel_targets=joint_vel_targets,
                target_kes=joint_drive_stiffnesses,
                target_kds=joint_drive_dampings,
                joint_qs=joint_start_positions,
                joint_qds=joint_start_velocities,
                masses=body_masses,
                inertias=body_inertias,
                implicit=implicit,
            )

        # Run a sim step with the new drive type
        solver.notify_model_changed(ModelFlags.JOINT_DOF_PROPERTIES)
        solver.step(state_in=state_in, state_out=state_out, contacts=contacts, control=control, dt=dt)
        for i in range(0, nb_worlds):
            self.assertAlmostEqual(vNew[i], state_out.joint_qd.numpy()[i], delta=self._delta(vNew[i], implicit))
        state_in, state_out = state_out, state_in

        ################################

        # Now run again with no control (zero stiffness/damping) and reset back to the start state.

        joint_drive_stiffnesses = [0.0, 0.0]
        joint_drive_dampings = [0.0, 0.0]
        model.joint_target_ke.assign(joint_drive_stiffnesses)
        model.joint_target_kd.assign(joint_drive_dampings)

        state_in.joint_q.assign(joint_start_positions)
        state_in.joint_qd.assign(joint_start_velocities)
        newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)

        # Recompute the expected velocity outcomes
        for i in range(0, nb_worlds):
            vNew[i] = self.compute_expected_velocity_outcome(
                world_id=i,
                g=g,
                dt=dt,
                joint_type=joint_type,
                free_axis=joint_motion_axis,
                pos_targets=[0.0, 0.0],
                vel_targets=[0.0, 0.0],
                target_kes=joint_drive_stiffnesses,
                target_kds=joint_drive_dampings,
                joint_qs=joint_start_positions,
                joint_qds=joint_start_velocities,
                masses=body_masses,
                inertias=body_inertias,
                implicit=implicit,
            )

        # Run a sim step with the new drive type
        solver.notify_model_changed(ModelFlags.JOINT_DOF_PROPERTIES)
        solver.step(state_in=state_in, state_out=state_out, contacts=contacts, control=control, dt=dt)
        for i in range(0, nb_worlds):
            self.assertAlmostEqual(vNew[i], state_out.joint_qd.numpy()[i], delta=self._delta(vNew[i], implicit))

    def test_joint_drive_prismatic_upX_motionX(self):
        self.run_test_joint_drive_no_limits(True, 0, 0)

    def test_joint_drive_prismatic_upX_motionY(self):
        self.run_test_joint_drive_no_limits(True, 0, 1)

    def test_joint_drive_prismatic_upX_motionZ(self):
        self.run_test_joint_drive_no_limits(True, 0, 2)

    def test_joint_drive_prismatic_upY_motionX(self):
        self.run_test_joint_drive_no_limits(True, 1, 0)

    def test_joint_drive_prismatic_upY_motionY(self):
        self.run_test_joint_drive_no_limits(True, 1, 1)

    def test_joint_drive_prismatic_upY_motionZ(self):
        self.run_test_joint_drive_no_limits(True, 1, 2)

    def test_joint_drive_prismatic_upZ_motionX(self):
        self.run_test_joint_drive_no_limits(True, 2, 0)

    def test_joint_drive_prismatic_upZ_motionY(self):
        self.run_test_joint_drive_no_limits(True, 2, 1)

    def test_joint_drive_prismatic_upZ_motionZ(self):
        self.run_test_joint_drive_no_limits(True, 2, 2)

    def test_joint_drive_revolute_upX_motionX(self):
        self.run_test_joint_drive_no_limits(False, 0, 0)

    def test_joint_drive_revolute_upX_motionY(self):
        self.run_test_joint_drive_no_limits(False, 0, 1)

    def test_joint_drive_revolute_upX_motionZ(self):
        self.run_test_joint_drive_no_limits(False, 0, 2)

    def test_joint_drive_revolute_upY_motionX(self):
        self.run_test_joint_drive_no_limits(False, 1, 0)

    def test_joint_drive_revolute_upY_motionY(self):
        self.run_test_joint_drive_no_limits(False, 1, 1)

    def test_joint_drive_revolute_upY_motionZ(self):
        self.run_test_joint_drive_no_limits(False, 1, 2)

    def test_joint_drive_revolute_upZ_motionX(self):
        self.run_test_joint_drive_no_limits(False, 2, 0)

    def test_joint_drive_revolute_upZ_motionY(self):
        self.run_test_joint_drive_no_limits(False, 2, 1)

    def test_joint_drive_revolute_upZ_motionZ(self):
        self.run_test_joint_drive_no_limits(False, 2, 2)


@requires("uipc_warp")
@unittest.skipUnless(wp.is_cuda_available(), "SolverUIPC runs on CUDA devices only")
class TestJointDriveUIPC(unittest.TestCase):
    """The drive checks of :class:`TestJointDrive` with SolverUIPC.

    SolverUIPC's drive is exact for implicit Euler (docs/solvers/uipc.rst > "Joints"), so the expected velocity is that
    of implicit Euler, not MuJoCo's explicit force. The joints start 100 m and 100 rad from their zero, so the checks
    also cover a prismatic joint far from the origin and a revolute joint's angle many turns away.
    """

    compute_expected_velocity_outcome = TestJointDrive.compute_expected_velocity_outcome
    run_test_joint_drive_no_limits = TestJointDrive.run_test_joint_drive_no_limits
    _delta = staticmethod(TestJointDrive._delta)

    def test_joint_drive_prismatic(self):
        for up, motion in product(range(3), range(3)):
            with self.subTest(up=up, motion=motion):
                self.run_test_joint_drive_no_limits(True, up, motion, solver_name="uipc")

    def test_joint_drive_revolute(self):
        for up, motion in product(range(3), range(3)):
            with self.subTest(up=up, motion=motion):
                self.run_test_joint_drive_no_limits(False, up, motion, solver_name="uipc")


mark_expected_failures(__name__)


if __name__ == "__main__":
    unittest.main(verbosity=2)
