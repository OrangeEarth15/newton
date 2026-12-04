# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example Sim Cloth Bending

This simulation demonstrates cloth bending behavior using the Vertex Block
Descent (VBD) integrator. A cloth mesh, initially curved, is dropped on
the ground. The cloth maintains its curved shape due to bending stiffness,
controlled by edge_ke and edge_kd parameters.

Success criteria:
- A bent sheet of cloth is dropping on the floor while maintaining its overall shape.

Runs:
- `python -m newton.examples cloth_bending`
- `python -m newton.examples cloth_bending --solver uipc`
"""

import numpy as np
import warp as wp
from pxr import Usd

import newton
import newton.examples
import newton.usd


class Example:
    def __init__(self, viewer, args):
        # setup simulation parameters first
        self.fps = 60
        self.frame_dt = 1.0 / self.fps

        self.sim_time = 0.0
        self.sim_substeps = 10
        self.sim_dt = self.frame_dt / self.sim_substeps

        self.iterations = 10

        self.viewer = viewer
        self.solver_type = getattr(args, "solver", "vbd")

        usd_stage = Usd.Stage.Open(newton.examples.get_asset("curvedSurface.usd"))
        usd_prim = usd_stage.GetPrimAtPath("/root/cloth")

        cloth_mesh = newton.usd.get_mesh(usd_prim)
        mesh_points = cloth_mesh.vertices
        mesh_indices = cloth_mesh.indices

        self.input_scale_factor = 1.0
        vertices = [wp.vec3(v) * self.input_scale_factor for v in mesh_points]
        self.faces = mesh_indices.reshape(-1, 3)

        builder = newton.ModelBuilder()

        contact_ke = 1.0e2
        contact_kd = 1.0e2
        contact_mu = 1.5
        builder.default_shape_cfg.ke = contact_ke
        builder.default_shape_cfg.kd = contact_kd
        builder.default_shape_cfg.mu = contact_mu
        builder.add_cloth_mesh(
            pos=wp.vec3(0.0, 0.0, 10.0),
            rot=wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi / 6.0),
            scale=1.0,
            vertices=vertices,
            indices=mesh_indices,
            vel=wp.vec3(0.0, 0.0, 0.0),
            density=0.02,
            tri_ke=5.0e1,
            tri_ka=5.0e1,
            tri_kd=5.0e0,
            edge_ke=1.0e1,
            edge_kd=1.0e1,
        )

        builder.color(include_bending=True)
        builder.add_ground_plane()

        self.model = builder.finalize()
        self.model.soft_contact_ke = contact_ke
        self.model.soft_contact_kd = contact_kd
        self.model.soft_contact_mu = contact_mu

        if self.solver_type == "uipc":
            # SolverUIPC finds its own contacts. Leave contact_damping at None: the model's soft_contact_kd = 100 on
            # this 0.166 kg sheet creates heavy bidirectional normal drag at landing that slows tipping into the stable
            # 4-corner rest state.
            self.collision_pipeline = None
            self.solver = newton.solvers.SolverUIPC(self.model)
        else:
            # The solver owns the collision pipeline: it runs rigid and particle-shape
            # detection itself at every step and writes soft self-contact results into
            # its own contacts buffer (solver.contacts).
            self.collision_pipeline = newton.CollisionPipeline(
                self.model,
                broad_phase="nxn",
                soft_contact_gap=0.1,
            )

            self.solver = newton.solvers.SolverVBD(
                self.model,
                iterations=self.iterations,
                particle_enable_self_contact=True,
                particle_self_contact_margin=0.2,
                particle_self_contact_gap=0.15,
                collision_pipeline=self.collision_pipeline,
            )

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()

        self.viewer.set_model(self.model)

        self.capture()

    def capture(self):
        # SolverUIPC steps eagerly: only an eager step grows its contact lists and raises when it fails
        if self.solver_type == "uipc":
            self.graph = None
            return
        with wp.ScopedCapture() as capture:
            self.simulate()
        self.graph = capture.graph

    def simulate(self):
        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()

            # apply forces to the model
            self.viewer.apply_forces(self.state_0)

            # detection runs inside step(): the solver owns the pipeline
            self.solver.step(self.state_0, self.state_1, self.control, None, self.sim_dt)

            # swap states
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()

    def test_final(self):
        # Test that particles have come to rest (lenient velocity threshold)
        newton.examples.test_particle_state(
            self.state_0,
            "particles have come close to a rest",
            lambda q, qd: max(abs(qd)) < 0.5,
        )

        initial_positions = self.model.particle_q.numpy()
        positions = self.state_0.particle_q.numpy()
        assert np.all(np.isfinite(positions)), "cloth particle positions contain non-finite values"

        # Check horizontal drift of the geometric centroid rather than individual rim vertices: the curved sheet
        # spans ~2.7 m and tips onto its 4-corner arch without overdamped contact.
        initial_centroid = initial_positions.mean(axis=0)
        final_centroid = positions.mean(axis=0)
        horizontal_drift = float(np.linalg.norm(final_centroid[:2] - initial_centroid[:2]))
        assert horizontal_drift < 5.0, (
            f"cloth centroid drifted too far horizontally: {horizontal_drift:.2f} m "
            f"(from {initial_centroid[:2]} to {final_centroid[:2]})"
        )

        # Test that the cloth reached and rests on the ground without penetrating or collapsing flat
        z_min = float(positions[:, 2].min())
        z_max = float(positions[:, 2].max())
        assert 0.0 <= z_min < 0.25, f"cloth is not resting on the ground: z_min = {z_min:.3f} m"
        assert z_max - z_min > 1.0, (
            f"cloth collapsed instead of keeping its curved shape: z_extent = {z_max - z_min:.3f} m"
        )

        # Test that mesh edges haven't stretched too much and interior bending angles stay near the curved rest shape
        edge_indices = self.model.edge_indices.numpy()
        assert len(edge_indices) > 0, "expected cloth mesh edges"
        rest_lengths = np.linalg.norm(
            initial_positions[edge_indices[:, 3]] - initial_positions[edge_indices[:, 2]], axis=1
        )
        current_lengths = np.linalg.norm(positions[edge_indices[:, 3]] - positions[edge_indices[:, 2]], axis=1)
        max_stretch_ratio = float(np.max(np.abs(current_lengths - rest_lengths) / rest_lengths))
        assert max_stretch_ratio < 0.05, (
            f"edges stretched too much from rest length: max stretch ratio = {max_stretch_ratio:.2%}"
        )

        interior = edge_indices[(edge_indices[:, 0] >= 0) & (edge_indices[:, 1] >= 0)]
        assert len(interior) > 0, "expected interior bending edges"

        def dihedral_angles(pts: np.ndarray) -> np.ndarray:
            e = pts[interior[:, 3]] - pts[interior[:, 2]]
            e_hat = e / np.linalg.norm(e, axis=1, keepdims=True)
            n1 = np.cross(pts[interior[:, 2]] - pts[interior[:, 0]], pts[interior[:, 3]] - pts[interior[:, 0]])
            n2 = np.cross(pts[interior[:, 3]] - pts[interior[:, 1]], pts[interior[:, 2]] - pts[interior[:, 1]])
            n1 = n1 / np.linalg.norm(n1, axis=1, keepdims=True)
            n2 = n2 / np.linalg.norm(n2, axis=1, keepdims=True)
            cos_a = np.clip(np.sum(n1 * n2, axis=1), -1.0, 1.0)
            sin_a = np.sum(np.cross(n1, n2) * e_hat, axis=1)
            return np.arctan2(sin_a, cos_a)

        angle_diff = dihedral_angles(positions) - dihedral_angles(initial_positions)
        max_angle_diff = float(np.max(np.abs(np.arctan2(np.sin(angle_diff), np.cos(angle_diff)))))
        assert max_angle_diff < 0.2, (
            f"bending angles diverged too far from rest curvature: max angle diff = {max_angle_diff:.3f} rad"
        )


if __name__ == "__main__":
    # Parse arguments and initialize viewer
    parser = newton.examples.create_parser()
    parser.add_argument("--solver", choices=["vbd", "uipc"], default="vbd", help="Cloth solver.")
    viewer, args = newton.examples.init(parser)

    # Create viewer and run
    newton.examples.run(Example(viewer, args), args)
