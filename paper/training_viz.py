# """
# training_viz.py — Live 3D PyVista visualisation driven by the training loop.

# Reuses the scene-building and rendering logic from realtime_viz.py but
# exposes a step-by-step API so train.py controls the episode lifecycle.

# Usage in train.py:
#     viz = TrainingViz(env, update_every=5)
#     viz.on_episode_start()
#     for step in range(max_steps):
#         ...
#         viz.on_step(step, ep, ep_return, info)
#     viz.on_episode_end()
# """

# import numpy as np
# import pyvista as pv
# import matplotlib.pyplot as plt
# from gaussian_puff_env import GaussianPuffEnv, SphereObstacle, CuboidObstacle


# # ── Colour palette (same as realtime_viz.py) ─────────────────────────────────

# COLOURS = {
#     "bg":           "white",
#     "domain_wire":  "#d0d0d0",
#     "ground_wire":  "#e8e8e8",
#     "sphere_fixed": "#7eaec1",
#     "sphere_rand":  "#b5c9a8",
#     "cuboid_fixed": "#c9a87e",
#     "cuboid_rand":  "#c1a0d0",
#     "obs_edge":     "#555555",
#     "drone_body":   "#1a1a1a",
#     "drone_x":      "#cc0000",
#     "drone_y":      "#00aa00",
#     "drone_z":      "#0044cc",
#     "trail":        "#2166ac",
#     "source":       "#22cc44",
#     "source_edge":  "#111111",
#     "wind_arrow":   "#00b8d4",
#     "puff_young":   "#ffe066",
#     "mle_est":      "#ff8800",
# }


# def viridis_rgba(age_norm):
#     intensity = 1.0 - age_norm
#     colors = plt.cm.viridis(intensity)
#     colors[:, 3] = np.clip(intensity, 0.1, 0.8)
#     return (colors * 255).astype(np.uint8)


# # ── Training Visualiser ──────────────────────────────────────────────────────

# class TrainingViz:
#     """Live 3D window updated step-by-step from the training loop."""

#     def __init__(
#         self,
#         env: GaussianPuffEnv,
#         info_map_obj = None,      
#         update_every: int = 5,
#         show_slice: bool = False,
#         show_info_map: bool = True,
#     ):
#         self.env = env
#         self.info_map_obj = info_map_obj  
#         self.update_every = update_every
#         self.show_slice = show_slice
#         self.show_info_map = show_info_map

#         self.positions = []
#         self._step_idx = 0
#         self._ep = 0
#         self._ep_return = 0.0
#         self._closed = False

#         # ── 3D plotter ───────────────────────────────────────────
#         self.plotter = pv.Plotter(window_size=(1200, 900))
#         self.plotter.set_background(COLOURS["bg"])
#         self.plotter.add_axes(
#             color="black", line_width=2,
#             x_color=COLOURS["drone_x"],
#             y_color=COLOURS["drone_y"],
#             z_color=COLOURS["drone_z"],
#         )
#         self.plotter.add_text(
#             "", position="upper_left",
#             font_size=9, color="black",
#             font="courier", name="info_text",
#         )
#         self._build_static_scene()
#         self.plotter.show(interactive_update=True)

#         # ── Optional 2D slice panel ──────────────────────────────
#         self._fig = None
#         self._ax_conc = None
#         if self.show_slice:
#             self._fig, self._ax_conc = plt.subplots(1, 1, figsize=(8, 5))
#             plt.ion()
#             plt.show(block=False)

#         # (Removed EMGR info map visualization)

#     # (Removed EMGR info map visualization)

#     # ── Static scene (domain box, ground, obstacles) ─────────────────

#     def _build_static_scene(self):
#         e = self.env
#         bounds = [e.DOMAIN_MIN[0], e.DOMAIN_MAX[0],
#                   e.DOMAIN_MIN[1], e.DOMAIN_MAX[1],
#                   e.DOMAIN_MIN[2], e.DOMAIN_MAX[2]]
#         self.plotter.add_mesh(
#             pv.Box(bounds), style="wireframe",
#             color=COLOURS["domain_wire"], line_width=1, opacity=0.4)

#         cx = (e.DOMAIN_MIN[0] + e.DOMAIN_MAX[0]) / 2
#         cy = (e.DOMAIN_MIN[1] + e.DOMAIN_MAX[1]) / 2
#         ground = pv.Plane(
#             center=[cx, cy, e.DOMAIN_MIN[2]], direction=(0, 0, 1),
#             i_size=e.DOMAIN_MAX[0] - e.DOMAIN_MIN[0],
#             j_size=e.DOMAIN_MAX[1] - e.DOMAIN_MIN[1],
#             i_resolution=16, j_resolution=8,
#         )
#         self.plotter.add_mesh(
#             ground, style="wireframe",
#             color=COLOURS["ground_wire"], line_width=0.5, opacity=0.15)

#     def _draw_obstacles(self):
#         """Draw obstacles (called on episode start since they change per episode)."""
#         # Remove old obstacle actors
#         for name in list(self.plotter.actors.keys()):
#             if name.startswith("obs_"):
#                 self.plotter.remove_actor(name)

#         e = self.env
#         n_fixed = len(e.FIXED_OBSTACLES)
#         for idx, obs in enumerate(e.obstacles):
#             is_fixed = idx < n_fixed
#             name = f"obs_{idx}"
#             if isinstance(obs, SphereObstacle):
#                 colour = COLOURS["sphere_fixed"] if is_fixed else COLOURS["sphere_rand"]
#                 mesh = pv.Sphere(radius=obs.radius, center=obs.center,
#                                  theta_resolution=32, phi_resolution=32)
#                 self.plotter.add_mesh(
#                     mesh, color=colour, opacity=0.35, smooth_shading=True, name=name)
#                 self.plotter.add_mesh(
#                     mesh, style="wireframe",
#                     color=COLOURS["obs_edge"], line_width=0.4, opacity=0.15,
#                     name=f"{name}_wire")
#             elif isinstance(obs, CuboidObstacle):
#                 colour = COLOURS["cuboid_fixed"] if is_fixed else COLOURS["cuboid_rand"]
#                 c, h = obs.center, obs.half_extents
#                 bnds = [c[0]-h[0], c[0]+h[0],
#                         c[1]-h[1], c[1]+h[1],
#                         c[2]-h[2], c[2]+h[2]]
#                 mesh = pv.Cube(bounds=bnds)
#                 self.plotter.add_mesh(mesh, color=colour, opacity=0.35, name=name)
#                 self.plotter.add_mesh(
#                     mesh, style="wireframe",
#                     color=COLOURS["obs_edge"], line_width=0.6, opacity=0.2,
#                     name=f"{name}_wire")

#     # ── Star mesh for source ─────────────────────────────────────────

#     def _create_star_mesh(self, center, size=4.0):
#         mesh = pv.Sphere(radius=size * 0.35, center=center)
#         for d in [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]:
#             offset = np.array(d) * (size * 0.45)
#             cone = pv.Cone(center=center+offset, direction=d,
#                            height=size*0.9, radius=size*0.35)
#             mesh = mesh + cone
#         return mesh

#     # ── Wind vane ────────────────────────────────────────────────────

#     def _update_wind_vane(self):
#         self.plotter.remove_actor("wind_arrows")
#         wx, wy, wz, _ = self.env.fluid_sim.wind_model.get_wind(self.env.t)
#         w = np.array([wx, wy, wz])
#         speed = np.linalg.norm(w)
#         if speed < 0.1:
#             return
#         anchor = np.array([
#             self.env.DOMAIN_MAX[0] / 2,
#             self.env.DOMAIN_MAX[1] - 20,
#             self.env.DOMAIN_MAX[2] - 10,
#         ])
#         direction = w / speed
#         length = min(speed * 4, 25)
#         arr = pv.Arrow(
#             start=anchor - direction * (length / 2),
#             direction=direction, scale=length,
#             shaft_radius=0.08, tip_radius=0.25,
#         )
#         self.plotter.add_mesh(
#             arr, color=COLOURS["wind_arrow"], opacity=0.55,
#             name="wind_arrows", smooth_shading=True, show_scalar_bar=False,
#         )

#     # ── Dynamic scene update ─────────────────────────────────────────

#     def _update_scene(self, info: dict):
#         env = self.env
#         p, v = env.p, env.v
#         v_norm = np.linalg.norm(v)

#         # Puff particles
#         positions, ages = env.fluid_sim.get_puff_data()
#         self.plotter.remove_actor("puffs")
#         self.plotter.remove_actor("puffs_core")

#         if len(positions) > 0:
#             max_age = max(ages.max(), 1.0)
#             age_norm = ages / max_age
#             max_kd = max(env.fluid_sim.K_D_X, env.fluid_sim.K_D_Y, env.fluid_sim.K_D_Z)
#             sigmas = np.sqrt(env.fluid_sim.sigma_0**2 + 2.0 * max_kd * ages)
#             # Use starting size for all puffs, but increase size for better visibility
#             median_size = max(int(env.fluid_sim.sigma_0 * 6), 8)
#             rgba = viridis_rgba(age_norm)

#             cloud = pv.PolyData(positions)
#             cloud["rgba"] = rgba
#             self.plotter.add_mesh(
#                 cloud, scalars="rgba", rgba=True,
#                 render_points_as_spheres=True, point_size=median_size,
#                 name="puffs", show_scalar_bar=False,
#             )

#             young = age_norm < 0.15
#             if young.any():
#                 self.plotter.add_mesh(
#                     pv.PolyData(positions[young]),
#                     color=COLOURS["puff_young"],
#                     render_points_as_spheres=True,
#                     point_size=6, opacity=0.9,
#                     name="puffs_core", show_scalar_bar=False,
#                 )

#         # Source star
#         star = self._create_star_mesh(env.theta, size=4.0)
#         self.plotter.add_mesh(
#             star, color=COLOURS["source"], opacity=1.0,
#             smooth_shading=True, specular=0.5, name="source",
#         )
#         self.plotter.add_mesh(
#             star, style="wireframe", color=COLOURS["source_edge"],
#             line_width=0.8, opacity=0.35, name="source_edge",
#         )

#         # Drone body + axes
#         self.plotter.add_mesh(
#             pv.Sphere(radius=1.5, center=p),
#             color=COLOURS["drone_body"], opacity=1.0,
#             smooth_shading=True, specular=0.5, name="drone_core",
#         )
#         for axis, colour, label in [
#             ((1,0,0), COLOURS["drone_x"], "drone_x"),
#             ((0,1,0), COLOURS["drone_y"], "drone_y"),
#             ((0,0,1), COLOURS["drone_z"], "drone_z"),
#         ]:
#             arr = pv.Arrow(start=p, direction=axis, scale=4.5,
#                            shaft_radius=0.06, tip_radius=0.18)
#             self.plotter.add_mesh(arr, color=colour, name=label, opacity=0.85)

#         # Velocity arrow
#         if v_norm > 0.1:
#             arr_v = pv.Arrow(start=p, direction=v / v_norm,
#                              scale=min(v_norm * 1.8, 5.0),
#                              shaft_radius=0.04, tip_radius=0.12)
#             self.plotter.add_mesh(arr_v, color="#888888", name="drone_v", opacity=0.5)
#         else:
#             self.plotter.remove_actor("drone_v")

#         # Trail
#         if len(self.positions) > 1:
#             pts = np.array(self.positions)
#             n = len(pts)
#             lines = np.column_stack(
#                 (np.full(n - 1, 2), np.arange(n - 1), np.arange(1, n))
#             ).flatten()
#             trail = pv.PolyData(pts, lines=lines)
#             self.plotter.add_mesh(
#                 trail, color=COLOURS["trail"],
#                 line_width=2.5, opacity=0.85,
#                 name="trail", show_scalar_bar=False,
#             )

#         # Wind vane (every 10 render frames)
#         if self._step_idx % (self.update_every * 2) == 0:
#             self._update_wind_vane()

#         # MLE estimate marker — only show once plume detected
#         theta_hat = info.get("theta_hat")
#         c_detected = env._y_sensor > env.CONC_NOISE_FLOOR + env.BIAS
#         self.plotter.remove_actor("mle_est")
#         if theta_hat is not None and c_detected:
#             self.plotter.add_mesh(
#                 pv.Sphere(radius=2.0, center=theta_hat),
#                 color=COLOURS["mle_est"], opacity=0.7,
#                 smooth_shading=True, name="mle_est",
#             )

#         # HUD
#         n_puffs = len(positions) if len(positions) > 0 else 0
#         dist = info.get("dist_to_source", 0.0)
#         c_det = "YES" if env._y_sensor > env.CONC_NOISE_FLOOR + env.BIAS else "no"
#         self.plotter.add_text(
#             f"Ep {self._ep+1}  step {self._step_idx}  R={self._ep_return:.1f}\n"
#             f"Drone: [{p[0]:.0f},{p[1]:.0f},{p[2]:.0f}]  v={v_norm:.1f}m/s\n"
#             f"Source: [{env.theta[0]:.0f},{env.theta[1]:.0f},{env.theta[2]:.0f}]  "
#             f"d={dist:.1f}m\n"
#             f"Conc: {env._c_true:.2e}  detect={c_det}  puffs={n_puffs}",
#             position="upper_left", font_size=9, color="black",
#             font="courier", name="info_text",
#         )

#     # ── Public API for train.py ──────────────────────────────────────
    
#     def _update_info_map(self):
#         """Renders the 3D EMGR observability grid as a colored point cloud."""
#         if not self.show_info_map or self.info_map_obj is None:
#             return

#         self.plotter.remove_actor("info_map_pts")

#         # Get the grid points (G, 3) and current map values (G,)
#         pts = self.info_map_obj.grid_points
#         vals = self.info_map_obj.get_map()

#         # Create a PyVista point cloud
#         cloud = pv.PolyData(pts)
#         cloud["Observability"] = vals

#         # Configure a scalar bar to act as a legend
#         sargs = dict(
#             title="Observability (ζ⁻¹)",
#             title_font_size=12,
#             label_font_size=10,
#             position_x=0.05, position_y=0.05,
#             width=0.3, height=0.08,
#             color="black"
#         )

#         # Render as large, semi-transparent spheres colored by value
#         self.plotter.add_mesh(
#             cloud,
#             scalars="Observability",
#             cmap="plasma",             # Yellow=High info, Blue/Purple=Low info
#             point_size=25.0,           # Size of the grid points
#             render_points_as_spheres=True,
#             opacity=0.6,               # Keep transparent so it doesn't block the drone
#             clim=[0.0, 1.0],           # Lock the color scale to [0, 1]
#             name="info_map_pts",
#             scalar_bar_args=sargs,
#             show_scalar_bar=True,
#         )

#     def on_episode_start(self, ep: int):
#         """Call after env.reset() at the start of each episode."""
#         self._ep = ep
#         self._ep_return = 0.0
#         self._step_idx = 0
#         self.positions = [self.env.p.copy()]
#         self._draw_obstacles()

#     def on_step(self, step: int, ep: int, ep_return: float, info: dict):
#         """Call after each env.step(). Renders every `update_every` steps."""
#         if self._closed:
#             return

#         self._step_idx = step
#         self._ep = ep
#         self._ep_return = ep_return
#         self.positions.append(self.env.p.copy())

#         if step % self.update_every != 0:
#             return

#         # Check if window was closed
#         if (getattr(self.plotter, "iren", None) is None
#                 or getattr(self.plotter, "_closed", True)):
#             self._closed = True
#             return

#         self._update_scene(info)
#         self.plotter.update()

#         # Optional 2D slice
#         if self.show_slice and self._ax_conc is not None and step % (self.update_every * 4) == 0:
#             self._update_slice(info)

#         # Optional 3D EMGR info map
#         if self.show_info_map:
#             self._update_info_map()

#     def on_episode_end(self):
#         """Call at the end of each episode (optional cleanup/pause)."""
#         pass

#     def is_closed(self) -> bool:
#         return self._closed

#     def close(self):
#         if not self._closed:
#             self.plotter.close()
#             self._closed = True
#             if self._fig is not None:
#                 plt.close(self._fig)

#     # ── Optional 2D concentration slice ──────────────────────────────

#     def _update_slice(self, info: dict):
#         env = self.env
#         sim = env.fluid_sim
#         dx = sim.dx

#         conc_col = sim.get_conc_column_xy()
#         nx, ny = conc_col.shape[0], conc_col.shape[1]
#         xmax, ymax = nx * dx, ny * dx

#         ax = self._ax_conc
#         ax.cla()
#         vmax = max(conc_col.max(), 1e-6)
#         ax.imshow(
#             conc_col.T, origin="lower", cmap="viridis",
#             extent=[0, xmax, 0, ymax], aspect="auto",
#             vmin=0, vmax=vmax, interpolation="bilinear",
#         )
#         ax.plot(*env.theta[:2], "g*", markersize=15, markeredgecolor="white")
#         ax.plot(*env.p[:2], "wo", markersize=8,
#                 markeredgecolor="cyan", markeredgewidth=2)

#         if len(self.positions) > 1:
#             trail_xy = np.array(self.positions)[:, :2]
#             ax.plot(trail_xy[:, 0], trail_xy[:, 1],
#                     "-", color=COLOURS["trail"], linewidth=1.0, alpha=0.6)

#         dist = info.get("dist_to_source", 0.0)
#         ax.set_title(
#             f"Ep {self._ep+1}  step {self._step_idx}  "
#             f"dist={dist:.1f}m  R={self._ep_return:.1f}",
#             fontsize=11, fontweight="bold",
#         )
#         ax.set_xlabel("X (m)")
#         ax.set_ylabel("Y (m)")
#         self._fig.tight_layout()
#         self._fig.canvas.draw_idle()
#         self._fig.canvas.flush_events()


"""
training_viz.py — Live 3D PyVista visualisation driven by the training loop.
"""

import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt
from gaussian_puff_env import GaussianPuffEnv, SphereObstacle, CuboidObstacle


# ── Colour palette ───────────────────────────────────────────────────────────

COLOURS = {
    "bg":           "white",
    "domain_wire":  "#d0d0d0",
    "ground_wire":  "#e8e8e8",
    "sphere_fixed": "#7eaec1",
    "sphere_rand":  "#b5c9a8",
    "cuboid_fixed": "#c9a87e",
    "cuboid_rand":  "#c1a0d0",
    "obs_edge":     "#555555",
    "drone_body":   "#1a1a1a",
    "drone_x":      "#cc0000",
    "drone_y":      "#00aa00",
    "drone_z":      "#0044cc",
    "trail":        "#2166ac",
    "source":       "#22cc44",
    "source_edge":  "#111111",
    "wind_arrow":   "#00b8d4",
    "puff_young":   "#ffe066",
    "mle_est":      "#ff8800",
}

def viridis_rgba(age_norm):
    intensity = 1.0 - age_norm
    colors = plt.cm.viridis(intensity)
    colors[:, 3] = np.clip(intensity, 0.1, 0.8)
    return (colors * 255).astype(np.uint8)


# ── Training Visualiser ──────────────────────────────────────────────────────

class TrainingViz:
    def __init__(
        self,
        env: GaussianPuffEnv,
        info_map_obj = None,      
        update_every: int = 5,
        show_slice: bool = False,
        show_info_map: bool = True,
    ):
        self.env = env
        self.info_map_obj = info_map_obj  
        self.update_every = update_every
        self.show_slice = show_slice
        self.show_info_map = show_info_map

        self.positions = []
        self._step_idx = 0
        self._ep = 0
        self._ep_return = 0.0
        self._closed = False

        if self.show_info_map and self.info_map_obj is not None:
            self.plotter = pv.Plotter(shape=(1, 2), window_size=(1800, 900))
            self.plotter.subplot(0, 0)
        else:
            self.plotter = pv.Plotter(window_size=(1200, 900))
            
        self.plotter.set_background(COLOURS["bg"])
        self.plotter.add_axes(
            color="black", line_width=2,
            x_color=COLOURS["drone_x"],
            y_color=COLOURS["drone_y"],
            z_color=COLOURS["drone_z"],
        )
        self.plotter.add_text(
            "", position="upper_left",
            font_size=9, color="black",
            font="courier", name="info_text",
        )
        
        self._build_static_scene()

        if self.show_info_map and self.info_map_obj is not None:
            self._build_info_map_scene()
            self.plotter.link_views()  
            self.plotter.subplot(0, 0) 

        self.plotter.show(interactive_update=True)

        self._fig = None
        self._ax_conc = None
        if self.show_slice:
            self._fig, self._ax_conc = plt.subplots(1, 1, figsize=(8, 5))
            plt.ion()
            plt.show(block=False)


    # ── Static Scenes ────────────────────────────────────────────────────────

    def _build_static_scene(self):
        e = self.env
        bounds = [e.DOMAIN_MIN[0], e.DOMAIN_MAX[0],
                  e.DOMAIN_MIN[1], e.DOMAIN_MAX[1],
                  e.DOMAIN_MIN[2], e.DOMAIN_MAX[2]]
        self.plotter.add_mesh(
            pv.Box(bounds), style="wireframe",
            color=COLOURS["domain_wire"], line_width=1, opacity=0.4)

        cx = (e.DOMAIN_MIN[0] + e.DOMAIN_MAX[0]) / 2
        cy = (e.DOMAIN_MIN[1] + e.DOMAIN_MAX[1]) / 2
        ground = pv.Plane(
            center=[cx, cy, e.DOMAIN_MIN[2]], direction=(0, 0, 1),
            i_size=e.DOMAIN_MAX[0] - e.DOMAIN_MIN[0],
            j_size=e.DOMAIN_MAX[1] - e.DOMAIN_MIN[1],
            i_resolution=16, j_resolution=8,
        )
        self.plotter.add_mesh(
            ground, style="wireframe",
            color=COLOURS["ground_wire"], line_width=0.5, opacity=0.15)

    def _draw_obstacles(self):
        if getattr(self, "plotter", None) is None: return
        self.plotter.subplot(0, 0)
        
        for name in list(self.plotter.actors.keys()):
            if name.startswith("obs_"):
                self.plotter.remove_actor(name)

        e = self.env
        n_fixed = len(e.FIXED_OBSTACLES)
        for idx, obs in enumerate(e.obstacles):
            is_fixed = idx < n_fixed
            name = f"obs_{idx}"
            if isinstance(obs, SphereObstacle):
                colour = COLOURS["sphere_fixed"] if is_fixed else COLOURS["sphere_rand"]
                mesh = pv.Sphere(radius=obs.radius, center=obs.center,
                                 theta_resolution=32, phi_resolution=32)
                self.plotter.add_mesh(
                    mesh, color=colour, opacity=0.35, smooth_shading=True, name=name)
                self.plotter.add_mesh(
                    mesh, style="wireframe",
                    color=COLOURS["obs_edge"], line_width=0.4, opacity=0.15,
                    name=f"{name}_wire")
            elif isinstance(obs, CuboidObstacle):
                colour = COLOURS["cuboid_fixed"] if is_fixed else COLOURS["cuboid_rand"]
                c, h = obs.center, obs.half_extents
                bnds = [c[0]-h[0], c[0]+h[0],
                        c[1]-h[1], c[1]+h[1],
                        c[2]-h[2], c[2]+h[2]]
                mesh = pv.Cube(bounds=bnds)
                self.plotter.add_mesh(mesh, color=colour, opacity=0.35, name=name)
                self.plotter.add_mesh(
                    mesh, style="wireframe",
                    color=COLOURS["obs_edge"], line_width=0.6, opacity=0.2,
                    name=f"{name}_wire")

    def _build_info_map_scene(self):
        self.plotter.subplot(0, 1)
        self.plotter.set_background(COLOURS["bg"])
        
        e = self.env
        bounds = [e.DOMAIN_MIN[0], e.DOMAIN_MAX[0],
                  e.DOMAIN_MIN[1], e.DOMAIN_MAX[1],
                  e.DOMAIN_MIN[2], e.DOMAIN_MAX[2]]
        self.plotter.add_mesh(pv.Box(bounds), style="wireframe", 
                              color=COLOURS["domain_wire"], opacity=0.4)
        
        pts = self.info_map_obj.grid_points
        vals = self.info_map_obj.get_map()
        self.info_cloud = pv.PolyData(pts)
        self.info_cloud["Observability"] = vals
        
        sargs = dict(title="Observability (ζ⁻¹)", title_font_size=12, 
                     label_font_size=10, color="black")
                     
        # DYNAMIC POINT SCALING BASED ON GRID DENSITY
        n_points = self.info_map_obj.size
        dynamic_point_size = max(4.0, 80.0 / (n_points ** 0.333))
        
        self.plotter.add_mesh(
            self.info_cloud, scalars="Observability", cmap="plasma",
            render_points_as_spheres=True, point_size=dynamic_point_size, opacity=0.85, 
            clim=[0.5, 1.0], 
            show_scalar_bar=True, scalar_bar_args=sargs
        )
        
        safe_center = self.env.p if getattr(self.env, "p", None) is not None else self.env.DOMAIN_MIN
        self.info_drone = pv.Sphere(radius=4.0, center=safe_center)
        self.plotter.add_mesh(self.info_drone, color="red", name="info_drone_marker")
        self.plotter.add_text(f"Live EMGR Grid ({n_points} points)", font_size=10, color="black")


    # ── Scene Updates ────────────────────────────────────────────────────────

    def _create_star_mesh(self, center, size=4.0):
        mesh = pv.Sphere(radius=size * 0.35, center=center)
        for d in [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]:
            offset = np.array(d) * (size * 0.45)
            cone = pv.Cone(center=center+offset, direction=d,
                           height=size*0.9, radius=size*0.35)
            mesh = mesh + cone
        return mesh

    def _update_wind_vane(self):
        self.plotter.remove_actor("wind_arrows")
        wx, wy, wz, _ = self.env.fluid_sim.wind_model.get_wind(self.env.t)
        w = np.array([wx, wy, wz])
        speed = np.linalg.norm(w)
        if speed < 0.1:
            return
        anchor = np.array([
            self.env.DOMAIN_MAX[0] / 2,
            self.env.DOMAIN_MAX[1] - 20,
            self.env.DOMAIN_MAX[2] - 10,
        ])
        direction = w / speed
        length = min(speed * 4, 25)
        arr = pv.Arrow(
            start=anchor - direction * (length / 2),
            direction=direction, scale=length,
            shaft_radius=0.08, tip_radius=0.25,
        )
        self.plotter.add_mesh(
            arr, color=COLOURS["wind_arrow"], opacity=0.55,
            name="wind_arrows", smooth_shading=True, show_scalar_bar=False,
        )

    def _update_scene(self, info: dict):
        self.plotter.subplot(0, 0) 
        
        env = self.env
        p, v = env.p, env.v
        v_norm = np.linalg.norm(v)

        positions, ages = env.fluid_sim.get_puff_data()
        self.plotter.remove_actor("puffs")
        self.plotter.remove_actor("puffs_core")

        if len(positions) > 0:
            max_age = max(ages.max(), 1.0)
            age_norm = ages / max_age
            max_kd = max(env.fluid_sim.K_D_X, env.fluid_sim.K_D_Y, env.fluid_sim.K_D_Z)
            sigmas = np.sqrt(env.fluid_sim.sigma_0**2 + 2.0 * max_kd * ages)
            median_size = max(int(env.fluid_sim.sigma_0 * 6), 8)
            rgba = viridis_rgba(age_norm)

            cloud = pv.PolyData(positions)
            cloud["rgba"] = rgba
            self.plotter.add_mesh(
                cloud, scalars="rgba", rgba=True,
                render_points_as_spheres=True, point_size=median_size,
                name="puffs", show_scalar_bar=False,
            )

            young = age_norm < 0.15
            if young.any():
                self.plotter.add_mesh(
                    pv.PolyData(positions[young]),
                    color=COLOURS["puff_young"],
                    render_points_as_spheres=True,
                    point_size=6, opacity=0.9,
                    name="puffs_core", show_scalar_bar=False,
                )

        star = self._create_star_mesh(env.theta, size=4.0)
        self.plotter.add_mesh(
            star, color=COLOURS["source"], opacity=1.0,
            smooth_shading=True, specular=0.5, name="source",
        )
        self.plotter.add_mesh(
            star, style="wireframe", color=COLOURS["source_edge"],
            line_width=0.8, opacity=0.35, name="source_edge",
        )

        self.plotter.add_mesh(
            pv.Sphere(radius=1.5, center=p),
            color=COLOURS["drone_body"], opacity=1.0,
            smooth_shading=True, specular=0.5, name="drone_core",
        )
        for axis, colour, label in [
            ((1,0,0), COLOURS["drone_x"], "drone_x"),
            ((0,1,0), COLOURS["drone_y"], "drone_y"),
            ((0,0,1), COLOURS["drone_z"], "drone_z"),
        ]:
            arr = pv.Arrow(start=p, direction=axis, scale=4.5,
                           shaft_radius=0.06, tip_radius=0.18)
            self.plotter.add_mesh(arr, color=colour, name=label, opacity=0.85)

        if v_norm > 0.1:
            arr_v = pv.Arrow(start=p, direction=v / v_norm,
                             scale=min(v_norm * 1.8, 5.0),
                             shaft_radius=0.04, tip_radius=0.12)
            self.plotter.add_mesh(arr_v, color="#888888", name="drone_v", opacity=0.5)
        else:
            self.plotter.remove_actor("drone_v")

        if len(self.positions) > 1:
            pts = np.array(self.positions)
            n = len(pts)
            lines = np.column_stack(
                (np.full(n - 1, 2), np.arange(n - 1), np.arange(1, n))
            ).flatten()
            trail = pv.PolyData(pts, lines=lines)
            self.plotter.add_mesh(
                trail, color=COLOURS["trail"],
                line_width=2.5, opacity=0.85,
                name="trail", show_scalar_bar=False,
            )

        if self._step_idx % (self.update_every * 2) == 0:
            self._update_wind_vane()

        theta_hat = info.get("theta_hat")
        c_detected = env._y_sensor > env.CONC_NOISE_FLOOR + env.BIAS
        self.plotter.remove_actor("mle_est")
        if theta_hat is not None and c_detected:
            self.plotter.add_mesh(
                pv.Sphere(radius=2.0, center=theta_hat),
                color=COLOURS["mle_est"], opacity=0.7,
                smooth_shading=True, name="mle_est",
            )

        n_puffs = len(positions) if len(positions) > 0 else 0
        dist = info.get("dist_to_source", 0.0)
        c_det = "YES" if env._y_sensor > env.CONC_NOISE_FLOOR + env.BIAS else "no"
        self.plotter.add_text(
            f"Ep {self._ep+1}  step {self._step_idx}  R={self._ep_return:.1f}\n"
            f"Drone: [{p[0]:.0f},{p[1]:.0f},{p[2]:.0f}]  v={v_norm:.1f}m/s\n"
            f"Source: [{env.theta[0]:.0f},{env.theta[1]:.0f},{env.theta[2]:.0f}]  "
            f"d={dist:.1f}m\n"
            f"Conc: {env._c_true:.2e}  detect={c_det}  puffs={n_puffs}",
            position="upper_left", font_size=9, color="black",
            font="courier", name="info_text",
        )

    def _update_info_map(self):
        if not self.show_info_map or getattr(self, "info_cloud", None) is None:
            return

        self.plotter.subplot(0, 1)
        
        # In-place dictionary update (resolves PyVista deprecation warnings)
        self.info_cloud["Observability"] = self.info_map_obj.get_map()
        
        self.plotter.remove_actor("info_drone_marker")
        self.info_drone = pv.Sphere(radius=4.0, center=self.env.p)
        self.plotter.add_mesh(self.info_drone, color="red", name="info_drone_marker")
        
        self.plotter.subplot(0, 0) 


    # ── Public API ───────────────────────────────────────────────────────────

    def on_episode_start(self, ep: int):
        self._ep = ep
        self._ep_return = 0.0
        self._step_idx = 0
        self.positions = [self.env.p.copy()]
        self._draw_obstacles()

    def on_step(self, step: int, ep: int, ep_return: float, info: dict):
        if self._closed:
            return

        self._step_idx = step
        self._ep = ep
        self._ep_return = ep_return
        self.positions.append(self.env.p.copy())

        if step % self.update_every != 0:
            return

        if (getattr(self.plotter, "iren", None) is None
                or getattr(self.plotter, "_closed", True)):
            self._closed = True
            return

        self._update_scene(info)
        if self.show_info_map:
            self._update_info_map()
            
        self.plotter.update()

        if self.show_slice and self._ax_conc is not None and step % (self.update_every * 4) == 0:
            self._update_slice(info)

    def on_episode_end(self):
        pass

    def is_closed(self) -> bool:
        return self._closed

    def close(self):
        if not self._closed:
            self.plotter.close()
            self._closed = True
            if self._fig is not None:
                plt.close(self._fig)

    # ── Optional 2D concentration slice ──────────────────────────────

    def _update_slice(self, info: dict):
        env = self.env
        sim = env.fluid_sim
        dx = sim.dx

        conc_col = sim.get_conc_column_xy()
        nx, ny = conc_col.shape[0], conc_col.shape[1]
        xmax, ymax = nx * dx, ny * dx

        ax = self._ax_conc
        ax.cla()
        vmax = max(conc_col.max(), 1e-6)
        ax.imshow(
            conc_col.T, origin="lower", cmap="viridis",
            extent=[0, xmax, 0, ymax], aspect="auto",
            vmin=0, vmax=vmax, interpolation="bilinear",
        )
        ax.plot(*env.theta[:2], "g*", markersize=15, markeredgecolor="white")
        ax.plot(*env.p[:2], "wo", markersize=8,
                markeredgecolor="cyan", markeredgewidth=2)

        if len(self.positions) > 1:
            trail_xy = np.array(self.positions)[:, :2]
            ax.plot(trail_xy[:, 0], trail_xy[:, 1],
                    "-", color=COLOURS["trail"], linewidth=1.0, alpha=0.6)

        dist = info.get("dist_to_source", 0.0)
        ax.set_title(
            f"Ep {self._ep+1}  step {self._step_idx}  "
            f"dist={dist:.1f}m  R={self._ep_return:.1f}",
            fontsize=11, fontweight="bold",
        )
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        self._fig.tight_layout()
        self._fig.canvas.draw_idle()
        self._fig.canvas.flush_events()