"""CraftBench Go2 camera, proprioception and 50 Hz policy loop."""
from io import BytesIO
from math import atan2, cos, degrees, isfinite, pi, sin

ROBOT_HALF_EXTENTS = (0.20, 0.10)
TASK_ID = "Isaac-Velocity-Flat-Unitree-Go2-v0"


def quaternion_yaw(q):
    w, x, y, z = q
    return atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))


def delta_yaw(a, b):
    return (a - b + pi) % (2*pi) - pi


class Episode:
    def pose(self):
        data = self.robot.data
        x, y, z = data.root_pos_w[0].tolist()
        yaw = quaternion_yaw(data.root_quat_w[0].tolist())
        return x, y, z, yaw

    def _camera_sample(self, name, *, include_depth=False, jpeg_quality=84, jpeg_subsampling=-1):
        from PIL import Image

        camera = self.env.scene[name]
        for _ in range(4):
            self.env.sim.render()
            camera.update(0.0, force_recompute=True)
            rgb = camera.data.output["rgb"][0, :, :, :3].cpu().numpy()
            if rgb.max() and rgb.max() != rgb.min():
                break
        else:
            raise RuntimeError(f"Isaac Lab returned a blank frame for {name}.")
        stream = BytesIO()
        Image.fromarray(rgb).save(stream, format="JPEG", quality=jpeg_quality, subsampling=jpeg_subsampling)
        observation = {"camera_jpeg": stream.getvalue()}
        if include_depth:
            stride, pixel_origin = 16, 8
            depth = camera.data.output["distance_to_image_plane"][0, pixel_origin::stride, pixel_origin::stride, 0]
            values = depth.cpu().tolist()
            observation["depth"] = {
                "definition": "distance along the camera optical axis",
                "source_size_px": [rgb.shape[1], rgb.shape[0]],
                "camera_intrinsics_px": camera.data.intrinsic_matrices[0].cpu().tolist(),
                "sample_origin_px": [pixel_origin, pixel_origin], "pixel_stride": stride,
                "distance_mm_rows": [[round(value * 1000) if isfinite(value) and 0.06 <= value <= 20.0 else None
                                      for value in row] for row in values],
            }
        return observation

    def _jpeg(self, name):
        return self._camera_sample(name)["camera_jpeg"]

    def sensors(self):
        x, y, _, yaw = self.pose()
        x0, y0, _, yaw0 = self.start
        dx, dy = x-x0, y-y0
        c, s = cos(yaw0), sin(yaw0)
        data = self.robot.data
        sensors = {
            "time_s": round(self.ticks * self.env.step_dt, 3),
            "body_velocity_m_s": [round(v, 3) for v in data.root_lin_vel_b[0, :2].tolist()],
            "body_yaw_rate_rad_s": round(data.root_ang_vel_b[0, 2].item(), 3),
            "local_odometry_since_start": {
                "x_forward_m": round(c*dx+s*dy, 3), "y_left_m": round(-s*dx+c*dy, 3),
                "yaw_ccw_deg": round(degrees(delta_yaw(yaw, yaw0)), 2),
            },
            "torso_footprint_length_width_m": [2*v for v in ROBOT_HALF_EXTENTS],
        }
        return sensors

    def observe(self, *, include_depth=False):
        observation = {"sensors": self.sensors()}
        if self.camera:
            observation.update(self._camera_sample("front_camera", include_depth=include_depth))
        return observation

    def execute(self, action, on_tick=None):
        import torch

        command_buffer = self.env.command_manager.get_command("base_velocity")
        command = command_buffer.new_tensor([action.vx, action.vy, action.yaw_rate])
        ticks = max(1, round(action.duration_s / self.env.step_dt))
        start_tick = self.ticks
        animate = getattr(self, "_animate_inspection", None)
        with torch.inference_mode():
            for _ in range(ticks):
                if self.score.finished:
                    break
                command_buffer[:] = command
                observations = self.env.observation_manager.compute_group("policy")
                actions = self.policy(observations)
                if animate is not None:
                    animate(self.ticks + 1)
                self.env.step(actions)
                self.ticks += 1
                self._score_tick()
                if on_tick is not None:
                    on_tick(self)
        return {"finished": self.score.finished, "feedback": {
            "elapsed_sim_s": round((self.ticks-start_tick)*self.env.step_dt, 3),
            "body_velocity_m_s": self.sensors()["body_velocity_m_s"],
        }}
