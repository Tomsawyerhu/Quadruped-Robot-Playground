"""SportClient-shaped static poses for CraftBench's simulated Go2.

The joint-position actions below use the same 25/0.5 PD drives and Go2HV
limits as locomotion. This is an approximation for level ground, not firmware.
No state writes, new actuators, camera updates or separate scoring path.
"""

from math import acos, atan2, cos, hypot, isfinite, remainder, sin, sqrt, tau

from pole_policy import DEFAULT_JOINT_POS, JOINTS


# Simulation limits, in radians. Positive pitch points the nose down.
EULER_LIMITS = (.15, .25, .15)
# Isaac action order is all hips, all thighs, then all calves (FL, FR, RL, RR).
# Fold the back legs while the front pair supports the chest for Sit.
_SIT = (0., 0., 0., 0., .82, .82, 1.78, 1.78, -1.29, -1.29, -2.46, -2.46)
_DOWN = (0., 0., 0., 0., 1.27, 1.27, 1.40, 1.40, -2.42, -2.42, -2.42, -2.42)


def _clamp(x, limit):
    return max(-limit, min(limit, x))


def _pose_targets(roll, pitch, yaw):
    """Rotate nominal ground-fixed feet into the tilted body and solve leg IK."""
    sr, cr = sin(roll), cos(roll)
    sp, cp = sin(pitch), cos(pitch)
    sy, cy = sin(yaw), cos(yaw)
    legs = []
    for front, side in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        # Go2 hip origins and link lengths in metres. Rotate by Rz Ry Rx
        # transposed, then translate from the trunk to each hip pivot.
        hx, hy = front * .1934, side * .0465
        fx, fy, fz = hx - .015, side * .168, -.284
        x1, y1 = cy * fx + sy * fy, -sy * fx + cy * fy
        x, z1 = cp * x1 - sp * fz - hx, sp * x1 + cp * fz
        y, z = cr * y1 + sr * z1 - hy, -sr * y1 + cr * z1
        lateral = side * .0955
        planar_z = -sqrt(max(1e-6, y*y + z*z - lateral*lateral))
        hip = atan2(z, y) - atan2(planar_z, lateral)
        knee = -acos(_clamp((x*x + planar_z*planar_z) / (2 * .213**2) - 1, 1.))
        thigh = atan2(-x, -planar_z) - knee / 2
        # Approximate static load compensation for compliant stance legs.
        # Keep the target away from the knee extension stop.
        legs.append((_clamp(hip - side * .11, .6), thigh - .025,
                     min(-.90, max(-2.65, knee + .23))))
    return tuple(q for axis in zip(*legs) for q in axis)


def _blend(u):
    return u*u*(3. - 2.*u)


class PostureController:
    """One controller per episode. The caller handles after_action once."""

    def __init__(self, ep):
        self.ep = ep
        self.mode = "stand"
        self._heading = 0.
        self._angles = (0., 0., 0.)
        self._trim = (0., 0., 0.)

    def _request(self, method, args):
        if not isinstance(args, (list, tuple)):
            raise ValueError("Expected a list of positional SportClient arguments.")
        if method == "Pose":
            if len(args) != 1 or type(args[0]) is not bool:
                raise ValueError("Pose expects one boolean flag.")
            if self.mode in ("stand", "pose"):
                return "pose" if args[0] else "stand"
        elif method == "Euler":
            if self.mode != "pose":
                raise ValueError("Call Pose(true) before Euler.")
            if len(args) != 3 or any(type(a) not in (int, float) or abs(a) > limit or not isfinite(a)
                                     for a, limit in zip(args, EULER_LIMITS)):
                raise ValueError(f"Euler needs roll, pitch, yaw in radians within ±{EULER_LIMITS}.")
            return "pose"
        elif not args:
            for name, source, target in (("Sit", "stand", "sit"), ("RiseSit", "sit", "stand"),
                                         ("StandDown", "stand", "down"), ("StandUp", "down", "stand")):
                if method == name and self.mode in (source, target):
                    return target
        raise ValueError(f"Cannot execute {method} with these arguments from {self.mode}.")

    def _attitude(self):
        gx, gy, gz = self.ep.robot.data.projected_gravity_b[0].tolist()
        return (atan2(-gy, -gz), atan2(gx, hypot(gy, gz)),
                remainder(self.ep.pose()[3] - self._heading, tau))

    def _pose_action(self):
        roll, pitch, yaw = (a + b for a, b in zip(self._angles, self._trim))
        return self._action(_pose_targets(roll, pitch, yaw))

    def _action(self, target):
        # Invert the verified joint_pos term (default offset, scale 0.25).
        buffer = self.ep.env.action_manager.action
        return buffer.new_tensor([[(q - q0) / .25 for q, q0 in zip(target, DEFAULT_JOINT_POS)]])

    def _run(self, seconds, action):
        ep = self.ep
        count = max(1, round(seconds / ep.env.step_dt))
        command = ep.env.command_manager.get_command("base_velocity")
        for i in range(count):
            if ep.score.finished:
                return
            command[:] = 0.
            ep.env.step(action(_blend((i + 1) / count)))
            ep.ticks += 1
            ep._score_tick()

    def _walk_policy(self):
        return self.ep.policy(self.ep.env.observation_manager.compute_group("policy"))

    def _transition(self, method, args, target):
        ep = self.ep
        if self.mode == "stand":
            # Stop under ONNX first so a swing leg can land before taking over.
            self._run(.40, lambda _: self._walk_policy())
            if target == "stand" or ep.score.finished:
                return
            self._heading = ep.pose()[3]
            self._angles = self._trim = (0., 0., 0.)

        start = ep.env.action_manager.action.clone()
        if method == "Euler":
            self._angles = tuple(args)
        if target == "pose":
            end = self._pose_action()
        elif target == "stand":
            end = self._action(_pose_targets(0., 0., 0.))
        else:
            end = self._action(_SIT if target == "sit" else _DOWN)
        duration = 1.20 if {self.mode, target} & {"sit", "down"} else .80
        self._run(duration, lambda u: start + u * (end - start))
        if ep.score.finished:
            return
        self.mode = target
        if target == "stand":
            # Let the joints settle before handing recent action history to ONNX.
            self._run(.20, lambda _: end)
            self._run(.30, lambda u: end + u * (self._walk_policy() - end))
            self._run(.30, lambda _: self._walk_policy())
        elif target == "pose":
            def trim(_):
                # Bounded integral correction for stance deflection and foot slip.
                dt = ep.env.step_dt
                self._trim = tuple(_clamp(b + 2.2 * dt * (a - m), .09)
                                   for a, b, m in zip(self._angles, self._trim, self._attitude()))
                return self._pose_action()

            self._run(.60, trim)
        else:
            self._run(.40, lambda _: end)

    def execute(self, method, args):
        """Run one positional SDK call, stopping on the episode's terminal tick."""
        ep = self.ep
        target = self._request(method, args)
        if ep.score.finished:
            raise ValueError("The episode has already ended.")
        if tuple(ep.robot.joint_names) != JOINTS:
            raise ValueError("Expected the verified Isaac Lab Go2 joint order.")
        import torch

        start = ep.ticks
        with torch.inference_mode():
            self._transition(method, args, target)
        feedback = {
            "elapsed_sim_s": round((ep.ticks - start) * ep.env.step_dt, 3),
            "body_velocity_m_s": ep.sensors()["body_velocity_m_s"],
            "applied_velocity_command": [0., 0., 0.],
            "posture_mode": self.mode,
        }
        if self.mode == "pose":
            feedback["euler_rad"] = [round(a, 4) for a in self._attitude()]
        return {"finished": ep.score.finished, "feedback": feedback}
