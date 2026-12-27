"""Run a physically qualified CraftBench task with an FPV agent and official Go2."""

import argparse
import csv
from contextlib import nullcontext
from dataclasses import replace
from hashlib import sha256
import json
from math import cos, dist, hypot, isfinite, sin
import os
from pathlib import Path
import sys
import traceback

from craftbench_acceptance import Judge, LEGACY_INSPECTION_REPORT, distance_to, instance_pixels
from craftbench_open_answers import OPEN_PROTOCOL

SEED = 42
START = (-707.75, 490.75, 1.103017)
SUPPORT = "/World/Big_Block_03/s_10/Lane/Lane/lane_01/mesh"
ROBOT_ASSET_REVISION = "323e350252b9c3aee9c40acbfdad84f6ce46a5ac"
MODEL = "Qwen/Qwen4-35B-A3B-FP8"
GOAL_RADIUS_M = .45
STOP_SPEED_M_S = .11
STOP_SECONDS = .45


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


class CraftBenchEpisode:
    def __init__(self, env, policy, task, stage, output, *, start_ground=START,
                 support_colliders=(SUPPORT,), goals, acceptance=None, reference_only=False, qa=None,
                 qa_protocol=OPEN_PROTOCOL):
        from pxr import Usd, UsdGeom

        from isaac_pole import Episode

        self._base = Episode
        self.env = env
        self.robot = env.scene["robot"]
        self.robot_contact = env.scene["contact_forces"]
        self.base_ids, _ = self.robot_contact.find_bodies("base")
        self.foot_ids, _ = self.robot_contact.find_bodies(".*_foot")
        self.policy = policy
        self.task = task
        self.output = output
        self.start_ground = start_ground
        self.support_colliders = set(support_colliders)
        self.goals = goals
        self.reference_only = reference_only
        self.judge = None if reference_only else Judge(acceptance, qa_protocol=qa_protocol)
        self.front_photo = task == "search" and not reference_only and "front_match" in acceptance
        self._photo_sample = None
        self._photo_stage = stage if self.front_photo else None
        self._cached_frame = None
        self._hires_cache_tick = None
        self._hires_cache_rgb = None
        self.sdk2 = None
        clock = None
        if task == "inspection":
            from inspection_effect_clock import InspectionEffectClock

            clock = InspectionEffectClock.bind(stage, env.step_dt)
        self._inspection_clock = clock
        self._animate_inspection = clock.advance if clock is not None else None
        if not reference_only and (not acceptance["qualified"] or acceptance["family"] != task):
            raise ValueError("The live task requires matching, physically qualified acceptance rules")
        if task == "search" and not reference_only:
            target = acceptance["target_prim"]
            if not stage.GetPrimAtPath(target).IsValid():
                raise ValueError(f"Search target is absent: {target}")
        self.visited_goals = 0
        self.goal = self.goals[0]
        self.camera = self.lidar_on_demand = True
        self.ticks = 0
        self.rows = []
        self.start = self.pose()
        self.contacts = []
        self._seen_contacts = set()
        self.contact_callbacks = 0
        self.contact_error = None
        self.failure = None
        self.passed = False
        self.stop_time_s = 0.0
        self.tilt_time_s = 0.0
        self.answer_evaluation = None
        self.qa_view = None
        self.crate_side = None
        self.symbol_vertices = None
        self.qa = qa if reference_only else None
        if self.qa:
            symbol_prim = self.qa["symbol_prim"]
            symbol = UsdGeom.Mesh.Get(stage, symbol_prim)
            if not symbol or len(symbol.GetPointsAttr().Get() or ()) != 3:
                raise ValueError(f"Expected the authored triangle mesh at {symbol_prim}.")
            transform = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(symbol.GetPrim())
            self.symbol_vertices = [tuple(transform.Transform(point)) for point in symbol.GetPointsAttr().Get()]
        self.score = self
        self._contact_subscription = self._subscribe_contacts()
        self._score_tick()

    @property
    def sim_time_s(self):
        return round(self.ticks * self.env.step_dt, 6)

    def pose(self):
        return self._base.pose(self)

    def _camera_sample(self, name, *, include_depth=False):
        # Video may allocate Isaac camera buffers inside an inference-mode locomotion tick.
        import torch
        with torch.inference_mode():
            return self._base._camera_sample(self, name, include_depth=include_depth)

    def capture_hires_rgb(self):
        """Render the 4x high-resolution front camera on demand, cached per simulation tick."""
        if self._hires_cache_tick == self.ticks and self._hires_cache_rgb is not None:
            return self._hires_cache_rgb.copy()
        import torch

        camera = self.env.scene["front_camera_hires"]
        with torch.inference_mode():
            for _ in range(4):
                self.env.sim.render()
                camera.update(0.0, force_recompute=True)
                rgb = camera.data.output["rgb"][0, :, :, :3].cpu().numpy()
                if rgb.max() and rgb.max() != rgb.min():
                    break
            else:
                raise RuntimeError("Isaac Lab returned a blank frame for front_camera_hires.")
        self._hires_cache_tick = self.ticks
        self._hires_cache_rgb = rgb.copy()
        return rgb.copy()

    @property
    def finished(self):
        return self.passed or self.failure in {"fallen", "wrong_answer", "photo_rejected"}

    @property
    def at_stop(self):
        return self.stop_time_s + 1e-9 >= STOP_SECONDS

    def _subscribe_contacts(self):
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools

        from urbanverse_go2 import _is_robot

        terrain = ("/Lane/", "/NearRoad/", "/NearBuffer/", "/Sidewalk/", "/WhiteLine/", "/YellowLine/")

        def on_contact(headers, _contact_data):
            self.contact_callbacks += 1
            try:
                for header in headers:
                    if getattr(header, "num_contact_data", 1) == 0:
                        continue
                    actors = tuple(str(PhysicsSchemaTools.intToSdfPath(value))
                                   for value in (header.actor0, header.actor1))
                    shapes = tuple(str(PhysicsSchemaTools.intToSdfPath(value))
                                   for value in (header.collider0, header.collider1))
                    robot_side = tuple(_is_robot(a) or _is_robot(s) for a, s in zip(actors, shapes))
                    if sum(robot_side) != 1:
                        continue
                    robot_index = robot_side.index(True)
                    other = shapes[1 - robot_index]
                    is_floor = other in self.support_colliders or (
                        other.startswith("/World/Big_Block") and any(component in other for component in terrain)
                    ) or (other.startswith("/World/flat_plane/") and "/GroundPlane/" in other)
                    foot = any(part.endswith("_foot") for part in
                               (actors[robot_index] + "/" + shapes[robot_index]).split("/"))
                    if is_floor and foot:
                        continue
                    pair = (shapes[robot_index], other)
                    if pair not in self._seen_contacts:
                        self._seen_contacts.add(pair)
                        self.contacts.append({"time_s": self.sim_time_s, "robot_shape": pair[0], "other_shape": pair[1]})
            except Exception as error:
                self.contact_error = repr(error)

        return get_physx_simulation_interface().subscribe_contact_report_events(on_contact)

    def close(self):
        self._contact_subscription = None
        if self._inspection_clock is not None:
            self._inspection_clock.close()
            self._inspection_clock = None
            self._animate_inspection = None

    def _score_tick(self):
        x, y, z, yaw = self.pose()
        speed = hypot(*self.robot.data.root_lin_vel_w[0, :2].tolist())
        gravity = float(self.robot.data.projected_gravity_b[0, 2])
        forces = self.robot_contact.data.net_forces_w_history[0, :, self.base_ids]
        base_contact = float(forces.square().sum(dim=-1).max()) > 225.
        dt = self.env.step_dt if self.ticks else 0.0
        if self.task == "path" and self.start_ground[:2] == START[:2] and self.crate_side is None and -705.55 <= x <= -705.05:
            self.crate_side = "north" if y > 490.92 else "south" if y < 490.58 else "within_crate_width"
        if self.reference_only:
            # Reference walks stop to collect layout evidence, never to grade an agent.
            distance = hypot(x - self.goal[0], y - self.goal[1])
            self._reference_tick(distance, speed, gravity, dt)
        else:
            z_goal = self.judge.current_zone
            distance = distance_to(z_goal, x, y) if z_goal else None
            self.judge.tick(self.sim_time_s, x, y, gravity, dt)
            self._sync_judge()
        self.rows.append({"time_s": self.sim_time_s, "x_m": x, "y_m": y, "z_m": z, "yaw_rad": yaw,
                          "speed_m_s": speed, "gravity_z": gravity, "base_contact": int(base_contact),
                          "obstacle_contact_pairs": len(self.contacts), "goal_distance_m": distance,
                          "goal_stopped_s": self.stop_time_s, "goals_visited": self.visited_goals})

        if self.sdk2 is not None:
            self.sdk2.capture()

    def _sync_judge(self):
        self.passed = self.judge.passed
        self.failure = self.judge.failure
        self.visited_goals = len(self.judge.visits)

    def _reference_tick(self, distance, speed, gravity, dt):
        from craftbench_acceptance import TILT_DEG, TILT_SECONDS
        from math import radians

        self.tilt_time_s = self.tilt_time_s + dt if gravity >= -cos(radians(TILT_DEG)) else 0.
        final = self.visited_goals + 1 >= len(self.goals)
        radius = GOAL_RADIUS_M if final else .40
        self.stop_time_s = self.stop_time_s + dt if distance <= radius and speed < STOP_SPEED_M_S else 0.
        if self.tilt_time_s + 1e-9 >= TILT_SECONDS:
            self.failure = "fallen"
        elif self.qa is None and self.stop_time_s + 1e-9 >= (STOP_SECONDS if final else .25):
            self.visited_goals += 1
            if final:
                self.passed = True
            else:
                self.goal = self.goals[self.visited_goals]
                self.stop_time_s = 0.

    def sensors(self):
        sensors = self._base.sensors(self)
        data = self.robot.data
        forces = self.robot_contact.data.net_forces_w[0, self.foot_ids]
        sensors.update(gravity_direction_body=[round(v, 4) for v in data.projected_gravity_b[0].tolist()],
                       foot_contacts={self.robot_contact.body_names[i]: bool(v)
                                      for i, v in zip(self.foot_ids, (forces.square().sum(dim=-1) > 1.).tolist())})
        return sensors

    def observe(self):
        if self._cached_frame is not None:
            frame, self._cached_frame = self._cached_frame, None
            return frame
        observation = self._base.observe(self)
        if self.qa:
            self.qa_view = self._symbol_view()
            self.qa_view["time_s"] = self.sim_time_s
        return observation

    def _symbol_view(self):
        from pole_lidar import _body_rotation, _rotate

        camera = self.env.scene["front_camera"].data
        position = tuple(camera.pos_w[0].tolist())
        rotation = _body_rotation(camera.quat_w_ros[0].tolist())
        inverse = tuple(zip(*rotation))
        image = camera.output["rgb"]
        height, width = image.shape[1:3]
        intrinsics = camera.intrinsic_matrices[0].tolist()
        projected = []
        for point in self.symbol_vertices:
            dx, dy, depth = _rotate(inverse, tuple(b - a for a, b in zip(position, point)))
            if not .06 < depth < 20.:
                return {"valid": False, "reason": "outside_camera_depth"}
            projected.append((intrinsics[0][0] * dx / depth + intrinsics[0][2],
                              intrinsics[1][1] * dy / depth + intrinsics[1][2]))
        fraction = abs(sum(a * d - b * c for (a, b), (c, d) in
                           zip(projected, projected[1:] + projected[:1]))) / (2 * width * height)
        if any(not (0 <= x < width and 0 <= y < height) for x, y in projected) or fraction < self.qa["min_area_fraction"]:
            return {"valid": False, "reason": "outside_or_small_in_frame", "projected_area_fraction": fraction}

        blocker = next((value for value in self.symbol_blockers() if value), None)
        if blocker:
            return {"valid": False, "reason": "physx_occlusion", "blocker": blocker,
                    "projected_area_fraction": fraction}
        return {"valid": True, "projected_area_fraction": fraction,
                "method": "triangle_projection_and_4_unoccluded_physx_rays_in_latest_rgb_frame"}

    def symbol_blockers(self):
        from carb import Float3
        from omni.physx import get_physx_scene_query_interface

        from urbanverse_go2 import _is_robot

        position = tuple(self.env.scene["front_camera"].data.pos_w[0].tolist())
        query = get_physx_scene_query_interface()
        ray_results = []
        # Interior samples avoid numerical hits on the sign face adjoining the triangle.
        for weights in ((1/3, 1/3, 1/3), (.6, .2, .2), (.2, .6, .2), (.2, .2, .6)):
            point = tuple(sum(a * b for a, b in zip(weights, values)) for values in zip(*self.symbol_vertices))
            vector = tuple(b - a for a, b in zip(position, point))
            length = dist(position, point)
            blockers = []

            def visit(hit):
                collider = str(hit.collision)
                rigid_body = str(hit.rigid_body)
                if not _is_robot(collider) and not _is_robot(rigid_body):
                    blockers.append(collider)
                    return False
                return True

            query.raycast_all(Float3(*position), Float3(*(value / length for value in vector)), length - .012, visit)
            ray_results.append(blockers[0] if blockers else None)
        return ray_results

    def execute(self, action):
        command = replace(action, yaw_rate=max(-1., min(1., action.yaw_rate)))
        if os.getenv("GO2_AGENT_MODE") == "segment":
            from segment_tick import record_motion
            record_motion(self.output, self.ticks, command)
        progress = os.environ.get("GO2_REACT_TICK_LOG")
        if progress:
            # Keep progress outside the evidence directory so a blocked native step
            # is distinguishable from an HTTP timeout. No change to the physics loop.
            with open(progress, "a", buffering=1) as log:
                log.write(f"{self.ticks}\n")
                outcome = self._base.execute(self, command, on_tick=lambda ep: log.write(f"{ep.ticks}\n"))
        else:
            outcome = self._base.execute(self, command)
        outcome["feedback"]["applied_velocity_command"] = [command.vx, command.vy, command.yaw_rate]
        return self.after_action(outcome)

    def after_action(self, outcome):
        if not self.reference_only and (self.task == "search" or self.judge.legacy_inspection) and not self.finished:
            # Score the same image that will be returned in the tool snapshot.
            self._cached_frame = self._base.observe(self)
            camera = self.env.scene["front_camera"].data
            if self.judge.legacy_inspection:
                anomaly_pixels = {item["id"]: instance_pixels(camera, item["prim"])
                                  for item in self.judge.rule["anomalies"]}
                x, y, _, _ = self.pose()
                self.judge.view(self.sim_time_s, x, y, 0, anomaly_pixels)
            else:
                target = self.judge.rule["target_prim"]
                if self.front_photo:
                    from craftbench_front import capture_frame
                    jpeg = self._cached_frame["camera_jpeg"]
                    info, mask = capture_frame(camera, self._photo_stage, target, jpeg,
                                               target_xy=self.judge.current_zone["xy_m"],
                                               tag_prim=self.judge.rule.get("tag_prim"))
                    self._photo_sample = (info, mask, jpeg)
                    pixels = info["pixels"]
                else:
                    pixels = instance_pixels(camera, target)
                x, y, _, _ = self.pose()
                self.judge.view(self.sim_time_s, x, y, pixels)
            self._sync_judge()
            self.rows[-1]["goals_visited"] = self.visited_goals
        outcome["finished"] = self.finished
        return outcome

    def submit_target_image(self, *, frame_id, camera):
        import numpy as np
        if (not self.front_photo or self._photo_sample is None or self._cached_frame is not None
                or type(frame_id) is not int or camera != f"agent_step_{frame_id+1:02d}.jpg"
                or self.judge.views[-1]["time_s"] != self.sim_time_s
                or (self.output / camera).read_bytes() != self._photo_sample[2]):
            raise ValueError("Search requires the exact latest camera frame")
        result = self.judge.submit_photo(frame_id, camera, self._photo_sample)
        # Keep the original JPEG + packed private mask for offline auditing.
        np.savez_compressed(self.output / f"submission_{frame_id:03d}.npz",
                            mask=self._photo_sample[1], info=json.dumps(self._photo_sample[0]))
        self._sync_judge()
        self.rows[-1]["goals_visited"] = self.visited_goals
        return result

    def submit_answer(self, frame_id, answer):
        self.answer_evaluation = self.judge.answer(frame_id, answer)
        self._sync_judge()
        return self.answer_evaluation

    def write(self, args, report, clock):
        # A malformed tool call never reaches the image or answer callbacks.
        # Its one opportunity is still consumed and must appear in the audit.
        if not self.reference_only and report.get("invalid_submission") and not self.finished:
            self.judge.reject_invalid_submission(report["invalid_submission"])
            if self.task in {"qa", "inspection"}:
                self.answer_evaluation = self.judge.answers[-1]
            self._sync_judge()
        with (self.output / "trajectory.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        write_json(self.output / "physx_contacts.json", {"callbacks": self.contact_callbacks,
                   "error": self.contact_error, "obstacle_pairs": self.contacts})
        travelled = sum(hypot(a["x_m"] - b["x_m"], a["y_m"] - b["y_m"])
                        for a, b in zip(self.rows, self.rows[1:]))
        status = report.get("status", "runner_error")
        passed = self.passed and status not in {"provider_error", "runner_error", "spawn_settle_failed"}
        if self.reference_only and (self.contacts or self.contact_error or not self.contact_callbacks):
            # Keep reference proof conservative. This has no effect on model scores.
            passed = False
            if self.failure is None:
                self.failure = "reference_contacts_or_missing_telemetry"
        result = {"task": self.task, "task_id": args.task, "scene": str(args.scene), "seed": SEED,
                  "robot_usd": str(args.robot_usd),
                  "policy": str(args.checkpoint), "locomotion_backend": "unitree_rl_lab_go2_onnx",
                  "locomotion_sha256": sha256(args.checkpoint.read_bytes()).hexdigest(),
                  "locomotion_external_data_sha256": sha256(args.checkpoint.with_suffix(".onnx.data").read_bytes()).hexdigest(),
                  "physics_clock": clock, "passed": passed, "physical_outcome_passed": self.passed,
                  "failure": None if passed else self.failure or status,
                  "sim_time_s": self.sim_time_s, "goal_error_m": self.rows[-1]["goal_distance_m"],
                  "distance_travelled_m": travelled, "crate_side": self.crate_side,
                  "goals_visited": self.visited_goals, "goal_count": len(self.goals) if self.reference_only else len(self.judge.zones),
                  "contact_pairs": len(self.contacts), "base_contact_samples": sum(row["base_contact"] for row in self.rows),
                  "contact_telemetry_ok": self.contact_callbacks > 0 and self.contact_error is None,
                  "agent_steps": report.get("api_steps", 0), "agent_step_cap": args.max_steps,
                  "agent_status": status, "qa": self.answer_evaluation,
                  "visual_mode": report.get("visual_mode", "on-demand")}
        if not self.reference_only:
            result["acceptance"] = self.judge.report([(row["x_m"], row["y_m"]) for row in self.rows])
            result["terminal_reason"] = ("success" if passed else self.failure or status)
        if report.get("agent_mode") == "segment":
            result.update(agent_mode="segment", segments=report["segments"],
                          robot_tool_calls=report["robot_tool_calls"],
                          robot_tool_errors=report["robot_tool_errors"],
                          non_robot_steps=report["non_robot_steps"],
                          segment_errors=report["segment_errors"])
        elif report.get("action_options"):
            result.update(action_options=report["action_options"],
                          zoom_calls=report.get("zoom_calls", 0))
        if self.sdk2 is not None:
            result.update(agent_interface="sdk2-sim-v1", sdk2_query_count=report.get("sdk2_queries",0),
                          sdk2_settings=self.sdk2.cfg)
        write_json(self.output / "result.json", result)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
        return 0 if passed else 2


def main():
    from urbanverse_scene import open_world, prepare_glb_payload_support

    prepare_glb_payload_support()
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--task-specs", type=Path)
    parser.add_argument("--agent-interface",choices=("sdk2",),default="sdk2")
    parser.add_argument("--sdk2-config",type=Path)
    parser.add_argument("--sdk2-queries")
    parser.add_argument("--sdk2-exclude")
    parser.add_argument("--sdk2-no-posture",action="store_true")
    parser.add_argument("--hires-zoom-camera", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--codex-bin", default="codex")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--timeout-s", type=float, default=180.)
    parser.add_argument("--context-window", type=int, default=65536)
    parser.add_argument("--api-key-env", default="GO2_CODEX_API_KEY")
    provider = parser.add_mutually_exclusive_group(required=True)
    provider.add_argument("--terra-react", action="store_true")
    provider.add_argument("--terra-codex", action="store_true")
    provider.add_argument("--deepseek-react", action="store_true",
                          help="Direct non-streaming DeepSeek Responses tool loop for SDK2.")
    provider.add_argument("--deepseek-codex", action="store_true",
                          help="Codex CLI with the shared SDK2 tools and DeepSeek Responses.")
    provider.add_argument("--bailian-react", "--bailian-direct", dest="bailian_react", action="store_true",
                        help="Direct non-streaming Bailian Responses tool loop for SDK2.")
    provider.add_argument("--local-react", action="store_true",
                          help="Direct non-streaming local vLLM Responses tool loop for SDK2.")
    provider.add_argument("--bailian-codex", action="store_true",
                          help="Codex CLI with the shared SDK2 tools and Bailian Responses.")
    provider.add_argument("--local-codex", action="store_true",
                          help="Codex CLI with the shared SDK2 tools and local Responses.")
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(headless=True, device="cpu")
    args = parser.parse_args()
    react = args.bailian_react or args.deepseek_react or args.local_react or args.terra_react
    if not 1 <= args.max_steps <= 100 or not isfinite(args.timeout_s) or args.timeout_s <= 0:
        parser.error("Expected 1-100 decisions and a positive timeout.")
    pack = args.root.expanduser().resolve() / "craftbench"
    official = pack / "unitree-official"
    from craftbench_eval_specs import default_catalog, load_eval_spec, qualify_reference
    from urllib.parse import urlsplit

    task_id = {"path": "Path-04", "qa": "QA-04"}.get(args.task, args.task)
    try:
        live_catalog = Path(__file__).resolve().parent / "craftbench-tasks/front-v1/task-specs.json"
        catalog = args.task_specs or (live_catalog if live_catalog.is_file() else default_catalog())
        spec = load_eval_spec(catalog, task_id)
        catalog_data = json.loads(catalog.read_text())
        interface = args.agent_interface or (catalog_data.get("agent_interface","legacy") if isinstance(catalog_data,dict) else "legacy")
        config_args = args.sdk2_config or args.sdk2_queries or args.sdk2_exclude or args.sdk2_no_posture
        if config_args and args.agent_interface == "legacy":
            parser.error("SDK2 settings require the SDK2 agent interface")
        if config_args:
            interface = "sdk2"
        if react or args.bailian_codex or args.deepseek_codex or args.local_codex or args.terra_codex:
            if args.agent_interface == "legacy":
                parser.error("The selected provider requires SDK2.")
            interface = "sdk2"
        if args.terra_react or args.terra_codex:
            if args.api_key_env == "GO2_CODEX_API_KEY":
                args.api_key_env = "TERRA_API_KEY"
            if urlsplit(args.base_url).scheme != "https" or not args.model or not os.environ.get(args.api_key_env):
                parser.error("Invalid Terra HTTPS endpoint, model or missing credential.")
        if args.deepseek_react or args.deepseek_codex:
            if args.api_key_env == "GO2_CODEX_API_KEY":
                args.api_key_env = "DEEPSEEK_API_KEY"
            if urlsplit(args.base_url).scheme != "https" or not args.model or not os.environ.get(args.api_key_env):
                parser.error("Invalid DeepSeek HTTPS endpoint, model or missing credential.")
        if args.bailian_react or args.bailian_codex:
            if args.api_key_env == "GO2_CODEX_API_KEY":
                args.api_key_env = "BAILIAN_API_KEY"
            if not os.environ.get(args.api_key_env):
                parser.error("Missing Bailian API key.")
        if interface not in {"sdk2","legacy"}:
            parser.error("Unsupported agent interface")
        sdk_cfg = json.loads(args.sdk2_config.read_text()) if args.sdk2_config else {}
        for key in ("queries","exclude"):
            if getattr(args,"sdk2_"+key) is not None:
                sdk_cfg[key] = getattr(args,"sdk2_"+key)
        if args.sdk2_no_posture:
            sdk_cfg["posture"] = False
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    if spec.seed != SEED:
        parser.error(f"Expected reference seed {SEED}, found {spec.seed}.")
    from craftbench_prompts import task_instructions
    task_type, prompt = spec.task, task_instructions(
        spec, args.max_steps, sdk2=interface=="sdk2", tool_steps=interface=="sdk2"
    )
    args.private_instance_mask = (task_type == "search"
                                  or spec.acceptance.get("report_schema") == LEGACY_INSPECTION_REPORT)
    hires_opt = False
    for opt_env in ("GO2_SEGMENT_OPTIONS", "GO2_ACTION_OPTIONS"):
        raw_opts = os.environ.get(opt_env)
        if raw_opts:
            try:
                hires_opt = hires_opt or bool(json.loads(raw_opts).get("hires_zoom"))
            except (ValueError, AttributeError):
                pass
    args.hires_zoom_camera = bool(args.hires_zoom_camera or hires_opt)
    start_ground, support_colliders, goals = spec.start_xyz_m, spec.support_colliders, spec.goals_xyz_m
    x, y, z = start_ground
    facing = (x + cos(spec.spawn_yaw_rad), y + sin(spec.spawn_yaw_rad), z)
    args.scene = pack / spec.scene_file
    if spec.evidence.get("scene_sha256") and sha256(args.scene.read_bytes()).hexdigest() != spec.evidence["scene_sha256"]:
        parser.error("The scene has changed since reference qualification.")
    args.waypoint = (start_ground, facing)
    args.robot_usd = official / ROBOT_ASSET_REVISION / "Go2/usd/go2.usd"
    args.checkpoint = official / "policy-746ccdf/exported/policy.onnx"
    for path in (args.scene, args.robot_usd, args.checkpoint, args.checkpoint.with_suffix(".onnx.data")):
        if not path.is_file():
            parser.error(f"Required task or Go2 asset is missing: {path}")
    runtime = official / "policy-746ccdf/runtime-py310"
    if runtime.is_dir():
        sys.path.append(str(runtime))
    args.unitree_onnx = args.enable_cameras = True
    args.physics_only = args.record_video = args.chase_video_only = False
    args.output = args.output.expanduser().resolve()
    args.output.mkdir(parents=True, exist_ok=False)

    (args.output / "task_prompt.txt").write_text(prompt+"\n", encoding="utf8")
    app = env = episode = None
    try:
        app = AppLauncher(args).app
        from pole_agent import VelocityAction
        from pole_lidar import sample_lidar
        from pole_policy import verify_policy_contract
        from unitree_go2_policy import load_unitree_policy
        from urbanverse_go2 import ROBOT_PATH, WalkableSurface, _make_route_env, support_bounds

        stage = open_world(args.scene)
        bounds, marked = support_bounds(stage, support_colliders=support_colliders)
        env, _, clock = _make_route_env(args, stage, bounds)
        policy = load_unitree_policy(env, args.checkpoint)
        verify_policy_contract(env, policy)
        env.reset(seed=SEED)
        surface = WalkableSurface(marked, support_colliders=support_colliders)
        if surface.ground(*start_ground, margin=.14) is None:
            raise RuntimeError("The qualified start has no PhysX terrain support.")
        qualify_reference(surface, spec)
        qa_protocol = os.environ.get("GO2_QA_PROTOCOL", OPEN_PROTOCOL)
        episode = CraftBenchEpisode(env, policy, task_type, stage, args.output, start_ground=start_ground,
                                   support_colliders=support_colliders, goals=goals, acceptance=spec.acceptance,
                                   qa_protocol=qa_protocol)
        write_json(args.output / "qualification.json", spec.evidence)
        write_json(args.output / "acceptance.json", spec.acceptance)
        scanner = lambda: sample_lidar(episode, robot_prim=ROBOT_PATH)
        if interface=="sdk2":
            from go2_sdk2 import Go2SDK2
            episode.sdk2 = Go2SDK2(episode, scanner, sdk_cfg)
            manifest = episode.sdk2.manifest()
            visual_mode = os.environ.get("GO2_VISUAL_MODE", "on-demand")
            if visual_mode not in {"automatic", "on-demand"}:
                raise ValueError("GO2_VISUAL_MODE must be 'automatic' or 'on-demand'.")
            camera_names = {"GetImageSample", "GetFrontVideoFrame"}
            manifest.update(
                visual_mode=visual_mode,
                # This manifest describes the internal SDK2 service. The
                # directional wrapper and submission methods are added later
                # by Go2Tools, so do not claim this list is the model catalog.
                internal_camera_tools=sorted(
                    camera_names & {tool["name"] for tool in manifest["tools"]}
                ),
            )
            write_json(args.output / "sdk2_manifest.json", manifest)
        episode.execute(VelocityAction(0., 0., 0., .48, False))
        if episode.finished:
            return episode.write(args, {"status": "spawn_settle_failed"}, clock)
        cfg = dict(base_url=args.base_url, model=args.model, timeout_s=args.timeout_s,
                   context_window=args.context_window, api_key=os.environ.get(args.api_key_env, ""))
        common = dict(task=args.task, task_description=prompt, sdk2=episode.sdk2,
                      submit_answer=episode.submit_answer if task_type in {"qa", "inspection"} else None,
                      submit_target_image=episode.submit_target_image if episode.front_photo else None,
                      single_submission=spec.acceptance.get("single_submission", False),
                      max_steps=args.max_steps, output=args.output)
        recovery, integration = nullcontext(), nullcontext()
        if os.getenv("GO2_SEGMENT_REPLAY_FROM"):
            from segment_replay import replay_prefix
            recovery = replay_prefix(args.output)
            if os.getenv("GO2_SEGMENT_SPLIT_TICK") == "1":
                from segment_tick import split_tick
                integration = split_tick(episode)
        try:
            with recovery, integration:
                if react:
                    from go2_react import ReActConfig, run_react_episode
                    if args.local_react:
                        cfg.update(provider="local_react", api_key="local-craftbench")
                    elif args.terra_react:
                        cfg.update(provider="terra_react")
                    elif args.deepseek_react:
                        cfg.update(provider="deepseek_react")
                    report = run_react_episode(**common, config=ReActConfig(
                        **cfg))
                else:
                    from pole_codex_agent import CodexAgentConfig, run_codex_episode
                    if args.local_codex:
                        cfg.update(api_key="local-craftbench")
                    config = CodexAgentConfig(**cfg, codex_bin=args.codex_bin, bailian_direct=args.bailian_codex,
                                              deepseek_direct=args.deepseek_codex,
                                              terra_direct=args.terra_codex, sdk2_tool_steps=interface=="sdk2")
                    report = run_codex_episode(**common, config=config,
                                               observe=episode.sdk2.observe if episode.sdk2 else episode.observe,
                                               execute=episode.execute, sample_lidar=None if episode.sdk2 else scanner,
                                               continue_until_scored=True, motion_step_cap=100)
        except Exception:
            episode.write(args, {"status": "runner_error"}, clock)
            raise
        return episode.write(args, report, clock)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        if episode is not None:
            episode.close()
        try:
            if env is not None:
                env.close()
        finally:
            if app is not None:
                app.close(wait_for_replicator=False)


if __name__ == "__main__":
    raise SystemExit(main())
