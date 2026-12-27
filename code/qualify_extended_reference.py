"""Walk one candidate branch with the original CraftBench proof protocol."""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import atan2, ceil, cos, dist, hypot, isfinite, sin
from pathlib import Path
import sys

from craftbench_acceptance import Judge, instance_pixels, make_rule, zone
from craftbench_eval_episode import CraftBenchEpisode, ROBOT_ASSET_REVISION, SEED, write_json


VISUAL_MIN_PIXELS = 12
FOLLOW_RADIUS_M = .30
OBSERVATION_RADIUS_M = .27
OBSERVATION_YAW_RAD = .10
CONTACT_MARGIN_M = 2.
CONTACT_FORCE_N = .05
GPU_CONTACT_PROTOCOL = "physx-gpu-world-contact-v1"
FLAME_VISIBILITY_MEASURE = "matched_flame_rgb_control_v1"
ARCHWAY_FLAME = "/CraftBenchExtended/InspectionDynamics/ArchwayFlame"


def clamp(value, limit):
    return max(-limit, min(limit, value))


def is_floor(path, supports):
    terrain = ("/Lane/", "/NearRoad/", "/NearBuffer/", "/Sidewalk/", "/WhiteLine/", "/YellowLine/")
    return (path in supports or (path.startswith("/World/Big_Block") and any(item in path for item in terrain))
            or (path.startswith("/World/flat_plane/") and "/GroundPlane/" in path))


class GpuContactProof:
    """Read robot/body contact pairs from the same GPU PhysX run as the trajectory."""

    def __init__(self, env, surface, route, supports):
        import carb
        import torch
        from isaacsim.core.simulation_manager import SimulationManager
        from urbanverse_go2 import _is_robot

        self.low = [min(point[axis] for point in route) - CONTACT_MARGIN_M for axis in range(3)]
        self.high = [max(point[axis] for point in route) + CONTACT_MARGIN_M for axis in range(3)]
        self.dt = float(env.sim.get_physics_dt())
        colliders = defaultdict(set)

        def hit(item):
            shape, actor = str(item.collision), str(item.rigid_body)
            if not (_is_robot(shape) or _is_robot(actor)):
                colliders[actor if actor.startswith("/") else shape].add(shape)
            return True

        surface.query.overlap_box(
            carb.Float3(*((b - a) / 2 for a, b in zip(self.low, self.high))),
            carb.Float3(*((a + b) / 2 for a, b in zip(self.low, self.high))),
            carb.Float4(0., 0., 0., 1.), hit, False,
        )
        # Actors with both terrain and obstacle shapes need separate filters.
        filter_floor = {}
        for actor, shapes in colliders.items():
            floor_shapes = {shape for shape in shapes if is_floor(shape, supports)}
            if not floor_shapes or shapes == floor_shapes:
                filter_floor[actor] = bool(floor_shapes)
            else:
                filter_floor.update({shape: shape in floor_shapes for shape in shapes})
        expected_bodies = list(env.scene["contact_forces"].body_physx_view.prim_paths)
        filters = sorted(filter_floor)
        if not filters or not expected_bodies:
            raise RuntimeError("PhysX overlap found no world colliders or robot links for contact reporting.")
        self.view = SimulationManager.get_physics_sim_view().create_rigid_contact_view(
            expected_bodies, filter_patterns=[filters] * len(expected_bodies)
        )
        self.bodies = list(self.view.sensor_paths)
        self.filters = [list(paths) for paths in self.view.filter_paths]
        if (set(self.bodies) != set(expected_bodies) or len(self.filters) != len(self.bodies)
                or any(set(paths) != set(filters) or len(paths) != len(filters) for paths in self.filters)):
            resolved = set(self.filters[0]) if self.filters else set()
            raise RuntimeError(f"PhysX contact view did not resolve all nearby colliders: {sorted(set(filters)-resolved)[:12]}.")
        self.ground = torch.tensor(
            [[body.endswith("_foot") and filter_floor[path] for path in paths]
             for body, paths in zip(self.bodies, self.filters)], dtype=torch.bool, device=env.device,
        )
        if not bool(self.ground.any()):
            raise RuntimeError("Contact view has no foot/support pairs.")
        self.samples = 0
        self.ground_support_samples = 0
        self.max_unmatched_force_n = 0.
        print(f"GPU contact view with {len(self.bodies)} robot links and {len(filters)} world actors", flush=True)

    def sample(self, episode):
        import torch

        x, y, z = episode.pose()[:3]
        if any(not lo + .5 <= v <= hi - .5 for v, lo, hi in zip((x, y, z), self.low, self.high)):
            raise RuntimeError("Go2 left the verified contact reporting region.")
        matrix = self.view.get_contact_force_matrix(self.dt)
        net = self.view.get_net_contact_forces(self.dt)
        mismatch = torch.linalg.vector_norm(net - matrix.sum(dim=1), dim=-1)
        max_mismatch = float(mismatch.max().item())
        if not isfinite(max_mismatch):
            raise RuntimeError("PhysX contact forces are nonfinite.")
        self.max_unmatched_force_n = max(self.max_unmatched_force_n, max_mismatch)
        if bool((mismatch > .25 + .005 * torch.linalg.vector_norm(net, dim=-1)).any()):
            raise RuntimeError(f"Filtered GPU contact telemetry missed a net force of {max_mismatch:.3f} N.")
        active = torch.linalg.vector_norm(matrix, dim=-1) >= CONTACT_FORCE_N
        self.samples += 1
        if bool((active & self.ground).any()):
            self.ground_support_samples += 1
        for link, collider in (active & ~self.ground).nonzero().tolist():
            pair = (self.bodies[link], self.filters[link][collider])
            if pair not in episode._seen_contacts:
                episode._seen_contacts.add(pair)
                episode.contacts.append({"time_s": episode.sim_time_s, "robot_shape": pair[0],
                                         "other_shape": pair[1], "force_n": float(matrix[link, collider].norm().item())})
        # CraftBenchEpisode writes this guarded counter as its contact receipt.
        # The accompanying metadata identifies these callbacks as tensor polling.
        if self.ground_support_samples:
            episode.contact_callbacks = self.samples

    def receipt(self):
        return {"protocol": GPU_CONTACT_PROTOCOL, "native_dt_s": self.dt, "samples": self.samples,
                "ground_support_samples": self.ground_support_samples, "force_threshold_n": CONTACT_FORCE_N,
                "max_unmatched_force_n": self.max_unmatched_force_n, "robot_links": self.bodies,
                "world_filters": self.filters[0], "covered_box_xyz_m": [self.low, self.high]}


class ReferenceWalk(CraftBenchEpisode):
    def _subscribe_contacts(self):
        if self.gpu_contact_proof is None:
            return super()._subscribe_contacts()
        return None

    def _score_tick(self):
        if self.ticks and self.gpu_contact_proof is not None and self.contact_error is None:
            try:
                self.gpu_contact_proof.sample(self)
            except (RuntimeError, ValueError) as error:
                self.contact_error = repr(error)
        super()._score_tick()
        recorder = getattr(self, "fpv_recorder", None)
        if recorder is not None and (recorder.ticks is None or self.ticks <= recorder.ticks):
            recorder.capture(self.ticks, self.env)

    def _reference_tick(self, distance, speed, gravity, dt):
        x, y = self.pose()[:2]
        self.fall_checker.tick(self.sim_time_s, x, y, gravity, dt)
        # The inspection checker stays open pending a report. Stop updating its
        # route after the last visit, but continue monitoring the robot's tilt.
        route_complete = self.task == "inspection" and len(self.checker.visits) == len(self.checker.zones)
        if not route_complete:
            self.checker.tick(self.sim_time_s, x, y, gravity, dt)
        self.failure = self.fall_checker.failure or self.checker.failure
        self.visited_goals = len(self.checker.visits)
        if self.task in {"path", "order", "inspection"}:
            self.goal = self.goals[min(self.visited_goals, len(self.goals) - 1)]
        if self.task in {"path", "order"}:
            self.passed = self.checker.passed and not self.pending_observations and self.failure is None


def reference_rule(plan, original):
    """Use the normal task judge with an unsigned search rule for proof capture."""
    family = plan["family"]
    goals = plan["goals_xyz_m"]
    if family == "inspection":
        # Preserve ordered station telemetry for the offline reference walk.
        return dict(original, report_schema="inspection-v1")
    if family == "qa":
        return original
    if family == "search":
        scoring_zone, = original["zones"]
        target = plan.get("target_xyz_m", plan["look_at_xyz_m"])
        if dist(target[:2], scoring_zone["xy_m"]) > .002 or original["target_prim"] != plan["target_prim"]:
            raise ValueError("Search target does not match the scoring rule.")
        unsigned_rule = make_rule(family, zones=[scoring_zone], target_prim=plan["target_prim"])
        for field in ("tag_prim", "min_tag_pixels"):
            if field in original:
                unsigned_rule[field] = original[field]
        return unsigned_rule
    if family == "order":
        names = plan.get("station_names") or [z["label"] for z in original["zones"]]
        if len(names) != len(goals) or len(goals) != len(original["zones"]):
            raise ValueError("Each ordered goal needs a named scoring zone.")
        zones = [zone(label, goal, old["radius_m"])
                 for label, goal, old in zip(names, goals, original["zones"])]
        if zones != original["zones"]:
            raise ValueError("Ordered goals do not match the scoring rule.")
        return make_rule(family, zones=zones)
    scoring_zone, = original["zones"]
    if dist(goals[-1][:2], scoring_zone["xy_m"]) > .002:
        raise ValueError("Path destination does not match the scoring rule.")
    references = plan.get("positive_references")
    if references is None:
        if len(plan["branch_labels"]) != len(plan["branches"]):
            raise ValueError("Each path branch needs its own label.")
        named_branches = zip(plan["branch_labels"], plan["branches"])
        references = {name: [point[:2] for point in branch] for name, branch in named_branches}
        if len(references) != len(plan["branches"]):
            raise ValueError("Path branches must have unique labels.")
        if len({tuple(map(tuple, points)) for points in references.values()}) != len(references):
            raise ValueError("Path branches must have different authored routes.")
    return make_rule(family, zones=[scoring_zone], references=references)


def route_observations(plan, rule, route):
    raw = [*plan.get("observations", ()), *plan.get("inspection_observations", ())]
    if plan["family"] == "inspection":
        planned = {item["prim"] for item in raw}
        for anomaly in rule["anomalies"]:
            if anomaly["prim"] in planned:
                continue
            index = min(range(1, len(route)), key=lambda i: dist(anomaly["xy_m"], route[i][:2]))
            raw.append({"prim": anomaly["prim"], "waypoint_index": index,
                        "look_at_xyz_m": [*anomaly["xy_m"], route[index][2]]})
    by_waypoint = defaultdict(list)
    for item in raw:
        index = item["waypoint_index"]
        aim = item["look_at_xyz_m"]
        pixels = item.get("min_visible_pixels", VISUAL_MIN_PIXELS)
        measure = item.get("visibility_measure")
        if measure is not None and (measure != FLAME_VISIBILITY_MEASURE
                                    or plan["id"] != "04-inspection-v1" or item["prim"] != ARCHWAY_FLAME):
            raise ValueError("RGB isolation is reserved for the authored Scene 04 archway flame.")
        if (type(index) is not int or not 0 <= index < len(route) or len(aim) != 3
                or not all(isfinite(value) for value in aim) or type(pixels) is not int or pixels < 1):
            raise ValueError(f"Invalid observation for waypoint {index!r}.")
        by_waypoint[index].append({**item, "min_visible_pixels": pixels})
    return by_waypoint


def configure(args, plan, route, has_observations):
    if plan.get("seed", SEED) != SEED:
        raise ValueError(f"Reference walks require seed {SEED}.")
    pack = args.root.resolve() / "craftbench"
    relative_scene = Path(plan["scene_file"])
    if len(relative_scene.parts) != 2 or relative_scene.parts[0] not in {"tasks", "worlds"}:
        raise ValueError("Use a scene layer inside the CraftBench pack.")
    official = pack / "unitree-official"
    args.scene = pack / relative_scene
    args.robot_usd = official / ROBOT_ASSET_REVISION / "Go2/usd/go2.usd"
    args.checkpoint = official / "policy-746ccdf/exported/policy.onnx"
    sys.path.append(str(official / "policy-746ccdf/runtime-py310"))
    x, y, z = route[0]
    yaw = plan["spawn_yaw_rad"]
    args.waypoint = (route[0], (x + cos(yaw), y + sin(yaw), z))
    args.task, args.max_steps = plan["id"], 0
    args.private_instance_mask = has_observations or plan["family"] in {"qa", "search"}
    args.hires_zoom_camera = has_observations and args.hires_observations
    args.enable_cameras = args.unitree_onnx = True
    args.physics_only = args.record_video = args.chase_video_only = False


def camera_evidence(episode, filename, prims=()):
    jpeg = episode.observe()["camera_jpeg"]
    (episode.output / filename).write_bytes(jpeg)
    camera = episode.env.scene["front_camera"].data
    return {prim: instance_pixels(camera, prim) for prim in prims}


def verify_direct_blocker(plan, route, surface, output):
    blocker = plan.get("blocking_prim")
    if not blocker:
        return
    x, y, z = route[0]
    dx, dy = route[-1][0] - x, route[-1][1] - y
    distance = hypot(dx, dy)
    if not distance:
        raise ValueError("A direct blocker check needs distinct start and goal poses.")
    hit = surface.query.raycast_closest(surface.vector(x, y, z + plan["direct_ray_height_m"]),
                                       surface.vector(dx / distance, dy / distance, 0.), distance)
    actual = str(hit["collision"]) if hit["hit"] else None
    blocked = actual == blocker or (actual is not None and actual.startswith(blocker + "/"))
    write_json(output / "layout-check.json", {"verified_direct_blocker": blocked,
               "direct_hit": actual, "expected_blocker": blocker})
    if not blocked:
        raise ValueError(f"Straight-line ray hit {actual!r}, expected {blocker}.")


def matched_flame_evidence(episode, stem, observation):
    """Measure the current flame against the archived same-pose no-fire image."""
    import numpy as np
    from PIL import Image

    from inspection_effect_evidence import count_visible_flame

    folder = Path(__file__).with_name("data") / "extended_tasks" / "inspection_controls" / "04-archway"
    control_proof = (folder / "proof.json").read_bytes()
    control_photo = folder / "observation-03.jpg"
    control_bytes = control_photo.read_bytes()
    expected = observation["visibility_control"]
    matched = json.loads(control_proof)
    at_camera = {"waypoint_index": observation["waypoint_index"], "look_at_xyz_m": observation["look_at_xyz_m"],
                 "time_s": episode.sim_time_s, "pose": list(episode.pose())}
    if (sha256(control_bytes).hexdigest() != expected["frame_sha256"]
            or sha256(control_proof).hexdigest() != expected["proof_sha256"]
            or matched["id"] != "04-inspection-v1"
            or any(matched[key] != expected[key] for key in ("plan_sha256", "scene_sha256"))
            or not any(view["frame"] == control_photo.name and all(view[key] == value for key, value in at_camera.items())
                       for view in matched["observations"])):
        raise RuntimeError("Scene 04 flame control does not match the actual reference pose, tick, or provenance.")

    jpeg = episode._camera_sample("front_camera")["camera_jpeg"]
    on = episode.env.scene["front_camera"].data.output["rgb"][0, :, :, :3].cpu().numpy().copy()
    with Image.open(control_photo) as image:
        off = np.asarray(image).copy()
    pixels = count_visible_flame(on, off)
    files = {"effect_on": f"{stem}-effect-on.png", "effect_off": f"{stem}-effect-off.jpg",
             "effect_control_proof": f"{stem}-effect-control.json"}
    Image.fromarray(on).save(episode.output / files["effect_on"], format="PNG")
    (episode.output / files["effect_off"]).write_bytes(control_bytes)
    (episode.output / files["effect_control_proof"]).write_bytes(control_proof)
    (episode.output / (stem + ".jpg")).write_bytes(jpeg)
    artifacts = {**files, **{f"{key}_sha256": sha256((episode.output / name).read_bytes()).hexdigest()
                            for key, name in files.items()}}
    return pixels, artifacts


def observation_evidence(episode, observation, sequence, observation_log):
    stem = f"observation-{sequence:02d}"
    prim = observation["prim"]
    image = stem + ".jpg"
    if observation.get("visibility_measure") == FLAME_VISIBILITY_MEASURE:
        pixels, artifacts = matched_flame_evidence(episode, stem, observation)
    else:
        pixels, artifacts = camera_evidence(episode, image, [prim])[prim], {}
    record = {**observation, **artifacts, "frame": image, "pixels": pixels, "pose": episode.pose(),
              "time_s": episode.sim_time_s, "passed": pixels >= observation["min_visible_pixels"]}
    if "front_camera_hires" in episode.env.scene.sensors:
        from PIL import Image

        path = episode.output / (stem + "-hires.jpg")
        Image.fromarray(episode.capture_hires_rgb()).save(path, quality=95)
        record["hires_frame"] = path.name
        record["hires_sha256"] = sha256(path.read_bytes()).hexdigest()
    observation_log.append(record)
    return record["passed"]


def radial_offset_command(reference_offset, camera_xy, target_xy, yaw):
    heading = atan2(camera_xy[1] - target_xy[1], camera_xy[0] - target_xy[0]) - yaw
    speed = reference_offset["radial_backoff_m_s"]
    return speed * cos(heading), speed * sin(heading), 0., reference_offset["duration_s"]


def walk_route(episode, plan, route, observations, proof, stage, args):
    from craftbench_front import save_capture
    from isaac_pole import delta_yaw
    from pole_agent import VelocityAction

    family = plan["family"]
    target_prim = plan.get("target_prim")
    target = plan.get("look_at_xyz_m")
    dt = plan.get("walk_dt", .24)
    if not isfinite(dt) or dt <= 0:
        raise ValueError("walk_dt must be a positive duration.")
    episode.execute(VelocityAction(0., 0., 0., .48, False))
    answer_prim = plan.get("spatial_answer_prim")
    prims = {name for name in (target_prim, answer_prim) if name}
    initial = camera_evidence(episode, "start.jpg", prims)
    proof["initial_pixels"] = initial.get(target_prim)
    if answer_prim:
        proof["spatial_answer_initial_pixels"] = initial[answer_prim]
    if args.front_reference:
        save_capture(episode.output, "initial", episode, stage, target_prim, args.scene,
                     target_xy=episode.checker.current_zone["xy_m"], tag_prim=episode.checker.rule.get("tag_prim"))
    if family == "search":
        episode.checker.view(episode.sim_time_s, *episode.pose()[:2], proof["initial_pixels"])

    length = sum(dist(a[:2], b[:2]) for a, b in zip(route, route[1:]))
    approach_photos = family == "order" and plan.get("order_approach_photos", False)
    approaches = []
    recorded_stations = set()
    if approach_photos:
        proof["order_approaches"] = approaches
    steps = ceil((length / .205 + 20. + 5. * episode.pending_observations
                  + (12. if approach_photos else 0.)) / dt)
    index = 0 if observations.get(0) else 1
    for step in range(steps):
        if episode.finished or episode.failure:
            break
        x, y, _, yaw = episode.pose()
        gx, gy = route[index][:2]
        gap = hypot(gx - x, gy - y)
        pending = observations.get(index)
        if gap <= OBSERVATION_RADIUS_M and pending:
            observation = pending[0]
            tx, ty = observation["look_at_xyz_m"][:2]
            error = delta_yaw(atan2(ty - y, tx - x), yaw)
            if abs(error) >= OBSERVATION_YAW_RAD:
                episode.execute(VelocityAction(0., 0., clamp(2. * error, .8), dt, False))
                continue
            episode.execute(VelocityAction(0., 0., 0., .32, False))
            if episode.failure or not observation_evidence(episode, observation,
                    len(proof["observations"]) + 1, proof["observations"]):
                episode.failure = episode.failure or "observation_insufficient_pixels"
                break
            pending.pop(0)
            episode.pending_observations -= 1
            if not episode.pending_observations and episode.checker.passed:
                episode.passed = True
            continue
        if gap <= plan.get("switch_at", FOLLOW_RADIUS_M) and index < len(route) - 1 and not pending:
            index += 1
            gx, gy = route[index][:2]
            gap = hypot(gx - x, gy - y)
        station = episode.visited_goals + 1
        if (approach_photos and station <= len(episode.goals) and station not in recorded_stations
                and dist((gx, gy), episode.goals[episode.visited_goals][:2]) < .002
                and .65 <= gap <= 1.15):
            error = delta_yaw(atan2(gy - y, gx - x), yaw)
            if abs(error) >= .15:
                episode.execute(VelocityAction(0., 0., clamp(2. * error, .7), dt, False))
                continue
            image = episode.output / f"station-{station}-approach.jpg"
            if "front_camera_hires" in episode.env.scene.sensors:
                from PIL import Image

                Image.fromarray(episode.capture_hires_rgb()).save(image, quality=95)
            else:
                camera_evidence(episode, image.name)
            approaches.append({"station": station, "time_s": episode.sim_time_s, "pose": episode.pose(),
                               "frame": image.name, "sha256": sha256(image.read_bytes()).hexdigest()})
            recorded_stations.add(station)
        if step % 25 == 0:
            print("reference step", step, "waypoint", index, "pose", x, y,
                  "visits", episode.visited_goals, flush=True)
        if gap < OBSERVATION_RADIUS_M and index == len(route) - 1 and not observations.get(index):
            if family == "inspection" and episode.visited_goals == len(episode.checker.zones):
                episode.passed = episode.pending_observations == 0
                break
            if target is not None and family in {"qa", "search"}:
                error = delta_yaw(atan2(target[1] - y, target[0] - x), yaw)
                if abs(error) >= OBSERVATION_YAW_RAD:
                    episode.execute(VelocityAction(0., 0., clamp(2. * error, .8), dt, False))
                    continue
                episode.execute(VelocityAction(0., 0., 0., .32, False))
                pixels = camera_evidence(episode, "evidence.jpg", {target_prim, *plan.get("proof_prims", ())})
                proof["final_pixels"] = pixels[target_prim]
                proof["proof_pixels"] = {prim: pixels[prim] for prim in plan.get("proof_prims", ())}
                if args.front_reference:
                    save_capture(episode.output, "front", episode, stage, target_prim, args.scene,
                                 target_xy=episode.checker.current_zone["xy_m"], tag_prim=episode.checker.rule.get("tag_prim"))
                if family == "search":
                    episode.checker.view(episode.sim_time_s, *episode.pose()[:2], pixels[target_prim])
                    episode.passed = (episode.checker.passed and pixels[target_prim] >= 160
                                      and episode.failure is None and not episode.pending_observations)
                else:
                    episode.passed = (min(pixels.values()) >= VISUAL_MIN_PIXELS and episode.failure is None
                                      and not episode.pending_observations)
                episode.visited_goals = int(episode.passed)
                break
        bearing = atan2(gy - y, gx - x)
        turn = clamp(2. * delta_yaw(bearing, yaw), 1.)
        error = delta_yaw(bearing, yaw + .5 * dt * turn)
        speed = min(plan.get("walk_speed", .47), 1.45 * gap)
        previous_goals = episode.visited_goals
        episode.execute(VelocityAction(speed * cos(error), clamp(speed * sin(error), .27), turn, dt, False))
        if family == "order" and episode.visited_goals > previous_goals:
            camera_evidence(episode, f"station-{episode.visited_goals}.jpg")


def main():
    from urbanverse_scene import open_world, prepare_glb_payload_support

    prepare_glb_payload_support()
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Parent of the CraftBench scene pack.")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--branch", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--acceptance", type=Path, help="Rules file. Defaults to the parent of the plan directory.")
    parser.add_argument("--front-reference", action="store_true", help="With search, save paired RGB and private masks.")
    parser.add_argument("--hires-observations", action=argparse.BooleanOptionalAction, default=True)
    recording = parser.add_mutually_exclusive_group()
    recording.add_argument("--record-fpv", action="store_true", help="Record the positive reference walk as it runs.")
    recording.add_argument("--record-fpv-ticks", type=int, help="Record a positive reference walk with its known tick count.")
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(headless=True, device="cuda")
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    family = plan["family"]
    if family not in {"path", "order", "qa", "search", "inspection"} or not 0 <= args.branch < len(plan["branches"]):
        parser.error("Expected a known family and a valid branch index.")
    acceptance = args.acceptance or args.plan.parent.parent / "acceptance.json"
    rule = reference_rule(plan, json.loads(acceptance.read_text(encoding="utf-8"))["rules"][plan["id"]])
    route = list(map(tuple, plan["branches"][args.branch]))
    goals = tuple(map(tuple, plan["goals_xyz_m"]))
    if len(route) < 2 or not goals or route[-1] != goals[-1]:
        parser.error("The branch must have a start and reach the final authored goal exactly.")
    direct = plan.get("negative_control") is True
    if direct and (family != "path" or len(route) != 2):
        parser.error("A direct negative control requires exactly one path segment.")
    if family in {"qa", "search"} and not (plan.get("target_prim") and plan.get("look_at_xyz_m")):
        parser.error("QA and search need an authored target prim and observation aim point.")
    if args.front_reference and family != "search":
        parser.error("Paired front reference capture is available for search.")
    reference_offset = plan.get("reference_offset")
    if reference_offset is not None and (
            family != "search" or not isinstance(reference_offset, dict)
            or set(reference_offset) != {"radial_backoff_m_s", "duration_s"}
            or not all(type(value) in {int, float} and isfinite(value) for value in reference_offset.values())
            or not .08 <= reference_offset["radial_backoff_m_s"] <= .25
            or not .20 <= reference_offset["duration_s"] <= .85):
        parser.error("A search reference offset requires a bounded radial backoff speed and duration.")
    wants_video = args.record_fpv or args.record_fpv_ticks is not None
    if wants_video and (direct or (args.record_fpv_ticks is not None and args.record_fpv_ticks <= 1)):
        parser.error("Video requires a positive reference walk and a valid tick count if supplied.")
    observations = route_observations(plan, rule, route)
    configure(args, plan, route, bool(observations or plan.get("order_approach_photos")))
    args.output.mkdir(parents=True, exist_ok=False)

    app = AppLauncher(args).app
    env = episode = recorder = None
    try:
        from pole_policy import verify_policy_contract
        from pxr import Sdf
        from unitree_go2_policy import load_unitree_policy
        from urbanverse_go2 import WalkableSurface, _make_route_env, qualify_waypoints, support_bounds

        stage = open_world(args.scene)
        if Sdf.FileFormat.FindByExtension("glb", "usd") is None:
            raise RuntimeError("Isaac's GLB reader is required for the original UrbanVerse assets.")
        supports = plan["support_colliders"]
        bounds, marked = support_bounds(stage, support_colliders=supports)
        env, _, clock = _make_route_env(args, stage, bounds)
        policy = load_unitree_policy(env, args.checkpoint)
        verify_policy_contract(env, policy)
        env.reset(seed=SEED)
        surface = WalkableSurface(marked, support_colliders=supports)
        verify_direct_blocker(plan, route, surface, args.output)
        route = qualify_waypoints(surface, route[:1]) + route[1:] if direct else qualify_waypoints(surface, route)
        print("geometry pass", route, flush=True)
        prims = {item["prim"] for items in observations.values() for item in items}
        if plan.get("target_prim"):
            prims.update({plan["target_prim"], *plan.get("proof_prims", ())})
        if rule.get("tag_prim"):
            prims.add(rule["tag_prim"])
        for prim in sorted(prims):
            if not stage.GetPrimAtPath(prim).IsValid():
                raise ValueError(f"Observation prim does not exist: {prim}")

        episode = ReferenceWalk.__new__(ReferenceWalk)
        episode.checker = Judge(rule)
        episode.fall_checker = Judge(make_rule("qa", answers=["unsubmitted"]))
        episode.pending_observations = sum(map(len, observations.values()))
        episode.gpu_contact_proof = GpuContactProof(env, surface, route, supports) if args.device.startswith("cuda") else None
        if wants_video:
            from replay.fpv_recorder import FPVRecorder

            recorder = FPVRecorder(args.output, args.record_fpv_ticks)
            recorder.__enter__()
            episode.fpv_recorder = recorder
        episode.__init__(env, policy, family, stage, args.output, start_ground=route[0],
                         support_colliders=supports, goals=goals, reference_only=True)
        proof = {"id": args.task, "branch": args.branch, "route": route,
                 "scene_sha256": sha256(args.scene.read_bytes()).hexdigest(),
                 "plan_sha256": sha256(args.plan.read_bytes()).hexdigest(), "initial_pixels": None,
                 "final_pixels": None, "proof_pixels": {}, "negative_control": direct, "observations": []}
        try:
            walk_route(episode, plan, route, observations, proof, stage, args)
            camera_evidence(episode, "finish.jpg")
        except Exception as exc:
            episode.passed = False
            episode.failure = episode.failure or "reference_runtime_error"
            proof["error"] = f"{type(exc).__name__}: {exc}"
            print(proof["error"], file=sys.stderr, flush=True)
        proof.update(visits=episode.checker.visits, views=episode.checker.views)
        if episode.gpu_contact_proof is not None:
            proof["gpu_contacts"] = episode.gpu_contact_proof.receipt()
        write_json(args.output / "proof.json", proof)
        status = episode.write(args, {"status": "qualification_reference"}, clock)
        if recorder is not None and status == 0:
            if args.record_fpv_ticks is not None and episode.ticks != args.record_fpv_ticks:
                raise RuntimeError(f"Recorded walk ended at tick {episode.ticks}, expected {args.record_fpv_ticks}.")
            video = recorder.finish(final_tick=episode.ticks, env=episode.env)
            recorder.video.replace(args.output / "reference-fpv.mp4")
            write_json(args.output / "reference-fpv.json", {"scene_sha256": proof["scene_sha256"],
                       "plan_sha256": proof["plan_sha256"], "video": video})
        if args.front_reference and status == 0:
            from craftbench_front import save_capture
            from pole_agent import VelocityAction

            # Shift a physical camera after sealing the branch evidence, as in the original runner.
            episode.passed = False
            if reference_offset is None:
                episode.execute(VelocityAction(0., .18, .36, .58, False))
            else:
                px, py, _ = episode.env.scene["front_camera"].data.pos_w[0].tolist()
                command = radial_offset_command(reference_offset, (px, py), episode.checker.current_zone["xy_m"],
                                                episode.pose()[3])
                episode.execute(VelocityAction(*command, False))
            episode.execute(VelocityAction(0., 0., 0., .24, False))
            if not episode.failure and not episode.contacts:
                save_capture(args.output, "offset", episode, stage, plan["target_prim"], args.scene,
                             target_xy=episode.checker.current_zone["xy_m"], tag_prim=episode.checker.rule.get("tag_prim"))
        return status
    except Exception as exc:
        write_json(args.output / "error.json", {"task_id": args.task, "branch": args.branch,
                   "error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        if recorder is not None and recorder.process is not None:
            recorder.__exit__(None, None, None)
        if episode is not None and hasattr(episode, "_contact_subscription"):
            episode.close()
        if env is not None:
            env.close()
        app.close(wait_for_replicator=False)


if __name__ == "__main__":
    raise SystemExit(main())
