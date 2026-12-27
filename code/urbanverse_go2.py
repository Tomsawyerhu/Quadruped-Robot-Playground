"""Qualify a Go2 reference route on the colliders of an imported UrbanVerse scene."""

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby
import json
from math import atan2, ceil, cos, exp, hypot, isclose, isfinite, pi, sin
from pathlib import Path
from random import Random


GROUND_NAMES = ("sidewalk", "pavement", "walkway", "plaza", "road", "ground", "terrain", "asphalt", "floor")
VIDEO_WIDTH, VIDEO_HEIGHT = 960, 540
HIRES_ZOOM_WIDTH, HIRES_ZOOM_HEIGHT = 1536, 1024
ENV_NAMESPACE = "/World/UrbanVerseGo2"
ROBOT_PATH = f"{ENV_NAMESPACE}/env_0/Go2"

def _walkable(path):
    return any(part.lower().startswith("walkable") for part in path.split("/"))


def _placeholder_plane(path):
    lowered = path.lower()
    return "/groundplane/" in lowered or lowered.endswith("/collisionplane")


def _road(path):
    return (not _placeholder_plane(path) and any(part.lower().startswith("nonwalkable")
                                                for part in path.split("/")))


def _support_path(path, marked):
    if _placeholder_plane(path):
        return False
    if marked:
        return _walkable(path)
    lowered = path.lower()
    return "nonwalkable" not in lowered and any(name in lowered for name in GROUND_NAMES)


def _is_robot(path):
    return path == ROBOT_PATH or path.startswith(ROBOT_PATH + "/")


def support_bounds(stage, *, support_colliders=()):
    from pxr import Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    requested = set(support_colliders)
    ranges = []
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if requested:
            if path not in requested or prim.GetTypeName() == "Plane":
                continue
            if _placeholder_plane(path) and not prim.IsA(UsdGeom.Mesh):
                continue
        elif not _support_path(path, _walkable(path)):
            continue
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        collision = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
        if collision is False:
            continue
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if box.IsEmpty():
            continue
        low, high = tuple(box.GetMin()), tuple(box.GetMax())
        if all(isfinite(value) for value in (*low, *high)) and min(high[0] - low[0], high[1] - low[1]) >= .65:
            ranges.append((path, low, high))
    if requested:
        missing = requested.difference(path for path, _, _ in ranges)
        if missing:
            raise ValueError(f"Support colliders must be enabled, finite collision shapes: {sorted(missing)}.")
        return [(low, high) for _, low, high in ranges], False
    marked = any(_walkable(path) for path, _, _ in ranges)
    return [(low, high) for path, low, high in ranges if _support_path(path, marked)], marked


class WalkableSurface:
    def __init__(self, marked, *, allow_road=False, support_colliders=()):
        from carb import Float3
        from omni.physx import get_physx_scene_query_interface

        self.vector = Float3
        self.query = get_physx_scene_query_interface()
        self.marked = marked
        self.allow_road = allow_road
        self.support_colliders = frozenset(support_colliders)

    def support(self, x, y, z, *, margin=.22):
        """Use the uppermost physical surface near z if it belongs to the task's allowed surfaces."""
        best = None

        def visit(hit):
            nonlocal best
            path = str(hit.collision)
            if _is_robot(path):
                return True
            height = z + margin - hit.distance
            if best is None or height > best[0]:
                best = height, float(hit.normal[2]), path
            return True

        self.query.raycast_all(self.vector(x, y, z + margin), self.vector(0., 0., -1.), 2. * margin, visit)
        if best is None or best[1] < .85:
            return None
        height, _, path = best
        if self.support_colliders:
            return (height, "terrain", path) if path in self.support_colliders else None
        if _support_path(path, self.marked):
            return height, "sidewalk", path
        if self.allow_road and _road(path):
            return height, "road", path
        return None

    def ground(self, x, y, z, *, margin=.22):
        hit = self.support(x, y, z, margin=margin)
        return hit[0] if hit is not None else None

    def clear(self, x, y, z, dx, dy, distance):
        hit = self.query.raycast_closest(self.vector(x, y, z), self.vector(dx, dy, 0.), distance)
        return not hit["hit"] or _is_robot(str(hit["collision"]))

    def segment(self, start, heading, distance):
        x, y, z = start
        dx, dy = cos(heading), sin(heading)
        supports = max(1, round(distance / .38))
        for index in range(supports + 1):
            advance = distance * index / supports
            points = [(x + dx * advance - dy * lateral, y + dy * advance + dx * lateral)
                      for lateral in (-.22, 0., .22)]
            heights = [self.ground(a, b, z, margin=.14) for a, b in points]
            if any(height is None for height in heights) or max(heights) - min(heights) > .10:
                return None
            z = heights[1]
            if index < supports:
                for (a, b), floor in zip(points, heights):
                    if any(not self.clear(a, b, floor + clearance, dx, dy, distance / supports + .22)
                           for clearance in (.18, .40)):
                        return None
        return x + dx * distance, y + dy * distance, z


def qualify_waypoints(surface, waypoints):
    first = tuple(waypoints[0])
    start_z = surface.ground(*first, margin=.14)
    if start_z is None:
        raise ValueError(f"The first waypoint is outside the imported walkable surface: {first}.")
    route = [(first[0], first[1], start_z)]
    for x, y, z in waypoints[1:]:
        ax, ay, _ = route[-1]
        distance = hypot(x - ax, y - ay)
        if distance < 1.:
            raise ValueError("Waypoints must be at least one meter apart.")
        end = surface.segment(route[-1], atan2(y - ay, x - ax), distance)
        if end is None or abs(end[2] - z) > .15:
            raise ValueError(f"PhysX cannot qualify the segment to waypoint {(x, y, z)}.")
        route.append(end)
    return route


def _register_imported_scene(stage, path, physics_dt):
    from isaacsim.core.simulation_manager import SimulationManager
    from pxr import PhysxSchema

    api = PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath(path))
    previous_dt = float(SimulationManager.get_physics_dt())
    registry = SimulationManager._physics_scene_apis
    repaired = path not in registry or not isclose(previous_dt, physics_dt)
    if repaired:
        # Isaac Sim 4.5 can clear its registry on OPENED after an imported PhysicsScene already exists.
        registry[path] = api
    return previous_dt, repaired


def _make_route_env(args, stage, bounds):
    import gymnasium as gym
    from isaaclab.sensors import CameraCfg
    import isaaclab.sim as sim
    from isaaclab.envs import manager_based_env
    import isaaclab_tasks  # noqa: F401  # registers the frozen policy environment
    from isaaclab_tasks.utils import parse_env_cfg

    from isaac_pole import TASK_ID
    from urbanverse_scene import physics_scene_paths

    cfg = parse_env_cfg(TASK_ID, device=args.device, num_envs=1)
    physics = physics_scene_paths(stage)
    if len(physics) > 1:
        raise ValueError(f"UrbanVerse route test expects one physics scene, found {physics}.")
    source_dt = repaired = None
    if physics:
        cfg.sim.physics_prim_path = str(physics[0])
        source_dt, repaired = _register_imported_scene(stage, cfg.sim.physics_prim_path, cfg.sim.dt)
    cfg.sim.enable_scene_query_support = True
    cfg.sim.render_interval = 5000 if args.headless else cfg.decimation
    cfg.scene.terrain = None
    cfg.scene.sky_light = None
    cfg.scene.filter_collisions = False
    cfg.scene.robot.prim_path = "{ENV_REGEX_NS}/Go2"
    if args.robot_usd is not None:
        cfg.scene.robot.spawn.usd_path = str(args.robot_usd)
    if args.unitree_onnx:
        from unitree_go2_policy import configure_unitree_go2

        configure_unitree_go2(cfg)
    cfg.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Go2/.*"
    cfg.observations.policy.enable_corruption = False
    cfg.events.add_base_mass = None
    cfg.events.base_external_force_torque = None
    cfg.events.reset_base.params["pose_range"] = {}
    cfg.events.reset_base.params["velocity_range"] = {}
    cfg.terminations.base_contact = None
    cfg.episode_length_s = 1000.
    cmd = cfg.commands.base_velocity
    cmd.resampling_time_range = (1000., 1000.)
    cmd.heading_command = False
    cmd.rel_standing_envs = 0.
    cmd.ranges.heading = None
    cmd.debug_vis = False

    robot_height = cfg.scene.robot.init_state.pos[2]
    if args.waypoint:
        x, y, z = args.waypoint[0]
        yaw = atan2(args.waypoint[1][1] - y, args.waypoint[1][0] - x)
        cfg.scene.robot.init_state.pos = (x, y, z + robot_height)
        cfg.scene.robot.init_state.rot = (cos(yaw / 2), 0., 0., sin(yaw / 2))
    else:
        low, high = bounds[0]
        cfg.scene.robot.init_state.pos = ((low[0] + high[0]) / 2, (low[1] + high[1]) / 2, high[2] + 15.)
    interactive_cameras = getattr(args, "interactive_cameras", False)
    if not args.physics_only and not args.chase_video_only:
        cfg.scene.front_camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Go2/base/FrontCamera",
            width=1152 if interactive_cameras else 384, height=768 if interactive_cameras else 256,
            data_types=["rgb"] if interactive_cameras else ["rgb", "distance_to_image_plane"], update_period=0.,
            spawn=sim.PinholeCameraCfg(focal_length=7., horizontal_aperture=24., clipping_range=(.06, 20.)),
            offset=CameraCfg.OffsetCfg(pos=(.23, 0., .17), rot=(cos(pi / 40), 0., sin(pi / 40), 0.), convention="world"),
        )
        if getattr(args, "private_instance_mask", False):
            # The scorer reads this channel. The robot receives the same RGB observation as before.
            cfg.scene.front_camera.data_types.append("instance_id_segmentation_fast")
            cfg.scene.front_camera.colorize_instance_id_segmentation = False
        if getattr(args, "hires_zoom_camera", False):
            # 4x linear resolution RGB-only twin of front_camera for autonomous region zoom().
            cfg.scene.front_camera_hires = CameraCfg(
                prim_path="{ENV_REGEX_NS}/Go2/base/FrontCameraHiRes",
                width=HIRES_ZOOM_WIDTH, height=HIRES_ZOOM_HEIGHT,
                data_types=["rgb"], update_period=0.,
                spawn=sim.PinholeCameraCfg(focal_length=7., horizontal_aperture=24., clipping_range=(.06, 20.)),
                offset=CameraCfg.OffsetCfg(pos=(.23, 0., .17), rot=(cos(pi / 40), 0., sin(pi / 40), 0.), convention="world"),
            )
    if args.record_video:
        cfg.scene.chase_camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/ChaseCamera",
            width=1280 if interactive_cameras else VIDEO_WIDTH,
            height=720 if interactive_cameras else VIDEO_HEIGHT,
            data_types=["rgb"], update_period=0.,
            spawn=sim.PinholeCameraCfg(focal_length=16.5, horizontal_aperture=24., clipping_range=(.06, 120.)),
        )

    base_scene = manager_based_env.InteractiveScene

    class StreetScene(base_scene):
        @property
        def env_ns(self):
            return ENV_NAMESPACE

    # The standard GridCloner rewrites its source environment transform. Keep the city props outside it.
    try:
        manager_based_env.InteractiveScene = StreetScene
        env = gym.make(TASK_ID, cfg=cfg).unwrapped
    finally:
        manager_based_env.InteractiveScene = base_scene
    native_dt = float(env.sim.get_physics_dt())
    if physics and not isclose(native_dt, cfg.sim.dt):
        _, repaired = _register_imported_scene(stage, cfg.sim.physics_prim_path, cfg.sim.dt)
        native_dt = float(env.sim.get_physics_dt())
    if not isclose(native_dt, cfg.sim.dt):
        env.close()
        raise RuntimeError(f"Native PhysX time step {native_dt} differs from Go2 policy time step {cfg.sim.dt}.")
    clock = dict(native_dt_s=native_dt, policy_dt_s=env.step_dt, native_dt_before_registration_s=source_dt,
                 imported_scene_registration_repaired=repaired)
    print(f"UrbanVerse physics clock {json.dumps(clock)}", flush=True)
    return env, robot_height, clock
