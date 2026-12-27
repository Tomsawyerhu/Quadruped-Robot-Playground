"""Render a trajectory reconstruction with the original Go2 and its mounted camera.

The physical capture is read-only. The second Isaac session displays a separate
articulation at reconstructed poses, with its physics clock held fixed.
Use --phase render to reuse logged.physical.npz and logged.physical.json.
"""
from __future__ import annotations

import argparse
import csv
import json
from math import atan2, cos, degrees, dist, remainder, sin, tau
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import render_logged as logged
from fpv_recorder import FPVRecorder, require
from record_replay import launch, setup, write

RENDERER = "unitree-go2-mounted-front-camera-v1"


def quaternion(roll, pitch, yaw):
    """ZYX orientation as a wxyz unit quaternion for Isaac Lab."""
    cr, sr = cos(roll/2), sin(roll/2)
    cp, sp = cos(pitch/2), sin(pitch/2)
    cy, sy = cos(yaw/2), sin(yaw/2)
    return (cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy,
            cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy)


def read_camera(sensor, row, target):
    """Read the rendered camera pose, undo its mount and compare to the CSV."""
    import numpy as np
    from pole_lidar import _body_rotation

    observed = np.eye(4)
    observed[3, :3] = sensor.pos_w[0].tolist()
    # ROS camera axes are right, down, forward. USD uses right, up, back.
    rotation = np.asarray(_body_rotation(sensor.quat_w_ros[0].tolist())) @ np.diag((1., -1., -1.))
    observed[:3, :3] = rotation.T
    body = rotation @ logged.mount().T
    residual = dict(xyz_m=dist(row[:3], observed[3, :3] - body @ logged.OFFSET),
                    yaw_deg=degrees(abs(remainder(atan2(body[1,0], body[0,0]) - row[3], tau))),
                    gravity_z=abs(-float(body[2,2]) - row[4]),
                    usd_matrix_max_abs=float(np.abs(observed-target).max()))
    # Float32 sensor readback at ~700 m world coordinates. These checks only
    # validate camera placement. Physical errors are independently rechecked.
    require(residual["xyz_m"] < .0002 and residual["yaw_deg"] < .002 and
            residual["gravity_z"] < 2e-5 and residual["usd_matrix_max_abs"] < .0002 and
            float(np.abs(observed[:3, :3]-target[:3, :3]).max()) < 2e-5,
            f"Native Go2 camera does not follow the requested transform: {residual}")
    return observed, residual


def draw(args, env, plan, track, root, work):
    import numpy as np
    import torch

    robot = env.scene["robot"]
    camera = env.scene["front_camera"]
    with np.load(args.output.with_suffix(".physical.npz"), allow_pickle=False) as capture:
        joints = capture["joint_pos"]
        require(tuple(capture["joint_names"]) == tuple(robot.joint_names) and
                joints.shape == (plan.ticks+1, 12) and np.isfinite(joints).all(), "Joint capture mismatch")
    joints = torch.as_tensor(joints, device=robot.device)
    frozen = (env.common_step_counter, env._sim_step_counter, env.sim.current_time)
    limits, clamped = {}, 0
    maximum_translation_roundtrip = 0.
    path = work / "logged.camera.csv"
    with FPVRecorder(work, plan.ticks) as writer, torch.inference_mode(), path.open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["frame","tick","time_s","x_m","y_m","z_m","yaw_rad","gravity_z",
                      "estimated_roll_rad","estimated_pitch_rad"] +
                     [f"usd_{i}{j}" for i in range(4) for j in range(4)])
        for frame in range(writer.total):
            tick = min(frame*2, plan.ticks)
            row = track[tick]
            target, rpy = logged.camera_pose(row, root[tick, 3:7], plan.trajectory_sha256, tick)
            pose = joints.new_tensor([[*row[:3], *quaternion(*rpy)]])
            q = joints[tick:tick+1]
            # Write only to this independent display articulation. No simulator step.
            robot.write_root_pose_to_sim(pose.clone())
            robot.write_root_velocity_to_sim(pose.new_zeros((1,6)))
            robot.write_joint_state_to_sim(q.clone(), torch.zeros_like(q))
            env.sim.forward()
            view = robot.root_physx_view
            x = view.get_root_transforms()[0]
            r = x[[6,3,4,5]]
            # Writing an articulation through its center of mass can round a display-only
            # coordinate by a float32 ULP. This never affects the separate physics audit.
            xyz = pose[0, :3]
            ulp = (torch.nextafter(xyz.abs(), torch.full_like(xyz, float("inf"))) - xyz.abs())
            delta = (x[:3] - xyz).abs()
            maximum_translation_roundtrip = max(maximum_translation_roundtrip, float(delta.max()))
            require(bool((delta <= ulp).all()) and torch.equal(view.get_dof_positions()[0], q[0]) and
                    min((r-pose[0,3:]).abs().max().item(), (r+pose[0,3:]).abs().max().item()) <= 2.e-6,
                    f"Go2 pose or joint readback failed at tick {tick} delta_xyz={(x[:3]-pose[0,:3]).tolist()} delta_q={(view.get_dof_positions()[0]-q[0]).abs().max()}")
            writer.capture(tick, env)
            require(frozen == (env.common_step_counter, env._sim_step_counter, env.sim.current_time),
                    "The physical clock advanced during reconstruction")
            observed, errors = read_camera(camera.data, row, target)
            for key, value in errors.items():
                limits[key] = max(limits.get(key,0.), value)
            clamped += int(abs(row[4]) > 1.)
            out.writerow([frame,tick,tick/50,*row,*rpy[:2],*observed.ravel().tolist()])
            if frame % 50 == 0 or tick == plan.ticks:
                logged.progress(args, "render", tick=tick, ticks=plan.ticks, frames=writer.count)
        result = writer.finish()
        writer.video.replace(work / "logged.mp4")
    return result, dict(frames_checked=result["frames"], observed_maximum=limits,
                        display_root_roundtrip_m=maximum_translation_roundtrip,
                        rounded_gravity_samples_clamped=clamped, physics_steps_during_render=0,
                        scope="Display robot pose, replicated joints and actual mounted camera transform")


def render(args, plan, spec, track):
    from urbanverse_scene import open_world

    report, root, _ = logged.read_capture(args, plan)
    destination = args.output.parent
    exports = ("logged.camera.csv", "logged.mp4", "logged.json")
    require(args.replace or not any((destination/name).exists() for name in exports),
            "Reconstruction exists. Use --phase render --replace to change the rendered output only.")
    app = env = None
    try:
        logged.progress(args, "launch", ticks=plan.ticks)
        app = launch(args, plan, spec)
        from urbanverse_go2 import ROBOT_PATH, _make_route_env, support_bounds

        logged.progress(args, "load", ticks=plan.ticks)
        stage = open_world(args.scene)
        bounds, _ = support_bounds(stage, support_colliders=spec.support_colliders)
        env, _, _ = _make_route_env(args, stage, bounds)
        env.reset(seed=spec.seed)
        camera_path = ROBOT_PATH + "/base/FrontCamera"
        require(stage.GetPrimAtPath(camera_path).IsValid(), "Missing Go2 front camera")
        with TemporaryDirectory(dir=destination, prefix=".go2-logged-") as temp:
            work = Path(temp)
            video, checks = draw(args, env, plan, track, root, work)
            require(logged.digest(args.output.with_suffix(".physical.npz")) == report["capture_sha256"] and
                    json.loads(args.output.with_suffix(".physical.json").read_bytes()) == report,
                    "Independent physical capture changed")
            result = dict(**logged.identify(plan), source=logged.SOURCE, renderer=RENDERER,
                          label="Raw trajectory-driven Go2 view reconstruction with roll, pitch, and joint posture estimated from independent simulation.",
                          is_physical_replay=False, dynamics=report["comparison"],
                          physical_report="logged.physical.json",
                          physical_report_sha256=logged.digest(args.output.with_suffix(".physical.json")),
                          physical_capture_sha256=report["capture_sha256"],
                          camera=dict(prim=camera_path, xyz_source="trajectory.csv: x_m, y_m, z_m",
                                      yaw_source="trajectory.csv: yaw_rad",
                                      tilt_magnitude="acos(-clip(trajectory.csv gravity_z, -1, 1))",
                                      roll_pitch="estimated from logged inclination and replay tilt direction",
                                      tilt_direction="horizontal body gravity in independent 50 Hz simulation",
                                      joints="estimated by the same policy in the independent simulation",
                                      position_offset_m=logged.OFFSET, pitch_offset_rad=logged.MOUNT_PITCH,
                                      focal_length=7., horizontal_aperture=24., clipping_range_m=[.06,20.],
                                      scene="Unitree Go2 USD, original attached FPV sensor, frozen physics",
                                      matrix_file=exports[0], matrix_sha256=logged.digest(work / exports[0])),
                          camera_checks=checks, video=video, wall_s=round(monotonic()-args.started, 3))
            if plan.trajectory_sha256 == logged.RIGHT_ROLL:
                result["camera"].update(
                    tilt_direction="independent 50 Hz simulation through tick 828, then right roll estimated from terminal image",
                    roll_pitch="estimated, rightward fall from tick 829 uses recorded inclination as roll and zero pitch",
                    roll_estimate_start_tick=829)
            write(work / "logged.json", result)
            for name in exports:
                (work / name).replace(destination / name)
            logged.progress(args, "done", tick=plan.ticks, ticks=plan.ticks, frames=video["frames"])
            print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    except BaseException as exc:
        import traceback
        traceback.print_exc()
        logged.progress(args, 'failed', message=str(exc)[:600], ticks=plan.ticks)
        raise
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            if app is not None:
                app.close(wait_for_replicator=False)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--trajectory", type=Path, help="Original trajectory.csv. Required for portable JSON plans")
    cli.add_argument("--code", type=Path, default=Path(__file__).resolve().parent.parent)
    cli.add_argument("--root", type=Path, default=os.environ.get("GO2_ROOT"))
    cli.add_argument("--task-specs", type=Path)
    cli.add_argument("--kit-root", type=Path)
    cli.add_argument("--kit-args", "--kit_args", default="")
    cli.add_argument("--queries", type=Path, help="Optional original SDK2 journal for the capture phase")
    cli.add_argument("--output", type=Path, required=True, help="Separate destination named logged.mp4")
    cli.add_argument("--phase", choices=("all","capture","render"), default="all")
    cli.add_argument("--check-only", action="store_true")
    cli.add_argument("--replace", action="store_true", help="Replace only a previous reconstruction")
    args = cli.parse_args()
    args.started = monotonic()
    args.output = args.output.expanduser().absolute()
    require(args.output.name == "logged.mp4", "Output must be named logged.mp4")
    if not args.trajectory and args.plan.is_dir():
        folder = args.plan / "raw" if (args.plan / "raw").is_dir() else args.plan
        args.trajectory = folder / "trajectory.csv"
    require(args.trajectory, "Provide the original --trajectory CSV")
    for suffix in (".json",".mp4",".camera.csv",".progress.json",".physical.npz",".physical.json"):
        dst = args.output.with_suffix(suffix)
        require(not dst.is_symlink() and dst.resolve() not in (args.plan.resolve(), args.trajectory.resolve()),
                "Destination overlaps source data")
    args.code = args.code.expanduser().resolve()
    sys.path.insert(0, str(args.code))
    args.task_specs = (args.task_specs or args.code / "data/task-specs.json").resolve()
    plan = logged.load_plan(args.plan)
    track = logged.input_csv(args.trajectory, plan)
    spec = setup(args, plan)
    if args.check_only:
        print(json.dumps(dict(**logged.identify(plan), source=logged.SOURCE, renderer=RENDERER, rows=len(track))))
        return
    require(args.root, "Pass --root or set GO2_ROOT")
    # Capture in its own process. Reuse any existing physical evidence without overwriting it.
    if args.phase != "render" and not args.output.with_suffix(".physical.json").exists():
        options = [item for item in sys.argv[1:] if item != "--replace"]
        subprocess.run([sys.executable, "-u", logged.__file__, *options, "--phase", "capture"], check=True)
    if args.phase == "capture":
        logged.read_capture(args, plan)
        return
    for key, value in {"OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"2","PXR_WORK_THREAD_LIMIT":"3",
                       "OMNI_TELEMETRY_DISABLE_ANONYMOUS_DATA":"1","PYTHONUTF8":"1"}.items():
        os.environ.setdefault(key, value)
    vk = Path("/usr/share/vulkan/icd.d/nvidia_icd.json")
    if vk.is_file():
        os.environ.setdefault("VK_ICD_FILENAMES", str(vk))
    try:
        render(args, plan, spec, track)
    except BaseException as exc:
        logged.progress(args, "failed", step="render", error_type=type(exc).__name__, message=str(exc)[:360])
        raise


if __name__ == "__main__":
    main()
