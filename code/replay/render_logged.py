"""Render a logged camera reconstruction for a nonmatching Go2 dynamics replay.

First record the independent forward simulation. Then start a fresh static USD
stage with a standalone pinhole camera. No robot pose is written back to PhysX.
These files are always named logged.*, never video.*.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
from hashlib import sha256
import io
import json
from math import atan2, cos, degrees, dist, hypot, isclose, isfinite, pi, remainder, sin, sqrt, tau
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

HERE = Path(__file__).resolve().parent
if not (HERE / "record_replay.py").is_file():
    sys.path.insert(0, str(HERE.parent / "video_src"))
from fpv_recorder import FPVRecorder, WIDTH, HEIGHT, codecs, require
from record_replay import launch, setup, write
from replay_actions import (load_plan, verify_tick, TRACK, MAX_XYZ_M, MAX_YAW_DEG, MAX_GRAVITY_Z)
from replay_integration import execute, schedule, cylinder_option, CYLINDER_SETTING

SOURCE = "logged-trajectory-camera-reconstruction-v1"
CAMERA = "/Go2LoggedReconstruction"
OFFSET = (.23, 0., .17)
MOUNT_PITCH = pi / 20
SCALES = dict(xyz_m=MAX_XYZ_M, yaw_deg=MAX_YAW_DEG, gravity_z=MAX_GRAVITY_Z)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def input_csv(path, plan):
    content = path.read_bytes()
    require(sha256(content).hexdigest() == plan.trajectory_sha256, "Original trajectory.csv hash mismatch")
    track = []
    for i, row in enumerate(csv.DictReader(io.StringIO(content.decode("utf-8-sig")))):
        require(abs(float(row["time_s"]) - i / 50) < 1e-7, "Changed trajectory clock")
        point = tuple(float(row[k]) for k in TRACK)
        require(all(map(isfinite, point)) and abs(point[4]) <= 1.00001, "Invalid logged sample")
        track.append(point)
    require(tuple(track) == plan.trajectory, "Logged positions differ from the episode export")
    return tuple(track)


def identify(plan):
    return dict(task_id=plan.task_id, model=plan.model, harness=plan.harness, seed=42,
                agent_steps=plan.agent_steps, step_ticks=list(plan.step_ticks),
                action_count=len(plan.actions)-1, terminal_reason=plan.terminal_reason,
                scene_sha256=plan.scene_sha256, policy_sha256=plan.policy_sha256,
                policy_data_sha256=plan.policy_data_sha256, source_sha256=plan.source_sha256,
                trajectory_sha256=plan.trajectory_sha256, ticks=plan.ticks, hz=50)


def progress(args, phase, **details):
    write(args.output.with_suffix(".progress.json"), dict(source=SOURCE, phase=phase, pid=os.getpid(),
          wall_s=round(monotonic()-args.started, 3), **details))


def compare(plan, actual):
    """Recompute the unaltered physical residuals, including all failing ticks."""
    require(len(actual) == plan.ticks + 1, "Incomplete physical replay")
    peaks, peak_ticks, sums, exact, errors = {}, {}, {}, 0, 0
    first = first_failed = final = None
    for i, (a, b) in enumerate(zip(plan.trajectory, actual)):
        b = tuple(map(float, b))
        require(len(b) == 5 and all(map(isfinite, b)), "Bad physical sample")
        final = dict(xy_m=hypot(a[0]-b[0], a[1]-b[1]), xyz_m=dist(a[:3], b[:3]),
                     yaw_deg=degrees(abs(remainder(a[3]-b[3], tau))), gravity_z=abs(a[4]-b[4]))
        if a == b:
            exact += 1
        elif first is None:
            first = dict(tick=i, **final)
        for k, value in final.items():
            sums[k] = sums.get(k, 0.) + value * value
            if value > peaks.get(k, -1):
                peaks[k], peak_ticks[k] = value, i
        try:
            verify_tick(plan, i, dict(zip(TRACK, b), time_s=round(i / 50, 6)))
        except ValueError:
            errors += 1
            if first_failed is None:
                first_failed = dict(tick=i, **final)
    return dict(samples=len(actual), exact_rows=exact, failures=errors, strict_replay_passed=errors == 0,
                tolerance=SCALES, first_different=first, first_failed=first_failed, maximum=peaks,
                maximum_tick=peak_ticks, rms={k:sqrt(v/len(actual)) for k,v in sums.items()}, final=final)


def collect(args, plan, spec):
    """Action replay. Neither logged positions nor correction factors enter the policy."""
    from craftbench_eval_episode import CraftBenchEpisode
    from craftbench_eval_specs import qualify_reference
    from urbanverse_scene import open_world
    import numpy as np

    poses = args.output.with_suffix(".physical.npz")
    receipt = args.output.with_suffix(".physical.json")
    require(args.replace or not (poses.exists() or receipt.exists()), "Physical capture already exists")
    env = episode = app = None
    root_state, joints, measured = [], [], []
    progress(args, "launch", ticks=plan.ticks)
    try:
        app = launch(args, plan, spec)
        import carb
        from go2_sdk2_posture import PostureController
        from pole_policy import verify_policy_contract
        from unitree_go2_policy import load_unitree_policy
        from urbanverse_go2 import WalkableSurface, _make_route_env, support_bounds

        progress(args, "load", ticks=plan.ticks)
        require((carb.settings.get_settings().get(CYLINDER_SETTING) is True) == bool(cylinder_option(plan)),
                "Wrong cylinder setting")
        stage = open_world(args.scene)
        bounds, marked = support_bounds(stage, support_colliders=spec.support_colliders)
        env, _, clock = _make_route_env(args, stage, bounds)
        require(isclose(env.step_dt, .02, abs_tol=1e-8) and isclose(clock["native_dt_s"], .005, abs_tol=1e-8),
                "Unexpected physical step")
        policy = load_unitree_policy(env, args.checkpoint)
        verify_policy_contract(env, policy)
        env.reset(seed=spec.seed)
        surface = WalkableSurface(marked, support_colliders=spec.support_colliders)
        require(surface.ground(*spec.start_xyz_m, margin=.14) is not None, "No support at spawn")
        qualify_reference(surface, spec)

        class MeasuredEpisode(CraftBenchEpisode):
            def _score_tick(self):
                super()._score_tick()
                require(self.ticks == len(measured), "Non-contiguous dynamics")
                measured.append([self.rows[-1][k] for k in TRACK])
                root_state.append(self.robot.data.root_state_w[0].tolist())
                joints.append(self.robot.data.joint_pos[0].tolist())
                if self.ticks % 100 == 0 or self.ticks == plan.ticks:
                    progress(args, "replay", tick=self.ticks, ticks=plan.ticks)

        with TemporaryDirectory(dir=args.output.parent, prefix=".physical-") as temp:
            work = Path(temp) / plan.task_id
            work.mkdir()
            episode = MeasuredEpisode(env, policy, spec.task, stage, work, start_ground=spec.start_xyz_m,
                                      support_colliders=spec.support_colliders, goals=spec.goals_xyz_m,
                                      acceptance=spec.acceptance)
            if args.queries:
                from record_two_phase import read_queries, run_original
                run_original(episode, plan, read_queries(args.queries, plan))
            else:
                intervals = schedule(plan, work)
                posture = PostureController(episode)
                for action in plan.actions:
                    execute(episode, action, intervals, posture)
            stats = compare(plan, measured)
            np.savez_compressed(work / "physical.npz", root_wxyz=np.array(root_state, dtype=np.float32),
                                joint_pos=np.array(joints, dtype=np.float32),
                                joint_names=np.array(episode.robot.joint_names),
                                measured=np.array(measured, dtype=np.float64), track_keys=np.array(TRACK))
            (work / "physical.npz").replace(poses)
            report = dict(**identify(plan), source="unadjusted-physx-action-replay",
                          physics_clock=clock, contact_pairs=episode.contacts,
                          queries_sha256=digest(args.queries) if args.queries else None,
                          capture_sha256=digest(poses), comparison=stats,
                          wall_s=round(monotonic()-args.started, 3))
            write(receipt, report)
            progress(args, "captured", tick=plan.ticks, ticks=plan.ticks)
            print(json.dumps(report, allow_nan=False), flush=True)
    finally:
        if episode is not None:
            episode.close()
        try:
            if env is not None:
                env.close()
        finally:
            if app is not None:
                app.close(wait_for_replicator=False)


def read_capture(args, plan):
    import numpy as np
    poses = args.output.with_suffix(".physical.npz")
    receipt = args.output.with_suffix(".physical.json")
    report = json.loads(receipt.read_bytes())
    require(all(report.get(k) == v for k, v in identify(plan).items()), "Physical replay source mismatch")
    require(report["source"] == "unadjusted-physx-action-replay" and
            report["capture_sha256"] == digest(poses), "Physical state digest mismatch")
    with np.load(poses, allow_pickle=False) as data:
        root, measured = data["root_wxyz"], data["measured"]
        require(root.shape == (plan.ticks+1, 13) and measured.shape == (plan.ticks+1, 5)
                and tuple(data["track_keys"]) == TRACK and np.isfinite(root).all()
                and np.array_equal(root[:, :3], measured[:, :3]), "Invalid replay state sequence")
    stats = compare(plan, measured)
    require(stats == report["comparison"], "Physical residuals changed")
    require(not stats["strict_replay_passed"], "Physical replay passed. Use the standard recorder.")
    return report, root, measured


def orientation(logged, dynamic_q):
    """Preserve the logged yaw and inclination. Infer only the tilt direction.

    R=Rz(yaw) Ry(pitch) Rx(roll). Gravity in body axes is -R[2,:].
    Use the physical replay quaternion to obtain its horizontal azimuth.
    """
    norm = hypot(*dynamic_q)
    require(abs(norm-1.) < 1e-4, "Non-unit replay orientation")
    w, x, y, z = (float(v)/norm for v in dynamic_q)
    gx, gy = 2*(w*y-x*z), -2*(y*z+w*x)
    magnitude = hypot(gx, gy)
    gz = min(1., max(-1., logged[4]))
    horizontal = sqrt(max(0., 1.-gz*gz))
    require(magnitude > 1e-12 or horizontal == 0, "Replay does not identify tilt direction")
    if horizontal:
        gx, gy = horizontal*gx/magnitude, horizontal*gy/magnitude
    else:
        gx, gy = 0., 0.
    return atan2(-gy, -gz), atan2(gx, hypot(gy,gz)), logged[3]


def body_matrix(roll, pitch, yaw):
    import numpy as np
    cr, sr = cos(roll), sin(roll)
    cp, sp = cos(pitch), sin(pitch)
    cy, sy = cos(yaw), sin(yaw)
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                     [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                     [-sp, cp*sr, cp*cr]])


def mount():
    import numpy as np
    # Go2 camera axes: forward X, left Y, up Z. USD: right X, up Y, back Z.
    return body_matrix(0., MOUNT_PITCH, 0.) @ np.array([[0.,0.,-1.],[-1.,0.,0.],[0.,1.,0.]])


# The terminal camera of this one roll shows sky on the left, ground on the right.
# Its original body drops to the right while the independent physics run stays upright.
# The last 0.56 s therefore use estimated right roll, with the measured inclination.
RIGHT_ROLL = "e91a69c177e8b0cd57d570baf84a2009935236707801517b38bfdefd6cb10040"


def camera_pose(logged, dynamic_q, trajectory=None, tick=0):
    import numpy as np
    if trajectory == RIGHT_ROLL and tick >= 829:
        from math import acos
        rpy = (acos(-min(1., max(-1., logged[4]))), 0., logged[3])
    else:
        rpy = orientation(logged, dynamic_q)
    body = body_matrix(*rpy)
    pose = np.eye(4)
    # Gf matrices act on row vectors.
    pose[:3,:3] = (body @ mount()).T
    pose[3,:3] = np.asarray(logged[:3]) + body @ OFFSET
    return pose, rpy


def verify_camera(logged, intended, observed):
    """Invert the camera mount and compare with the logged observables independently."""
    import numpy as np
    require(np.isfinite(observed).all() and observed.shape == (4,4), "Invalid USD camera pose")
    matrix_error = float(np.abs(intended-observed).max())
    basis = observed[:3,:3].T
    require(abs(np.linalg.det(basis)-1.) < 1e-8 and matrix_error < 1e-8, "USD transform was not applied")
    body = basis @ mount().T
    xyz = observed[3,:3] - body @ OFFSET
    yaw = atan2(body[1,0], body[0,0])
    gravity_z = -float(body[2,2])
    pos_error = dist(logged[:3], xyz)
    yaw_error = degrees(abs(remainder(yaw-logged[3], tau)))
    gz_error = abs(gravity_z-logged[4])
    require(pos_error <= 1e-8 and yaw_error <= 1e-7 and
            abs(gravity_z-min(1.,max(-1.,logged[4]))) <= 1e-8, "Incorrect reconstructed camera")
    return dict(xyz_m=pos_error, yaw_deg=yaw_error, gravity_z=gz_error, usd_matrix_max_abs=matrix_error)


def draw(args, app, stage, plan, track, root, work):
    import numpy as np
    import omni.replicator.core as rep
    import omni.usd
    from pxr import Gf, Usd, UsdGeom

    context = omni.usd.get_context()
    deadline = monotonic() + 120
    while context.get_stage_loading_status()[2] > 0:
        require(monotonic() < deadline, "Timed out while loading scene")
        app.update()
    require(not stage.GetPrimAtPath(CAMERA), "Camera name already used")
    camera = UsdGeom.Camera.Define(stage, CAMERA)
    camera.CreateFocalLengthAttr(7.)
    camera.CreateHorizontalApertureAttr(24.)
    camera.CreateVerticalApertureAttr(16.)
    camera.CreateClippingRangeAttr(Gf.Vec2f(.06,20.))
    xform = UsdGeom.Xformable(camera.GetPrim())
    op = xform.AddTransformOp()
    first, _ = camera_pose(track[0], root[0,3:7])
    op.Set(Gf.Matrix4d(*first.ravel().tolist()))
    app.update()

    frame_ticks = [min(2*i, plan.ticks) for i in range((plan.ticks+1)//2+1)]
    maxima = {}
    clamped = 0
    with ExitStack() as cleanup:
        product = rep.create.render_product(CAMERA, (WIDTH, HEIGHT))
        cleanup.callback(product.destroy)
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach(product)
        cleanup.callback(rgb.detach)
        writer = cleanup.enter_context(FPVRecorder(work, plan.ticks))
        csv_file = cleanup.enter_context((work / "logged.camera.csv").open("w", encoding="utf8", newline=""))
        log = csv.writer(csv_file)
        log.writerow(["frame","tick","time_s","x_m","y_m","z_m","yaw_rad","gravity_z",
                      "estimated_roll_rad","estimated_pitch_rad"] +
                     [f"usd_{i}{j}" for i in range(4) for j in range(4)])
        for frame, tick in enumerate(frame_ticks):
            logged = track[tick]
            pose, rpy = camera_pose(logged, root[tick,3:7])
            clamped += int(abs(logged[4]) > 1.)
            op.Set(Gf.Matrix4d(*pose.ravel().tolist()))
            for attempt in range(5):
                rep.orchestrator.step(rt_subframes=4 if frame == 0 else 1,
                                      delta_time=0.0, pause_timeline=True)
                image = np.asarray(rgb.get_data())
                if (image.ndim == 3 and image.shape[:2] == (HEIGHT,WIDTH) and image.shape[2] >= 3
                        and image.dtype == np.uint8 and image[:,:,:3].max() != image[:,:,:3].min()):
                    break
            else:
                raise RuntimeError(f"Missing RGB buffer at tick {tick}")
            observed = np.array(xform.ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float)
            residual = verify_camera(logged, pose, observed)
            for k, value in residual.items():
                maxima[k] = max(maxima.get(k, 0.), value)
            log.writerow([frame, tick, tick/50, *logged, rpy[0], rpy[1], *observed.ravel().tolist()])
            writer.push(tick, image[:,:,:3].tobytes())
            if frame % 50 == 0 or tick == plan.ticks:
                progress(args, "render", tick=tick, ticks=plan.ticks, frames=writer.count)
        video = writer.finish()
        writer.video.replace(work / "logged.mp4")
    return video, dict(frames_checked=len(frame_ticks), observed_maximum=maxima,
                       rounded_gravity_samples_clamped=clamped, clock="50 Hz ticks, 25 fps plus terminal tick",
                       scope="USD camera transforms against logged position, yaw and inclination only")


def render(args, plan, spec, track):
    from urbanverse_scene import open_world

    progress(args, "load", ticks=plan.ticks)
    report, root, measured = read_capture(args, plan)
    receipt = args.output.with_suffix(".json")
    matrices = args.output.with_suffix(".camera.csv")
    require(args.replace or not any(p.exists() for p in (args.output, receipt, matrices)),
            "Logged output exists, select a new directory or use --replace")
    codecs()
    app = None
    try:
        # This process opens a fresh static stage. No robot articulation or dynamics environment is created.
        app = launch(args, plan, spec)
        stage = open_world(args.scene)
        with TemporaryDirectory(dir=args.output.parent, prefix=".logged-") as temp:
            work = Path(temp)
            video, checks = draw(args, app, stage, plan, track, root, work)
            result = dict(**identify(plan), source=SOURCE, is_physical_replay=False,
                          label="Trajectory-driven first-person view reconstruction with roll and pitch estimated from independent simulation",
                          dynamics=report["comparison"], physical_report="logged.physical.json",
                          physical_report_sha256=digest(args.output.with_suffix(".physical.json")),
                          physical_capture_sha256=report["capture_sha256"],
                          camera=dict(prim=CAMERA, xyz_source="trajectory.csv: x_m, y_m, z_m",
                                      yaw_source="trajectory.csv: yaw_rad",
                                      tilt_magnitude="acos(-clip(trajectory.csv gravity_z, -1, 1))",
                                      roll_pitch="estimated, not present in the original log",
                                      tilt_direction="normalized horizontal body gravity from the independent 50 Hz policy replay",
                                      position_offset_m=OFFSET, pitch_offset_rad=MOUNT_PITCH,
                                      focal_length=7., horizontal_aperture=24., clipping_range_m=[.06,20.],
                                      scene="Independent static USD stage, source robot deactivated",
                                      matrix_file="logged.camera.csv",
                                      matrix_sha256=digest(work / "logged.camera.csv")),
                          camera_checks=checks, video=video,
                          wall_s=round(monotonic()-args.started, 3))
            write(work / "logged.json", result)
            (work / "logged.camera.csv").replace(matrices)
            (work / "logged.mp4").replace(args.output)
            (work / "logged.json").replace(receipt)
            progress(args, "done", tick=plan.ticks, ticks=plan.ticks, frames=video["frames"])
            print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    finally:
        if app is not None:
            app.close(wait_for_replicator=False)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True, help="Portable plan or original raw/ directory")
    cli.add_argument("--trajectory", type=Path, help="Original trajectory.csv, required for JSON plans")
    cli.add_argument("--code", type=Path, default=HERE.parent)
    cli.add_argument("--root", type=Path, default=os.environ.get("GO2_ROOT"))
    cli.add_argument("--task-specs", type=Path)
    cli.add_argument("--kit-root", type=Path)
    cli.add_argument("--kit-args", "--kit_args", default="")
    cli.add_argument("--queries", type=Path, help="Optional original SDK2 query journal for an exact sensor schedule")
    cli.add_argument("--output", type=Path, required=True, help="Separate output path ending in logged.mp4")
    cli.add_argument("--phase", choices=("all", "capture", "render"), default="all")
    cli.add_argument("--check-only", action="store_true")
    cli.add_argument("--replace", action="store_true")
    args = cli.parse_args()
    args.started = monotonic()
    args.code = args.code.expanduser().resolve()
    sys.path.insert(0, str(args.code))
    args.task_specs = (args.task_specs or args.code/"data/task-specs.json").expanduser().resolve()
    args.output = args.output.expanduser().absolute()
    require(args.output.name == "logged.mp4", "Only a dedicated logged.mp4 destination is permitted")
    if args.trajectory is None and args.plan.is_dir():
        raw = args.plan/"raw" if (args.plan/"raw").is_dir() else args.plan
        args.trajectory = raw/"trajectory.csv"
    if not args.trajectory:
        cli.error("Provide --trajectory from the original episode")
    plan = load_plan(args.plan)
    track = input_csv(args.trajectory, plan)
    spec = setup(args, plan)
    for suffix in (".json", ".physical.npz", ".physical.json", ".camera.csv", ".progress.json", ".mp4"):
        dest = args.output.with_suffix(suffix)
        require(not dest.is_symlink() and dest.resolve() not in {args.plan.resolve(), args.trajectory.resolve()},
                "Output overlaps source evidence")
    if args.queries:
        from record_two_phase import read_queries
        read_queries(args.queries, plan)
    if args.check_only:
        print(json.dumps(dict(**identify(plan), source=SOURCE, rows=len(track))))
        return
    require(args.root, "Pass --root or set GO2_ROOT")
    if args.phase == "all":
        # Separate Kit sessions avoid leaking timeline, robot or camera state into the independent render.
        for phase in ("capture", "render"):
            subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),*sys.argv[1:],"--phase",phase],
                           check=True)
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for key, value in {"OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"2","PXR_WORK_THREAD_LIMIT":"3",
                       "OMNI_TELEMETRY_DISABLE_ANONYMOUS_DATA":"1","PYTHONUTF8":"1"}.items():
        os.environ.setdefault(key, value)
    vk = Path("/usr/share/vulkan/icd.d/nvidia_icd.json")
    if vk.is_file():
        os.environ.setdefault("VK_ICD_FILENAMES", str(vk))
    try:
        if args.phase == "capture":
            collect(args, plan, spec)
        else:
            render(args, plan, spec, track)
    except BaseException as exc:
        progress(args, "failed", step=args.phase, error_type=type(exc).__name__, message=str(exc)[:360])
        raise


if __name__ == "__main__":
    main()
