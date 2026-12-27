"""First run the original SDK2 sensor cadence, then render recorded physical poses.

Use the same arguments as record_replay.py plus --queries sensors.json, or
--queries <episode>/raw/sdk2_queries.jsonl. No model requests are performed.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from math import cos, degrees, dist, hypot, isclose, isfinite, remainder, tau
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

HERE = Path(__file__).resolve().parent
if not (HERE / "record_replay.py").is_file():
    sys.path.insert(0, str(HERE.parent / "video_src"))

from fpv_recorder import FPVRecorder, codecs, require
from replay_actions import load_plan, verify, verify_tick, TRACK, MAX_XYZ_M, MAX_YAW_DEG, MAX_GRAVITY_Z
from replay_integration import CYLINDER_SETTING, cylinder_option
from record_replay import launch, setup, write


def read_queries(path, plan):
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        queries = {int(row["after_step"]) + 1: {"name": row["name"], "args": row["args"]} for row in rows}
        require(len(queries) == len(rows), "Duplicate query step")
    else:
        queries = {int(k): v for k, v in json.loads(path.read_bytes()).items()}
    expected = set(range(plan.agent_steps + 1)) - {a.step for a in plan.actions}
    require(set(queries) == expected, "Need all original non-motor SDK2 calls")
    require(not plan.substeps, "Use the standard recorder for integration recovery episodes")
    return queries


class Diagnostics:
    """Keep measuring the entire action replay after a mismatch, but never approve it."""

    def __init__(self, plan):
        self.plan = plan
        self.info = dict(task_id=plan.task_id, trajectory_sha256=plan.trajectory_sha256,
                         planned_ticks=plan.ticks, exact_rows=0, samples=0,
                         first_different_tick=None, first_different=None,
                         first_failed_tick=None, first_failed=None,
                         maximum={}, maximum_tick={}, final=None, within_tolerance=False,
                         tolerance=dict(xyz_m=MAX_XYZ_M, yaw_deg=MAX_YAW_DEG, gravity_z=MAX_GRAVITY_Z))

    def check(self, tick, row):
        info = self.info
        require(tick == info["samples"] and tick <= self.plan.ticks, "Unexpected physics tick")
        a = self.plan.trajectory[tick]
        b = tuple(float(row[k]) for k in TRACK)
        require(all(map(isfinite, b)), "Nonfinite replay data")
        errors = dict(xy_m=hypot(a[0]-b[0], a[1]-b[1]), xyz_m=dist(a[:3], b[:3]),
                      yaw_deg=degrees(abs(remainder(a[3]-b[3], tau))), gravity_z=abs(a[4]-b[4]))
        for key, value in errors.items():
            if value > info["maximum"].get(key, -1):
                info["maximum"][key] = value
                info["maximum_tick"][key] = tick
        info.update(samples=tick+1, final=errors, last_tick=tick)
        if a == b:
            info["exact_rows"] += 1
        elif info["first_different_tick"] is None:
            info.update(first_different_tick=tick, first_different=errors)
            print("FIRST_DELTA", tick, errors, flush=True)
        try:
            verify_tick(self.plan, tick, row)
        except ValueError as exc:
            if info["first_failed_tick"] is None:
                info.update(first_failed_tick=tick, first_failed=errors, first_error=str(exc))
                print("OUTSIDE_TOLERANCE", tick, errors, flush=True)


class Poses:
    def __init__(self):
        self.ticks, self.root, self.q, self.qd = [], [], [], []

    def collect(self, tick, robot):
        # Read the same physical state as the policy. No render, camera update, reset or state write.
        self.ticks.append(tick)
        self.root.append(robot.data.root_state_w[0].tolist())
        self.q.append(robot.data.joint_pos[0].tolist())
        self.qd.append(robot.data.joint_vel[0].tolist())

    def save(self, path, plan, robot, rows):
        import numpy as np
        require(self.ticks == [min(i * 2, plan.ticks) for i in range((plan.ticks + 1)//2 + 1)],
                "Missing 25 Hz pose")
        np.savez_compressed(path, ticks=np.array(self.ticks, dtype=np.int32),
                            root_wxyz=np.array(self.root, dtype=np.float32),
                            joint_pos=np.array(self.q, dtype=np.float32),
                            joint_vel=np.array(self.qd, dtype=np.float32),
                            joint_names=np.array(robot.joint_names), track_keys=np.array(TRACK),
                            measured=np.array([[r[k] for k in TRACK] for r in rows], dtype=np.float64),
                            trajectory_sha256=np.array(plan.trajectory_sha256),
                            source_sha256=np.array(plan.source_sha256))


def load_verified(path, plan, robot):
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        require(str(data["trajectory_sha256"]) == plan.trajectory_sha256 and
                str(data["source_sha256"]) == plan.source_sha256, "Different source episode")
        require(tuple(data["joint_names"]) == tuple(robot.joint_names) and
                tuple(data["track_keys"]) == TRACK, "Changed pose order")
        ticks = data["ticks"].tolist()
        require(ticks == [min(i*2, plan.ticks) for i in range((plan.ticks+1)//2+1)], "Missing pose tick")
        measured = data["measured"]
        root, q, qd = data["root_wxyz"], data["joint_pos"], data["joint_vel"]
        require(root.shape == (len(ticks), 13) and q.shape == qd.shape == (len(ticks), 12) and
                measured.shape == (plan.ticks + 1, 5) and
                all(np.isfinite(x).all() for x in (root, q, qd, measured)), "Invalid recorded pose")
        require(np.array_equal(root[:, :3], measured[ticks, :3]), "Recorded positions do not match replay")
        rows = [dict(time_s=round(i*.02, 6), **dict(zip(TRACK, row.tolist()))) for i, row in enumerate(measured)]
        verification = verify(plan, rows)
        return ticks, root, q, qd, verification


def render_poses(path, plan, env, writer, mark):
    import torch
    robot = env.scene["robot"]
    ticks, root, q, qd, verification = load_verified(path, plan, robot)
    root, q, qd = (torch.as_tensor(x, device=robot.device) for x in (root, q, qd))
    frozen = (env.common_step_counter, env._sim_step_counter, env.sim.current_time)
    with torch.inference_mode():
        for i, tick in enumerate(ticks):
            actual = root[i:i+1]
            robot.write_root_pose_to_sim(actual[:, :7].clone())
            robot.write_root_velocity_to_sim(actual[:, 7:].clone())
            robot.write_joint_state_to_sim(q[i:i+1], qd[i:i+1])
            env.sim.forward()
            # PhysX exposes quaternion order xyzw. Compare sign-invariant orientations.
            x = robot.root_physx_view.get_root_transforms()[0]
            quat = x[[6, 3, 4, 5]]
            expected = actual[0, 3:7]
            require(torch.equal(x[:3], actual[0, :3]) and
                    min((quat-expected).abs().max().item(), (quat+expected).abs().max().item()) <= 2e-6 and
                    torch.equal(robot.root_physx_view.get_dof_positions()[0], q[i]),
                    f"Pose readback changed at tick {tick}")
            writer.capture(tick, env)
            require(frozen == (env.common_step_counter, env._sim_step_counter, env.sim.current_time),
                    "Physics clock advanced during rendering")
            if i % 50 == 0 or tick == plan.ticks:
                mark("render", tick=tick, frames=writer.count)
    return verification


def run_original(episode, plan, queries):
    from go2_sdk2 import Go2SDK2
    from pole_lidar import sample_lidar
    from pole_agent import VelocityAction
    from urbanverse_go2 import ROBOT_PATH

    episode.sdk2 = Go2SDK2(episode, lambda: sample_lidar(episode, robot_prim=ROBOT_PATH), {})
    actions = {a.step: a for a in plan.actions}
    for step in range(plan.agent_steps+1):
        if step in queries:
            query = queries[step]
            require(query["name"] in episode.sdk2.queries, "Expected a read-only SDK2 query")
            episode.sdk2.invoke(query["name"], dict(query["args"]))
            continue
        a = actions[step]
        require(a.start_tick == episode.ticks, "Action start mismatch")
        if a.posture_name:
            episode.after_action(episode.sdk2.posture.execute(a.posture_name, a.posture_args))
        else:
            episode.execute(VelocityAction(a.vx, a.vy, a.yaw_rate, a.duration_s, False))
        require(episode.ticks == a.start_tick + a.ticks, f"Action duration mismatch at step {step}")
        if not episode.finished:
            episode.sdk2.observe()


def record(args, plan, spec):
    from craftbench_eval_episode import CraftBenchEpisode
    from craftbench_eval_specs import qualify_reference
    from urbanverse_scene import open_world

    output = args.output
    sidecar = output.with_suffix(".json")
    progress = output.with_suffix(".progress.json")
    diag_path = output.with_suffix(".diagnostic.json")
    pose_path = output.with_suffix(".poses.npz")
    diagnostics = Diagnostics(plan)
    poses = Poses()
    output.parent.mkdir(parents=True, exist_ok=True)
    if not args.replace and (output.exists() or sidecar.exists()):
        raise FileExistsError("Replay output already exists. Use a new path or specify --replace.")
    start = monotonic()
    app = env = episode = None
    state = dict(task_id=plan.task_id, ticks=plan.ticks, tick=0, frames=0, pid=os.getpid())

    def mark(phase, **values):
        state.update(phase=phase, wall_s=round(monotonic() - start, 2), **values)
        write(progress, state)

    try:
        mark("launch")
        app = launch(args, plan, spec)
        import carb
        from pole_policy import verify_policy_contract
        from unitree_go2_policy import load_unitree_policy
        from urbanverse_go2 import WalkableSurface, _make_route_env, support_bounds

        mark("load")
        require((carb.settings.get_settings().get(CYLINDER_SETTING) is True) == bool(cylinder_option(plan)),
                "Unexpected cylinder mode")
        stage = open_world(args.scene)
        bounds, marked = support_bounds(stage, support_colliders=spec.support_colliders)
        env, _, clock = _make_route_env(args, stage, bounds)
        require(isclose(env.step_dt, .02, abs_tol=1e-8) and isclose(clock["native_dt_s"], .005, abs_tol=1e-8),
                "Expected a 50 Hz policy and a 200 Hz native physics clock")
        policy = load_unitree_policy(env, args.checkpoint)
        verify_policy_contract(env, policy)
        env.reset(seed=spec.seed)
        surface = WalkableSurface(marked, support_colliders=spec.support_colliders)
        require(surface.ground(*spec.start_xyz_m, margin=.14) is not None, "No support under spawn")
        qualify_reference(surface, spec)
        mark("spawn")
        with TemporaryDirectory(dir=output.parent, prefix=".fpv-") as temp:
            work = Path(temp) / plan.task_id
            work.mkdir()
            if args.render_from:
                pose_path = args.render_from.expanduser().resolve()
            else:
                class ReplayEpisode(CraftBenchEpisode):
                    def _score_tick(self):
                        super()._score_tick()
                        diagnostics.check(self.ticks, self.rows[-1])
                        if self.ticks % 2 == 0 or self.ticks == plan.ticks:
                            poses.collect(self.ticks, self.robot)
                        if self.ticks % 100 == 0 or self.ticks == plan.ticks:
                            mark("replay", tick=self.ticks, frames=len(poses.ticks))
                            write(diag_path, diagnostics.info)

                episode = ReplayEpisode(env, policy, spec.task, stage, work, start_ground=spec.start_xyz_m,
                                        support_colliders=spec.support_colliders, goals=spec.goals_xyz_m,
                                        acceptance=spec.acceptance)
                run_original(episode, plan, args.queries)
                mark("verify")
                diagnostics.info["contact_pairs"] = episode.contacts
                write(diag_path, diagnostics.info)
                # Recheck every physical sample with the unmodified production verifier.
                checked = verify(plan, episode.rows)
                require(diagnostics.info["first_failed_tick"] is None, "Replay outside thresholds")
                diagnostics.info.update(within_tolerance=True, verification=checked)
                poses.save(work / "measured.npz", plan, episode.robot, episode.rows)
                require(load_verified(work / "measured.npz", plan, episode.robot)[-1] == checked,
                        "Saved trajectory differs from physical replay")
                (work / "measured.npz").replace(pose_path)
                diagnostics.info.update(poses_sha256=sha256(pose_path.read_bytes()).hexdigest(),
                                        pose_count=len(poses.ticks))
                write(diag_path, diagnostics.info)
                if args.capture_only:
                    mark("captured")
                    return
            mark("render", tick=0, frames=0)
            with FPVRecorder(work, plan.ticks) as writer:
                checked = render_poses(pose_path, plan, env, writer, mark)
                mark("verify")
                video = writer.finish()
                result = dict(task_id=plan.task_id, model=plan.model, harness=plan.harness, seed=spec.seed,
                              terminal_reason=plan.terminal_reason, agent_steps=plan.agent_steps,
                              step_ticks=plan.step_ticks, action_count=len(plan.actions) - 1,
                              scene_sha256=plan.scene_sha256, policy_sha256=plan.policy_sha256,
                              policy_data_sha256=plan.policy_data_sha256, source_sha256=plan.source_sha256,
                              trajectory_sha256=plan.trajectory_sha256, physics_clock=clock,
                              integration_intervals=0, cylinder_preset=False,
                              contact_restore_tick=None,
                              camera="Go2/base/FrontCamera", source="physx-action-replay",
                              video=video, verification=checked, wall_s=round(monotonic() - start, 2))
                write(work / "verified.json", result)
                if args.replace and sidecar.exists():
                    sidecar.unlink()
                writer.video.replace(output)
                (work / "verified.json").replace(sidecar)
                mark("done")
                print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    except BaseException as exc:
        if not args.render_from:
            diagnostics.info["error"] = str(exc)[:400]
            write(diag_path, diagnostics.info)
        mark("failed", error_type=type(exc).__name__, message=str(exc)[:400])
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path, help="Portable plan JSON or archived episode directory")
    parser.add_argument("--code", type=Path, default=HERE if (HERE / "craftbench_eval_episode.py").is_file() else HERE.parent)
    parser.add_argument("--task-specs", type=Path, help="Default: CODE/data/task-specs.json")
    parser.add_argument("--root", type=Path, default=os.environ.get("GO2_ROOT"), help="Parent of craftbench/")
    parser.add_argument("--output", type=Path, help="New .mp4 file, with a matching .json receipt")
    parser.add_argument("--check-only", action="store_true", help="Verify the plan and task without launching Isaac")
    parser.add_argument("--replace", action="store_true", help="Replace a previous export after verification")
    parser.add_argument("--kit-root", type=Path, help="Existing Isaac Sim portable root")
    parser.add_argument("--kit-args", "--kit_args", default="", help="Optional Kit graphics settings")
    parser.add_argument("--queries", type=Path, help="sensors.json or raw/sdk2_queries.jsonl")
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--capture-only", action="store_true", help="Stop after verified physical capture")
    phase.add_argument("--render-from", type=Path, help="Recheck and render a previous verified .poses.npz")
    args = parser.parse_args()
    args.code = args.code.expanduser().resolve()
    if not (args.code / "craftbench_eval_episode.py").is_file():
        parser.error("Set --code to the directory containing craftbench_eval_episode.py")
    args.task_specs = (args.task_specs or args.code / "data/task-specs.json").expanduser().resolve()
    sys.path.insert(0, str(args.code))
    plan = load_plan(args.plan)
    spec = setup(args, plan)
    if plan.substeps:
        parser.error("Specialized two-phase recorder expects no custom integration intervals")
    if not args.render_from:
        if not args.queries and args.plan.is_dir():
            folder = args.plan / "raw" if (args.plan / "raw").is_dir() else args.plan
            args.queries = folder / "sdk2_queries.jsonl"
        if args.queries is None:
            parser.error("--queries must refer to sensors.json or raw/sdk2_queries.jsonl")
        args.queries = read_queries(args.queries, plan)
    if args.check_only:
        print(json.dumps(dict(task_id=spec.id, actions=len(plan.actions)-1, ticks=plan.ticks, seed=spec.seed,
                              root_verified=bool(args.root), trajectory_sha256=plan.trajectory_sha256)))
        return
    if not args.root or not args.output or args.output.suffix.lower() != ".mp4":
        parser.error("Require --root or GO2_ROOT, and --output VIDEO.mp4 for rendering")
    args.output = args.output.expanduser().absolute()
    if args.output.with_suffix(".json").resolve() == args.plan.resolve():
        parser.error("Output metadata would overwrite the input plan")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "3")
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("OMNI_TELEMETRY_DISABLE_ANONYMOUS_DATA", "1")
    vk = Path("/usr/share/vulkan/icd.d/nvidia_icd.json")
    if vk.is_file():
        os.environ.setdefault("VK_ICD_FILENAMES", str(vk))
    if not args.capture_only:
        codecs()
    record(args, plan, spec)


if __name__ == "__main__":
    main()
