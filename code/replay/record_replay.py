"""Generate one verified first-person replay from an archived Go2 episode or portable plan."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from math import cos, isclose, sin
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from fpv_recorder import FPVRecorder, codecs, require
from replay_actions import load_plan, verify, verify_tick
from replay_integration import CYLINDER_SETTING, cylinder_option, execute, schedule

HERE = Path(__file__).resolve().parent


def write(path, record):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record, allow_nan=False, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def check_file(path, expected):
    require(path.is_file() and sha256(path.read_bytes()).hexdigest() == expected,
            f"Missing or modified asset: {path.name}")


def setup(args, plan):
    from craftbench_eval_episode import ROBOT_ASSET_REVISION, SEED
    from craftbench_eval_specs import load_eval_spec

    spec = load_eval_spec(args.task_specs, plan.task_id)
    require(spec.seed == SEED == 42 and plan.scene_sha256 == spec.evidence["scene_sha256"],
            "Different scene qualification or seed")
    cylinder_option(plan)
    schedule(plan, Path(plan.task_id))
    if args.root:
        pack = args.root.expanduser().resolve() / "craftbench"
        assets = pack / "unitree-official"
        args.scene = pack / spec.scene_file
        args.robot_usd = assets / ROBOT_ASSET_REVISION / "Go2/usd/go2.usd"
        args.checkpoint = assets / "policy-746ccdf/exported/policy.onnx"
        check_file(args.scene, plan.scene_sha256)
        check_file(args.checkpoint, plan.policy_sha256)
        check_file(args.checkpoint.with_suffix(".onnx.data"), plan.policy_data_sha256)
        check_file(args.robot_usd, "fd3c8c23c97cea3208fae1ab5eeacba4ffa616fe5f1397be6c7edf4feb93f180")
        manifest = args.task_specs.with_name("unitree-source.json")
        if manifest.is_file():
            for item in json.loads(manifest.read_bytes())["assets"]:
                check_file(assets / ROBOT_ASSET_REVISION / item["path"], item["sha256"])
        runtime = assets / "policy-746ccdf/runtime-py310"
        if runtime.is_dir():
            sys.path.append(str(runtime))
    return spec


def launch(args, plan, spec):
    from urbanverse_scene import prepare_glb_payload_support
    prepare_glb_payload_support()
    from isaaclab.app import AppLauncher

    kit = ("--/structuredLog/enable=false --/plugins/carb.tasking.plugin/threadCount=6 "
           "--/renderer/multiGpu/enabled=false --/log/file=" + str(args.output.with_suffix(".kit.log")))
    if args.kit_root:
        kit += " --portable-root " + str(args.kit_root.expanduser().resolve())
    if args.kit_args:
        kit += " " + args.kit_args
    try:
        version = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                          text=True, timeout=15).strip().splitlines()[0]
        match = re.match(r"^535\.(\d+)\.", version)
        if match and int(match.group(1)) >= 256:
            kit += " --/rtx/verifyDriverVersion/enabled=false"
    except (OSError, subprocess.SubprocessError, IndexError):
        pass
    kit += cylinder_option(plan)
    # AppLauncher may inspect sys.argv while constructing its parser.
    sys.argv = [sys.argv[0]]
    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    launch_args = parser.parse_args(["--headless", "--device", "cpu", "--kit_args", kit])
    launch_args.enable_cameras = True
    args.device, args.headless = "cpu", True
    args.unitree_onnx = args.enable_cameras = True
    args.physics_only = args.record_video = args.chase_video_only = False
    args.private_instance_mask = spec.task == "search"
    x, y, z = spec.start_xyz_m
    args.waypoint = (spec.start_xyz_m, (x + cos(spec.spawn_yaw_rad), y + sin(spec.spawn_yaw_rad), z))
    return AppLauncher(launch_args).app


def record(args, plan, spec):
    from craftbench_eval_episode import CraftBenchEpisode
    from craftbench_eval_specs import qualify_reference
    from urbanverse_scene import open_world

    output = args.output
    sidecar = output.with_suffix(".json")
    progress = output.with_suffix(".progress.json")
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
        from go2_sdk2_posture import PostureController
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
            intervals = schedule(plan, work)
            with FPVRecorder(work, plan.ticks) as writer:
                class ReplayEpisode(CraftBenchEpisode):
                    def _score_tick(self):
                        super()._score_tick()
                        verify_tick(plan, self.ticks, self.rows[-1])
                        writer.capture(self.ticks, self.env)
                        if self.ticks % 100 == 0 or self.ticks == plan.ticks:
                            mark("replay", tick=self.ticks, frames=writer.count)

                episode = ReplayEpisode(env, policy, spec.task, stage, work, start_ground=spec.start_xyz_m,
                                        support_colliders=spec.support_colliders, goals=spec.goals_xyz_m,
                                        acceptance=spec.acceptance)
                posture = PostureController(episode)
                for action in plan.actions:
                    execute(episode, action, intervals, posture)
                mark("verify")
                checked = verify(plan, episode.rows)
                if getattr(intervals, "restore_tick", None) is not None:
                    require((work / "contact-restore.json").is_file(), "Expected contact restore receipt")
                video = writer.finish()
                result = dict(task_id=plan.task_id, model=plan.model, harness=plan.harness, seed=spec.seed,
                              terminal_reason=plan.terminal_reason, agent_steps=plan.agent_steps,
                              step_ticks=plan.step_ticks, action_count=len(plan.actions) - 1,
                              scene_sha256=plan.scene_sha256, policy_sha256=plan.policy_sha256,
                              policy_data_sha256=plan.policy_data_sha256, source_sha256=plan.source_sha256,
                              trajectory_sha256=plan.trajectory_sha256, physics_clock=clock,
                              integration_intervals=len(intervals), cylinder_preset=bool(cylinder_option(plan)),
                              contact_restore_tick=getattr(intervals, "restore_tick", None),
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
    args = parser.parse_args()
    args.code = args.code.expanduser().resolve()
    if not (args.code / "craftbench_eval_episode.py").is_file():
        parser.error("Set --code to the directory containing craftbench_eval_episode.py")
    args.task_specs = (args.task_specs or args.code / "data/task-specs.json").expanduser().resolve()
    sys.path.insert(0, str(args.code))
    plan = load_plan(args.plan)
    spec = setup(args, plan)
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
    codecs()
    record(args, plan, spec)


if __name__ == "__main__":
    main()
