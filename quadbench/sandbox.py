"""Trusted side of the QuadCodeBench policy runner.

The simulator stays in the caller. Only a small, read-only filesystem, the public
task and camera/IMU/odometry samples cross into the untrusted worker. Never import
a submitted module here, or deserialize Python objects from the worker.
"""

from __future__ import annotations

import codecs
import json
import math
import os
from pathlib import Path
import selectors
import shutil
import signal
import socket
import subprocess
import sys
import time
from typing import Callable

import numpy as np


LIMITS = (1.0, 0.4, 1.0)
MAX_SOURCE = 128 * 1024
MAX_PACKET = 64 * 1024
MAX_OUTPUT = 32 * 1024**2
MAX_STDIO = 2 * 1024**2
TICK = 0.1
POLICY_API = """Write policy.py and define run_policy(robot, task).
Use NumPy as np, OpenCV (cv2), SciPy or the Python standard library. No
network, files, threads or subprocesses. No LLM calls. task is the public dict.
robot.within_time_limit() is False at termination. Time advances ONLY by
robot.step(dt=0.1) for positive multiples of 0.1 s. It returns whether still
active. robot.set_velocity(vx, vy, wz) sets a persistent body command, +x
forward, +y left in m/s, positive yaw turns left in rad/s. Respect absolute
limits 1.0, 0.4, 1.0 respectively or ValueError. robot.stop() sets zeros.
robot.get_timestamp() returns elapsed sim seconds. robot.get_rgb() returns
an HxWx3 uint8 RGB image. robot.get_depth() is HxW float32 optical z in m.
Invalid readings are NaN. Use finite positive depths.
robot.get_camera_intrinsics() returns 3x3 K,
robot.get_camera_extrinsics() 4x4 T maps camera (right,down,forward) to body
(forward,left,up). robot.get_point_cloud() is Nx3 float32 body XYZ in m.
robot.get_odometry() is dict x,y,z,yaw (relative to start) plus body vx,vy,wz.
robot.get_imu() is dict roll,pitch,yaw,gyro,accel. Angles in radians.
robot.observe() returns dict with t,rgb,depth,K,T,odom,imu. Observations are synchronized at 10 Hz.
Implement your own feedback loop. Return when done. No reward or map API."""


class _Stop(Exception):
    """Worker failure. Exceptions from the trusted simulation propagate separately."""

    def __init__(self, status, error):
        super().__init__(error)
        self.status = status


def _public_task(task):
    # Project fields individually including the nested structure. Never pass a
    # task object with a hidden evaluation config attached to it.
    public = {}
    for key in ("task_id", "task_family", "difficulty", "instruction"):
        if type(task[key]) is not str:
            raise ValueError(f"Expected a string for {key}")
        public[key] = task[key]
    constraints = task["task_constraints"]
    horizon = constraints["time_limit"]
    if type(horizon) not in (float, int) or not 0.1 <= horizon <= 3600:
        raise ValueError("Invalid public time limit")
    collision = constraints["collision_free"]
    if type(collision) is not bool:
        raise ValueError("Expected bool collision_free")
    public["task_constraints"] = {"time_limit": horizon, "collision_free": collision}
    return public


def _json_bytes(data):
    return (json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n").encode("ascii")


def _sensor_bytes(state, t):
    """Whitelist fields. Encode arrays as raw C-order bytes sent *to* the worker."""
    rgb = np.asarray(state["rgb"], dtype=np.uint8)
    depth = np.asarray(state["depth"], dtype="<f4")
    K = np.asarray(state["K"], dtype=np.float64)
    T = np.asarray(state["T"], dtype=np.float64)
    if depth.ndim != 2 or rgb.shape != depth.shape + (3,) or K.shape != (3, 3) or T.shape != (4, 4):
        raise ValueError("Invalid camera observation dimensions")
    if not math.isclose(float(state["t"]), t, abs_tol=0.002):
        raise ValueError("Sensor time must match relative simulation time")
    odom = {k: float(state["odom"][k]) for k in ("x", "y", "z", "yaw", "vx", "vy", "wz")}
    imu = {k: float(state["imu"][k]) for k in ("roll", "pitch", "yaw")}
    for k in ("gyro", "accel"):
        imu[k] = np.asarray(state["imu"][k], dtype=float).reshape(3).tolist()
    header = {"shape": depth.shape, "K": K.tolist(), "T": T.tolist(), "t": t, "odom": odom, "imu": imu}
    return _json_bytes(header) + rgb.tobytes() + depth.tobytes()


def _launch(python, fd, *, worker_path=None):
    """Start the trusted bootstrap using an Ubuntu system-Python-based venv."""
    if sys.platform != "linux" or os.uname().machine != "x86_64":
        raise RuntimeError("Policy execution requires Linux x86_64 and bubblewrap")
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("Install bubblewrap before starting policy runs")
    python = Path(shutil.which(str(python)) or python).absolute()
    exe = python.resolve(strict=True)
    if exe.parent != Path("/usr/bin") or not exe.name.startswith("python3."):
        raise RuntimeError("Use a venv backed by /usr/bin/python3.x for policy execution")
    stdlib = Path("/usr/lib") / exe.name
    packages = python.parent.parent / "lib" / exe.name / "site-packages"
    # Do not bind the parent venv, site-packages, home, project, /proc or /dev.
    mounts = {
        exe: exe,
        stdlib: stdlib,
        Path("/usr/lib/x86_64-linux-gnu"): "/usr/lib/x86_64-linux-gnu",
        Path("/usr/lib64"): "/lib64",
        Path(__file__).with_name("policy_worker.py").resolve(): (
            "/policy_worker.py" if worker_path is not None else "/worker.py"
        ),
    }
    if worker_path is not None:
        # Alternative trusted runners reuse policy_worker._restrict in the jail.
        # The host selects this path, never the generated program.
        mounts[Path(worker_path).resolve(strict=True)] = "/worker.py"
    for name in (
        "numpy",
        "scipy",
        "cv2",
        "numpy.libs",
        "scipy.libs",
        "opencv_python.libs",
        "opencv_python_headless.libs",
    ):
        src = packages / name
        if src.is_dir() or name in ("numpy", "scipy", "cv2"):
            mounts[src] = "/packages/" + name
    args = [
        bwrap,
        "--unshare-all",
        "--new-session",
        "--die-with-parent",
        "--cap-drop",
        "ALL",
        "--uid",
        "65534",
        "--gid",
        "65534",
        "--hostname",
        "policy",
    ]
    for src, dst in mounts.items():
        if not src.exists():
            raise RuntimeError(f"Required worker component missing: {src.name}")
        args.extend(["--ro-bind", str(src), str(dst)])
    args.extend(
        [
            "--symlink",
            "/usr/lib",
            "/lib",
            "--remount-ro",
            "/",
            "--",
            str(exe),
            "-ISBu",
            "/worker.py",
            str(fd),
        ]
    )
    env = {
        "LANG": "C.UTF-8",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "OPENCV_OPENCL_RUNTIME": "disabled",
    }
    return subprocess.Popen(
        args,
        cwd="/",
        env=env,
        close_fds=True,
        pass_fds=(fd,),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )


def _invalid(detail="Invalid policy protocol"):
    raise _Stop("protocol_error", detail)


def _check(data, depth=0):
    if depth > 12:
        _invalid()
    if type(data) is dict:
        for v in data.values():
            _check(v, depth + 1)
    elif type(data) is list:
        for v in data:
            _check(v, depth + 1)
    elif type(data) is float and not math.isfinite(data):
        _invalid()
    elif type(data) is int and data.bit_length() > 128:
        _invalid()


def _packet(raw):
    try:
        msg = json.loads(raw.decode("utf-8"))
        _check(msg)
    except (ValueError, OverflowError, RecursionError, UnicodeError):
        _invalid()
    if type(msg) is not dict or type(msg.get("kind")) is not str:
        _invalid()
    return msg


def _command(values):
    if (
        type(values) is not list
        or len(values) != 3
        or not all(type(v) in (int, float) and -limit <= v <= limit for v, limit in zip(values, LIMITS))
    ):
        _invalid("Unsafe velocity command")
    return [float(v) for v in values]


class _Channel:
    """Bounded, newline-framed JSON control and separate untrusted output streams."""

    def __init__(self, sock, proc, log, idle_seconds, wall_seconds):
        self.sock = sock
        self.proc = proc
        self.log = log
        self.idle = idle_seconds
        self.deadline = time.monotonic() + wall_seconds
        self.idle_deadline = time.monotonic() + 20.0  # imports + bwrap startup
        self.buffer = bytearray()
        self.total = self.stdio = self.messages = 0
        self.decoders = {}
        self.selector = selectors.DefaultSelector()
        self.selector.register(sock, selectors.EVENT_READ)
        for pipe, name in ((proc.stdout, "stdout"), (proc.stderr, "stderr")):
            self.decoders[pipe] = codecs.getincrementaldecoder("utf-8")("replace")
            os.set_blocking(pipe.fileno(), False)
            self.selector.register(pipe, selectors.EVENT_READ, name)

    def _remaining(self):
        left = min(self.deadline, self.idle_deadline) - time.monotonic()
        if left <= 0:
            raise _Stop("timeout", "Policy exceeded wall or per-control computation time")
        return left

    def reset_tick(self):
        self.idle_deadline = time.monotonic() + self.idle

    def send(self, data):
        self.sock.settimeout(self._remaining())
        try:
            self.sock.sendall(data)
        except socket.timeout:
            raise _Stop("timeout", "Policy stopped reading sensor data") from None
        except OSError:
            raise _Stop("protocol_error", "Worker disconnected") from None

    def drain(self):
        # Always drain both streams before applying an advance request.
        for pipe in (self.proc.stdout, self.proc.stderr):
            if pipe.fileno() not in self.selector.get_map():
                continue
            while True:
                raw = pipe.read(16384)
                if raw is None:
                    break
                self.stdio += len(raw)
                if self.stdio > MAX_STDIO:
                    raise _Stop("resource_limit", "stdout/stderr byte limit exceeded")
                text = self.decoders[pipe].decode(raw, final=not raw)
                if text:
                    self.log(self.selector.get_key(pipe).data, text=text)
                if not raw:
                    self.selector.unregister(pipe)
                    break

    def receive(self):
        while True:
            remaining = self._remaining()
            i = self.buffer.find(b"\n")
            if i > MAX_PACKET or (i < 0 and len(self.buffer) > MAX_PACKET):
                raise _Stop("resource_limit", "Worker message too large")
            if i >= 0:
                self.messages += 1
                if self.messages > 100000:
                    raise _Stop("resource_limit", "Policy call count limit exceeded")
                raw = self.buffer[:i]
                del self.buffer[: i + 1]
                return _packet(raw)
            ready = self.selector.select(remaining)
            self.drain()
            if any(key.fileobj is self.sock for key, _ in ready):
                try:
                    raw = self.sock.recv(65536)
                except OSError:
                    raw = b""
                if not raw:
                    # Worker EOF often precedes the bubblewrap parent's exit.
                    # Killing the parent immediately masks e.g. SIGXCPU as SIGKILL.
                    # Give only the wrapper a bounded grace period, never a tick.
                    try:
                        self.proc.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        pass
                    raise _Stop("protocol_error", "Worker exited without reporting completion")
                self.total += len(raw)
                if self.total > MAX_OUTPUT:
                    raise _Stop("resource_limit", "Policy diagnostic byte limit exceeded")
                self.buffer.extend(raw)

    def close(self):
        self.selector.close()
        self.proc.stdout.close()
        self.proc.stderr.close()


_CALLS = frozenset(
    (
        "within_time_limit",
        "observe",
        "set_velocity",
        "step",
        "stop",
        "get_timestamp",
        "get_rgb",
        "get_depth",
        "get_camera_intrinsics",
        "get_camera_extrinsics",
        "get_point_cloud",
        "get_odometry",
        "get_imu",
    )
)


class _Session:
    """All physical authority lives here, never in the robot object."""

    def __init__(self, task, read, advance, log_file):
        self.task, self.read, self.advance, self.log_file = task, read, advance, log_file
        self.max_steps = math.floor(task["task_constraints"]["time_limit"] / TICK + 1e-6)
        self.steps = self.t = 0
        self.cmd = [0.0] * 3
        self.command_line = self.step_line = None
        self.pending = 0
        self.active = True
        self.observed = self.started = False

    def log(self, kind, **fields):
        self.log_file.write(_json_bytes(dict(fields, kind=kind, t=self.t)))

    def call(self, msg):
        name = msg.get("name")
        line = msg.get("line")
        if (
            type(name) is not str
            or name not in _CALLS
            or type(line) is not int
            or line < 0
            or type(msg.get("args")) is not list
        ):
            _invalid()
        if "error" in msg:
            if type(msg["error"]) is not str:
                _invalid()
        elif name == "set_velocity":
            self.cmd = _command(msg["args"])
            self.command_line = line
        elif name == "stop":
            self.cmd = [0.0] * 3
            self.command_line = line
        elif name == "step":
            args = msg["args"]
            if (
                self.pending
                or len(args) != 1
                or type(args[0]) not in (int, float)
                or not 0 < args[0] <= 3600
            ):
                _invalid("Invalid step duration")
            self.pending = round(args[0] * 10)
            if self.pending <= 0 or abs(args[0] - self.pending / 10) > 1e-6:
                _invalid("Step duration must be a multiple of 0.1 s")
            self.step_line = line
        # Source-line/locals annotations are supplied by the generated program's
        # worker. They never enter the privileged oracle or decide success.
        self.log(
            "call",
            **{
                k: msg[k]
                for k in (
                    "name",
                    "args",
                    "line",
                    "src",
                    "function",
                    "locals",
                    "changes",
                    "stack",
                    "error",
                )
                if k in msg
            },
        )

    def run(self, source, channel):
        if channel.receive() != {"kind": "ready"}:
            _invalid()
        self.started = True
        channel.reset_tick()
        channel.send(_json_bytes({"task": self.task, "source": source, "limits": LIMITS}))
        while True:
            msg = channel.receive()
            kind = msg["kind"]
            if kind == "call":
                self.call(msg)
            elif kind == "observe":
                if self.observed:
                    _invalid("Repeated sensor request without a physical tick")
                start = time.monotonic()
                packet = _sensor_bytes(self.read(), self.t)
                elapsed = time.monotonic() - start
                channel.deadline += elapsed
                channel.idle_deadline += elapsed
                channel.send(packet)
                self.observed = True
            elif kind == "advance":
                if not self.active or self.pending <= 0:
                    _invalid("No active step request")
                channel.drain()
                cmd = _command(self.cmd)
                self.log("advance", cmd=cmd, line=self.step_line, command_line=self.command_line)
                start = time.monotonic()
                more = self.advance(cmd.copy())
                channel.deadline += time.monotonic() - start
                self.pending -= 1
                self.steps += 1
                self.t = self.steps / 10.0
                self.active = bool(more) and self.steps < self.max_steps
                self.observed = False
                channel.reset_tick()
                channel.send(_json_bytes({"active": self.active, "t": self.t}))
            elif kind == "exception":
                if not all(type(msg.get(k)) is str for k in ("error", "traceback")):
                    _invalid()
                self.log(
                    "exception",
                    error=msg["error"],
                    traceback=msg["traceback"],
                    locals=msg.get("locals", {}),
                    line=msg.get("line"),
                )
                return "exception", msg["error"], msg["traceback"]
            elif msg == {"kind": "done"}:
                return "ok", "", ""
            else:
                _invalid()


def execute(
    source: str,
    task: dict,
    read: Callable[[], dict],
    advance: Callable[[list[float]], bool],
    output: Path,
    python: str = sys.executable,
    *,
    idle_seconds: float = 6.0,
    wall_seconds: float = 90.0,
) -> dict:
    """Run a policy once. Caller owns the simulation and its independent oracle.

    The only action is advance([vx,vy,wz]) for exactly 100 ms, returning True
    if more steps are possible. read() returns the current sensor dict. Callback
    exceptions propagate after worker cleanup so broken simulation never counts
    against a policy. Provide a fresh output directory for each run.
    """
    task = _public_task(task)
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    (output / "policy.py").write_text(source, encoding="utf-8")
    status, error, traceback = "infrastructure_error", "", ""
    code = None
    with (output / "software.jsonl").open("wb", buffering=0) as stream:
        session = _Session(task, read, advance, stream)
        sock, child = socket.socketpair()
        with sock, child:
            if len(source.encode("utf-8")) > MAX_SOURCE:
                status, error = "resource_limit", "Policy source exceeds 128 KiB"
            else:
                try:
                    proc = _launch(python, child.fileno())
                except (OSError, RuntimeError) as exc:
                    error = f"Worker setup failed: {exc}"
                else:
                    child.close()
                    channel = _Channel(sock, proc, session.log, idle_seconds, wall_seconds)
                    try:
                        try:
                            status, error, traceback = session.run(source, channel)
                            try:
                                proc.wait(timeout=1.0)
                            except subprocess.TimeoutExpired:
                                raise _Stop(
                                    "timeout", "Worker did not exit after policy returned"
                                ) from None
                            channel.drain()
                            if proc.returncode:
                                raise _Stop("resource_limit", "Worker exited abnormally")
                        except _Stop as exc:
                            status = exc.status if session.started else "infrastructure_error"
                            error = str(exc)
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                        code = proc.wait()
                        channel.close()
        if code in (-signal.SIGXCPU, 128 + signal.SIGXCPU) and session.started:
            status, error = "timeout", "Policy CPU limit exceeded"
        summary = dict(
            status=status,
            error=error,
            traceback=traceback,
            t=session.t,
            steps=session.steps,
            exit_code=code,
            sandbox="bwrap+seccomp",
        )
        session.log("exit", **summary)
    (output / "software.json").write_bytes(_json_bytes(summary))
    return summary
