"""Isolated worker. Executed by sandbox.py in a private mount and PID namespace."""
import copy
import ctypes
import errno
from itertools import islice
import json
import linecache
import math
import numbers
import os
import resource
import sys
import traceback


def _restrict():
    # Install this in the clean worker after imports and before reading source.
    # No spawn/exec, sockets, namespace changes, tracing, mounts or mutation of
    # the resource limits. Open files only within the read-only namespace.
    for what, limit in ((resource.RLIMIT_AS, 1536 * 1024**2),
                        (resource.RLIMIT_FSIZE, 0), (resource.RLIMIT_CORE, 0),
                        (resource.RLIMIT_NOFILE, 64)):
        resource.setrlimit(what, (limit, limit))
    resource.setrlimit(resource.RLIMIT_CPU, (60, 62))
    sc = ctypes.CDLL("libseccomp.so.2")
    u32, ptr = ctypes.c_uint32, ctypes.c_void_p
    sc.seccomp_init.argtypes = (u32,)
    sc.seccomp_init.restype = ptr
    sc.seccomp_syscall_resolve_name.argtypes = (ctypes.c_char_p,)
    sc.seccomp_rule_add.argtypes = (ptr, u32, ctypes.c_int, ctypes.c_uint)
    sc.seccomp_load.argtypes = sc.seccomp_release.argtypes = (ptr,)
    sc.seccomp_release.restype = None
    ctx = sc.seccomp_init(0x00050000 | errno.EPERM)  # SCMP_ACT_ERRNO
    if not ctx:
        raise RuntimeError("seccomp setup failed")
    try:
        allowed = """
        read write readv writev pread64 close fstat stat lstat newfstatat statx
        statfs fstatfs lseek open openat getdents64 access faccessat readlink
        readlinkat fcntl dup dup2 dup3 getcwd chdir umask
        mmap mprotect munmap mremap brk madvise futex sched_yield sched_getaffinity
        getcpu getrandom uname sysinfo getpid getppid gettid getuid geteuid
        getgid getegid getgroups getrlimit getrusage times gettimeofday
        clock_gettime clock_getres clock_nanosleep nanosleep time
        poll ppoll select pselect6 epoll_create1 epoll_ctl epoll_wait
        sigaltstack rt_sigaction rt_sigprocmask rt_sigreturn rt_sigpending
        restart_syscall exit exit_group
        """
        for name in allowed.split():
            number = sc.seccomp_syscall_resolve_name(name.encode("ascii"))
            if number < 0 or sc.seccomp_rule_add(ctx, 0x7FFF0000, number, 0):
                raise RuntimeError("Cannot install syscall rule for " + name)
        if sc.seccomp_load(ctx):
            raise RuntimeError("Cannot load seccomp")
    finally:
        sc.seccomp_release(ctx)


def _send(kind, **fields):
    data = json.dumps(dict(fields, kind=kind), separators=(",", ":"), allow_nan=False)
    buf = memoryview((data + "\n").encode("ascii"))
    while buf:
        buf = buf[os.write(_fd, buf):]


def _reply():
    line = _reader.readline()
    if not line:
        raise EOFError("Simulator disconnected")
    return json.loads(line)


def _small(obj, levels=1):
    """Bound diagnostics. Never repr a user object or scan full images."""
    if obj is None or type(obj) is bool:
        return obj
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if math.isfinite(value) else str(value)
    if isinstance(obj, (int, np.integer)):
        value = int(obj)
        return value if value.bit_length() <= 100 else "<large int>"
    if isinstance(obj, str):
        return obj[:96]
    if type(obj) is np.ndarray:
        if obj.size <= 6 and obj.ndim <= 1 and obj.dtype.kind in "biuf":
            return _small(obj.tolist(), 1)
        return {"shape": list(obj.shape), "dtype": str(obj.dtype)[:40]}
    if levels and type(obj) in (tuple, list):
        return [_small(x, 0) for x in obj[:6]]
    if levels and type(obj) is dict:
        return {k[:40]: _small(v, 0) for k, v in islice(obj.items(), 5) if type(k) is str}
    return "<" + type(obj).__name__[:40] + ">"


def _locals(frame):
    values = {}
    size = 0
    while frame and frame.f_code.co_filename == "policy.py":
        items = frame.f_locals
        if "self" in items:
            try:
                items = {**items, **{"self." + k: v for k, v in
                         islice(vars(items["self"]).items(), 12) if type(k) is str}}
            except Exception:
                pass
        for k, v in items.items():
            if type(k) is not str or k.startswith("_") or k in values or k == "robot":
                continue
            if k == "task" or callable(v) or isinstance(v, type(sys)):
                continue
            try:
                item = _small(v)
                length = len(json.dumps(item)) + len(json.dumps(k[:60]))
                if length > 550 or size + length > 3400:
                    continue
                size += length
                values[k[:60]] = item
            except Exception:
                continue
        frame = frame.f_back
    return values


def _site(frame):
    stack = []
    while frame:
        if frame.f_code.co_filename == "policy.py":
            stack.append({"function": frame.f_code.co_name[:60], "line": frame.f_lineno})
            if len(stack) == 5:
                break
        frame = frame.f_back
    site = stack[0] if stack else {"function": "", "line": 0}
    src = linecache.getline("policy.py", site["line"]).strip()[:180]
    return {**site, "src": src, "stack": stack[1:]}


class _Ended(BaseException):
    pass


class Robot:
    """The public interface. Physical authority remains in the simulator."""

    def __init__(self, limits):
        self._active = True
        self._t = 0.0
        self._sample = None
        self._previous = {}
        self._limits = limits

    def _record(self, name, *args):
        frame = sys._getframe(2)
        site = _site(frame)
        if name in ("set_velocity", "stop", "step"):
            values = _locals(frame)
            changes = {}
            key = (name, site["function"])
            for k, v in self._previous.get(key, {}).items():
                if k in values and v != values[k]:
                    changes[k] = [v, values[k]]
            self._previous[key] = values
            site.update(locals=values, changes=changes)
        _send("call", name=name, args=args, **site)

    def _reject(self, name, args, error):
        frame = sys._getframe(2)
        _send("call", name=name, args=[_small(v) for v in args], error=str(error),
              locals=_locals(frame), **_site(frame))
        raise error

    def _read(self):
        if self._sample is None:
            _send("observe")
            obs = _reply()
            h, w = obs.pop("shape")
            obs["rgb"] = np.frombuffer(_reader.read(h * w * 3), np.uint8).reshape(h, w, 3)
            obs["depth"] = np.frombuffer(_reader.read(h * w * 4), "<f4").reshape(h, w)
            obs["K"] = np.asarray(obs["K"], dtype=np.float64)
            obs["T"] = np.asarray(obs["T"], dtype=np.float64)
            self._sample = obs
        return self._sample

    def within_time_limit(self):
        self._record("within_time_limit")
        return self._active

    def observe(self):
        self._record("observe")
        return copy.deepcopy(self._read())

    def get_rgb(self):
        self._record("get_rgb")
        return self._read()["rgb"].copy()

    def get_depth(self):
        self._record("get_depth")
        return self._read()["depth"].copy()

    def get_camera_intrinsics(self):
        self._record("get_camera_intrinsics")
        return self._read()["K"].copy()

    def get_camera_extrinsics(self):
        self._record("get_camera_extrinsics")
        return self._read()["T"].copy()

    def get_point_cloud(self):
        self._record("get_point_cloud")
        sample = self._read()
        depth = sample["depth"]
        v, u = np.nonzero(np.isfinite(depth) & (depth > 0))
        pixels = np.column_stack((u, v, np.ones(len(u))))
        rays = pixels @ np.linalg.inv(sample["K"]).T
        optical = rays * depth[v, u, None]
        T = sample["T"]
        return (optical @ T[:3, :3].T + T[:3, 3]).astype(np.float32)

    def get_odometry(self):
        self._record("get_odometry")
        return self._read()["odom"].copy()

    def get_imu(self):
        self._record("get_imu")
        return copy.deepcopy(self._read()["imu"])

    def get_timestamp(self):
        self._record("get_timestamp")
        return self._t

    def set_velocity(self, vx, vy, wz):
        values = []
        for name, v, limit in zip(("vx", "vy", "wz"), (vx, vy, wz), self._limits):
            if isinstance(v, bool) or not isinstance(v, numbers.Real):
                self._reject("set_velocity", (vx, vy, wz), TypeError(f"{name} must be a real scalar"))
            if not math.isfinite(v) or abs(v) > limit + 1e-7:
                self._reject("set_velocity", (vx, vy, wz),
                             ValueError(f"{name}={v} exceeds velocity limits [{-limit}, {limit}]"))
            # Permit the floating-point representation of a boundary, e.g. float32(0.4).
            values.append(max(-limit, min(float(v), limit)))
        self._record("set_velocity", *values)

    def stop(self):
        self._record("stop")

    def step(self, dt=0.1):
        if not self._active:
            raise _Ended()
        if isinstance(dt, bool) or not isinstance(dt, numbers.Real) or not 0 < dt <= 3600:
            self._reject("step", (dt,), ValueError("step(dt) requires a positive multiple of 0.1 s"))
        count = round(float(dt) * 10)
        if not count or abs(float(dt) - count / 10) > 1e-6:
            self._reject("step", (dt,), ValueError("step(dt) requires a positive multiple of 0.1 s"))
        self._record("step", float(dt))
        for _ in range(count):
            _send("advance")
            reply = _reply()
            self._t, self._active = reply["t"], reply["active"]
            self._sample = None
            if not self._active:
                break
        return self._active


def _report(exc):
    frames = traceback.walk_tb(exc.__traceback__)
    frame, line = None, None
    for current, n in frames:
        if current.f_code.co_filename == "policy.py":
            frame, line = current, n
    if isinstance(exc, SyntaxError):
        line = exc.lineno
    trace = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__, limit=-24))
    error = f"{type(exc).__name__}: {exc}"
    # Bound after escaping arbitrary Unicode to stay within the IPC packet limit.
    while len(json.dumps(trace)) > 40000:
        trace = trace[-max(1, len(trace) // 2):]
    _send("exception", error=error[:600], traceback=trace, line=line,
          locals=_locals(frame) if frame else {})


def _run():
    _send("ready")
    spec = _reply()
    source = spec["source"]
    linecache.cache["policy.py"] = (len(source), None, source.splitlines(True), "policy.py")
    scope = _policy_scope()
    try:
        exec(compile(source, "policy.py", "exec"), scope)
        if not callable(scope.get("run_policy")):
            raise TypeError("Define run_policy(robot, task)")
        scope["run_policy"](Robot(spec["limits"]), spec["task"])
    except _Ended:
        pass
    except BaseException as exc:
        _report(exc)
        return
    _send("done")


def _policy_scope():
    """Dataclasses and typing resolve postponed annotations through sys.modules."""
    from types import ModuleType

    module = ModuleType("policy")
    module.__file__ = "policy.py"
    sys.modules[module.__name__] = module
    return vars(module)


if __name__ == "__main__":
    _fd = int(sys.argv[1])
    _reader = os.fdopen(_fd, "rb", closefd=False)
    sys.path.append("/packages")
    import numpy as np
    import cv2
    cv2.setNumThreads(1)
    import scipy  # noqa: F401 - preload before syscall restrictions
    _restrict()
    _run()
