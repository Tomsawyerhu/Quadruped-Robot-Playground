"""Stream real RGB frames to a bounded, browser-compatible file. No frame synthesis."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

WIDTH, HEIGHT = 384, 256
FPS, RATE = 25, 50
BUDGET, LIMIT = 7_400_000, 8_000_000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def codecs():
    ffmpeg, probe = shutil.which("ffmpeg"), shutil.which("ffprobe") or shutil.which("ffmpeg.ffprobe")
    if not ffmpeg or ffmpeg.startswith("/snap/"):
        try:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except (ImportError, RuntimeError):
            pass
    if not ffmpeg or not probe:
        raise RuntimeError("Need FFmpeg with libx264 and ffprobe (or ffmpeg.ffprobe)")
    return ffmpeg, probe


def capture_rgb(env, warm=False):
    """Pull the native RGB sensor buffer at the current pose without advancing time."""
    import torch
    with torch.inference_mode():
        camera = env.scene["front_camera"]
        if warm:
            for _ in range(3):
                env.sim.render()
        for _ in range(5):
            env.sim.render()
            camera.update(0., force_recompute=True)
            rgb = camera.data.output["rgb"][0, :, :, :3].contiguous().cpu().numpy()
            require(rgb.shape == (HEIGHT, WIDTH, 3) and str(rgb.dtype) == "uint8", "Unexpected FPV format")
            if rgb.max() != rgb.min():
                return rgb.tobytes()
        raise RuntimeError("Empty Isaac Lab camera buffer")


def check_stream(probe, path, count):
    # Preload a fast-start MP4 on stdin so an isolated ffprobe need not open the mount.
    data = path.read_bytes()
    require(0 < len(data) < LIMIT, "Video exceeds browser upload limit")
    require(0 < data.find(b"moov") < data.find(b"mdat"), "MP4 was not indexed for progressive playback")
    keys = "stream=codec_name,width,height,pix_fmt,avg_frame_rate,nb_read_frames,duration"
    check = subprocess.run([probe, "-v", "error", "-threads", "1", "-count_frames",
                            "-select_streams", "v:0", "-show_entries", keys, "-of", "json", "pipe:0"],
                           input=data, capture_output=True, timeout=100, check=True)
    errors = [x for x in check.stderr.decode(errors="replace").splitlines()
              if x.strip() and "unable to open display" not in x.lower()]
    require(not errors, "Decoder warning: " + " ".join(errors)[:300])
    stream, = json.loads(check.stdout)["streams"]
    require((stream["codec_name"], stream["pix_fmt"], stream["width"], stream["height"],
             stream["avg_frame_rate"], int(stream["nb_read_frames"])) ==
            ("h264", "yuv420p", WIDTH, HEIGHT, f"{FPS}/1", count), f"Invalid MP4 stream: {stream}")
    require(abs(float(stream["duration"]) - count / FPS) < 1e-4, "MP4 frame clock changed")
    return dict(codec="h264", pixel_format="yuv420p", width=WIDTH, height=HEIGHT, fps=FPS,
                frames=count, duration_s=count / FPS, size_bytes=len(data), sha256=sha256(data).hexdigest())


class FPVRecorder:
    """Write tick 0, every two control ticks and the exact terminal tick."""

    def __init__(self, work, ticks=None):
        self.work, self.ticks = Path(work), ticks
        require(ticks is None or ticks > 1, "Missing movement timeline")
        self.total = (ticks + 1) // 2 + 1 if ticks is not None else None
        self.count = 0
        self.last_tick = None
        self.totaltime = self.total / FPS if self.total is not None else None
        self.encoder, self.probe = codecs()
        self.video = self.work / "recording.mp4"
        self.hash = sha256()
        self.process = None

    def _options(self, kbps):
        return ["-an", "-c:v", "libx264", "-preset", "veryfast", "-threads", "2",
                "-g", "50", "-pix_fmt", "yuv420p", "-maxrate", f"{kbps}k", "-bufsize", f"{kbps}k",
                "-movflags", "+faststart"]

    def __enter__(self):
        # Leave room for one VBV buffer and the MP4 index even on very long walks.
        rate = (min(3000, int(8 * (BUDGET - 130000) / (self.totaltime + 1) / 1000))
                if self.totaltime is not None else 1000)
        require(rate >= 100, "Excessive replay length")
        command = [self.encoder, "-nostdin", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s:v", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "pipe:0",
                   *self._options(rate), "-crf", "19", str(self.video)]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE)
        return self

    def __exit__(self, kind, value, traceback):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        if not self.process.stdin.closed:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass

    def push(self, tick, rgb):
        expected = 2 * self.count if self.ticks is None else min(2 * self.count, self.ticks)
        require(tick == expected and (self.total is None or self.count < self.total), f"Frame clock mismatch at tick {tick}")
        require(len(rgb) == WIDTH * HEIGHT * 3, "Incomplete RGB frame")
        self.process.stdin.write(rgb)
        self.hash.update(rgb)
        self.count += 1
        self.last_tick = tick

    def capture(self, tick, env):
        if tick == self.ticks or tick % 2 == 0:
            self.push(tick, capture_rgb(env, warm=tick == 0))

    def finish(self, *, final_tick=None, env=None):
        if self.ticks is None:
            require(type(final_tick) is int and final_tick > 1, "Missing terminal movement tick")
            self.ticks = final_tick
            self.total = (self.ticks + 1) // 2 + 1
            self.totaltime = self.total / FPS
            if self.ticks % 2 and self.count == self.total - 1:
                self.capture(self.ticks, env)
        require(self.count == self.total and self.last_tick == self.ticks, "Replay does not end at the terminal tick")
        self.process.stdin.close()
        require(self.process.wait(timeout=120) == 0, "FFmpeg encoding failed")
        retries = 0
        while self.video.stat().st_size > BUDGET and retries < 2:
            rate = int(8 * (BUDGET - 240000) / (self.totaltime + 1) / 1000 * .86**retries)
            destination = self.work / f"compact-{retries}.mp4"
            subprocess.run([self.encoder, "-nostdin", "-v", "error", "-n", "-threads", "1", "-i", str(self.video),
                            *self._options(rate), "-b:v", f"{rate}k", str(destination)], check=True, timeout=300)
            self.video = destination
            retries += 1
        if self.probe.startswith('/snap/'):
            from streamcheck import decode_internal
            meta = decode_internal(self.video, self.count, self.encoder)
        else:
            meta = check_stream(self.probe, self.video, self.count)
        return dict(**meta, rgb_sha256=self.hash.hexdigest(), encoding_retries=retries,
                    first_tick=0, last_tick=self.ticks, tick_stride=2,
                    frame_tick="min(2 * frame_index, last_tick)", tick_hz=RATE)
