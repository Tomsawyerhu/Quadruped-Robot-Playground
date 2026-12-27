"""Validate a H.264 MP4 by decoding every frame with FFmpeg when ffprobe is unavailable."""
from hashlib import sha256
import subprocess,re
def decode_internal(path, count, ffmpeg, width=384,height=256,fps=25,limit=8000000):
    data=path.read_bytes()
    if not (0<len(data)<limit and 0<data.find(b'moov')<data.find(b'mdat')):
        raise ValueError("Invalid MP4 bounds or missing faststart")
    command=[ffmpeg,'-v','info','-hide_banner','-xerror','-nostdin','-threads','1','-i',str(path),'-map','0:v:0','-an','-fps_mode','passthrough','-threads','1','-f','null','-']
    p=subprocess.run(command,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True,timeout=150,check=True)
    source=p.stderr.split('Stream mapping:')[0]
    video=next(line for line in source.splitlines() if 'Video:' in line)
    lengths=re.search(r'Duration: (\d+):(\d+):([\d.]+)',source)
    stream_duration=int(lengths[1])*3600+int(lengths[2])*60+float(lengths[3])
    decoded=int(re.findall(r'frame=\s*(\d+)',p.stderr)[-1])
    if not ('Video: h264' in video and 'yuv420p' in video and f'{width}x{height}' in video and
            f' {fps} fps' in video and decoded==count and abs(stream_duration-count/fps)<.0001):
        raise ValueError('Unexpected video stream or timeline: '+video)
    return dict(codec='h264',pixel_format='yuv420p',width=width,height=height,fps=fps,
                frames=count,duration_s=count/fps,size_bytes=len(data),sha256=sha256(data).hexdigest())
