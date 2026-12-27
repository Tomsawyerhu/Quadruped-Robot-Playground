"""Optional Go2 SDK2-shaped MCP tools backed solely by this episode's simulated sensors."""
from __future__ import annotations

from collections import deque
from math import isfinite
from go2_sdk2_lidar import TOPICS, read_lidar
from go2_sdk2_posture import PostureController, EULER_LIMITS
from go2_sdk2_state import STATE, StateReader
from pole_agent import VelocityAction

LIDAR = dict(zip(('GetCloud','GetCloudBase','GetCloudDeskewed','GetHeightMapArray',
                  'GetVoxelMapCompressed','GetLidarState'),TOPICS))
CAMERA = {'GetImageSample':'VideoClient.GetImageSample','GetFrontVideoFrame':'rt/frontvideostream'}
DEVICE = {
    'ObstaclesAvoidSwitchGet':'ObstaclesAvoidClient.SwitchGet',
    'AutoRecoverGet':'SportClient.AutoRecoverGet',
    'UtrackSwitchGet':'UtrackClient.SwitchGet',
    'IsTracking':'UtrackClient.IsTracking',
    'ServiceList':'RobotStateClient.ServiceList',
}
READS = {**STATE,**CAMERA,**LIDAR,**DEVICE}
GROUPS = {
    'sport': ('GetSportModeState','GetLFSportModeState'),
    'low': ('GetLowState','GetLFLowState'),
    'lf': ('GetLFSportModeState','GetLFLowState'),
    'localization': ('GetSportModeState','GetLFSportModeState','GetRobotPose','GetRobotOdom'),
    'pose': ('GetRobotPose',), 'odom': ('GetRobotOdom',),
    'lidar': (*LIDAR,'GetLidarImu'), 'cloud': ('GetCloud','GetCloudBase','GetCloudDeskewed'),
    'maps': ('GetHeightMapArray','GetVoxelMapCompressed'),
    'video': ('GetFrontVideoFrame',), 'image': ('GetImageSample',),
    'device': tuple(DEVICE),
}
FIELDS = {'motors','feet','imu'}
DEFAULT = dict(queries='all',exclude='',history_s=100.,video_hz=12.5,scan_hz=5.,posture=True)
MOTIONS = ('Move','StopMove','Sit','RiseSit','StandDown','StandUp','Pose','Euler')
DESCR = {
    'GetSportModeState':'Local position, body velocity, yaw speed and stance (SI).',
    'GetLowState':'Available motor, IMU and foot measurements (SI).',
    'GetRobotPose':'Local position and quaternion since episode start.',
    'GetRobotOdom':'Local pose and body twist since episode start.',
    'GetLidarImu':'IMU at rigid scanner mount, including angular acceleration and centripetal correction.',
    'GetCloud':'XYZ in scanner frame.', 'GetCloudBase':'XYZ in body frame.',
    'GetCloudDeskewed':'One instantaneous sweep. Already time aligned, body frame.',
    'GetHeightMapArray':'Sparse 10 cm height grid from visible returns. Missing = unknown.',
    'GetVoxelMapCompressed':'Sparse occupied voxels with decoded indices and a simulated compressed page.',
    'GetLidarState':'Simulated scanner config, sampling and latest return count.',
    'GetImageSample':'Return current, unmodified first-person JPEG.',
    'GetFrontVideoFrame':'Read one timestamped first-person video frame.',
    'Move':'SportClient.Move requires vx, vy, vyaw. Send 0 for unused axes. Positive vx forward, vy left (m/s), vyaw left (rad/s). Limits: vx ±0.65, vy ±0.35, vyaw ±1.0. duration_s 0.15..2.0 (default 1 s).',
    'StopMove':'Request zero translation and yaw rate. duration_s 0.15..2.0, default 0.6 s.',
    'Sit':'Sit down from standing.', 'RiseSit':'Rise from sitting.',
    'StandDown':'Lie down from standing.', 'StandUp':'Rise from lying down.',
    'Pose':'Enable or leave standing body-angle control with flag.',
    'Euler':'Standing Pose only. Body roll ±0.15, pitch ±0.25, yaw ±0.15 rad. Positive pitch looks down.',
}


def _parse(value):
    if isinstance(value,str):
        value=[s.strip() for s in value.split(',') if s.strip()]
    if not isinstance(value,(list,tuple)) or not all(isinstance(x,str) for x in value):
        raise ValueError('Expected comma separated names or a list')
    names=set(value)
    bad=names-(set(READS)|set(READS.values())|set(GROUPS)|FIELDS|{'none','all','history'})
    if bad:
        raise ValueError('Unknown SDK2 feature '+', '.join(sorted(bad)))
    return names


def _expand(keys):
    names={k for k,v in READS.items() if k in keys or v in keys}
    for group in keys.intersection(GROUPS):
        names.update(GROUPS[group])
    return set(READS) if 'all' in keys else names


def features(config):
    allow,block=_parse(config['queries']),_parse(config['exclude'])
    if 'none' in allow and len(allow)>1:
        raise ValueError('none cannot be combined with query names')
    enabled=_expand(allow)
    fields=FIELDS.intersection(allow)
    if fields:
        enabled.add('GetLowState')
    if not fields:
        fields=set(FIELDS)
    fields-=block
    if 'imu' in block:
        enabled.discard('GetLidarImu')
    if not fields:
        enabled.difference_update(GROUPS['low'])
    enabled-=_expand(block)
    return enabled,fields,0. if 'history' in block else config['history_s']


def number(low,high,kind='number'):
    return {'type':kind,'minimum':low,'maximum':high}


def tool(name,history):
    props={'frame_id':number(0,100,'integer')}
    req=['frame_id']
    text=DESCR.get(name,'')
    if name in READS:
        if name.startswith('GetLF'):
            text=DESCR[name.replace('GetLF','Get')]+' Decimated to 10 Hz.'
        text=READS[name]+'. '+(text or 'Read simulated service status.')
        if history and (name in STATE or name in LIDAR or name=='GetFrontVideoFrame'):
            props['time_s']=number(0,1e6)
            text+=' Optional time_s in simulation seconds, latest sample at or before that time.'
            if name in STATE:
                props.update(start_time_s=number(0,1e6),max_samples=number(1,8,'integer'))
        if name in LIDAR and name!='GetLidarState':
            props.update(center_deg=number(-180,180),width_deg=number(.001,360),
                         max_points=number(1,64,'integer'),offset=number(0,100000,'integer'))
            text+=' Azimuth positive left. max_points=1..64, default 24. For more, send offset=next_offset until null.'
    elif name in ('Move','StopMove'):
        if name=='Move':
            props.update(vx=number(-.65,.65),vy=number(-.35,.35),vyaw=number(-1,1))
            req+=['vx','vy','vyaw']
        props['duration_s']=number(.15,2.)
    elif name=='Pose':
        props['flag']={'type':'boolean'}
        req.append('flag')
    elif name=='Euler':
        for axis,limit in zip(('roll','pitch','yaw'),EULER_LIMITS):
            props[axis]=number(-limit,limit)
            req.append(axis)
    return dict(name=name,description=text,inputSchema=dict(type='object',properties=props,
                                                            required=req,additionalProperties=False))


def validate(schema,args):
    if not isinstance(args,dict):
        raise ValueError('Expected a JSON object.')
    errors=[]
    fields=schema['properties']
    missing=[key for key in schema['required'] if key not in args]
    extra=sorted(args.keys()-fields.keys())
    if missing:
        errors.append('Missing required fields: '+', '.join(missing))
    if extra:
        errors.append('Remove unknown fields: '+', '.join(extra))
    for k,v in args.items():
        if k not in fields:
            continue
        field=fields[k]
        kind=field['type']
        if kind=='boolean':
            if type(v) is not bool:
                errors.append(k+' must be true or false')
        elif (type(v) not in (float,int) or (type(v) is float and not isfinite(v)) or (kind=='integer' and type(v) is not int)
              or not field['minimum']<=v<=field['maximum']):
            errors.append(f"{k} requires {kind} from {field['minimum']} to {field['maximum']}")
    if errors:
        if all(k in fields for k in ('vx','vy','vyaw')):
            errors.append('Move requires numeric vx [-0.65, 0.65], vy [-0.35, 0.35], vyaw [-1, 1]. '
                          'Use 0 for unused axes. Optional duration_s [0.15, 2], default 1. '
                          'Example: {"vx":0.2,"vy":0,"vyaw":0}')
        raise ValueError('. '.join(errors)+'.')


class Go2SDK2:
    def __init__(self,ep,scanner,config=None,*,reader=None):
        self.ep=ep
        self.scanner=scanner
        self.cfg={**DEFAULT,**(config or {})}
        if self.cfg.keys()!=DEFAULT.keys() or type(self.cfg['posture']) is not bool:
            raise ValueError('Invalid SDK2 configuration')
        for key in ('history_s','video_hz','scan_hz'):
            val=self.cfg[key]
            if type(val) not in (int,float) or not isfinite(val) or not 0<=val<=(300 if key=='history_s' else 50):
                raise ValueError('Invalid '+key)
        self.queries,self.fields,self.window=features(self.cfg)
        self.actions=set(MOTIONS if self.cfg['posture'] else MOTIONS[:2])
        self.tools=[tool(name,self.window) for name in (*MOTIONS,*READS) if name in self.actions|self.queries]
        self.schemas={t['name']:t['inputSchema'] for t in self.tools}
        motion_instructions=('Go2 EDU simulation. Each Move repeats a body velocity command until its duration expires. '
                           'Move accepts vx in [-0.65,0.65] m/s, vy in [-0.35,0.35] m/s, vyaw in [-1,1] rad/s. '
                           'Use duration_s from 0.15 to 2.0 s. StopMove requests zero velocity. ')
        self.instructions=('Motion is physical, so actual travel may differ. '
                           'Positive axes are forward, left, up. Angles in radians. Only robot observations are available.')
        if self.queries.intersection(set(LIDAR)-{'GetLidarState'}):
            self.instructions+=' Scan pages take at most 64 points. Use offset=next_offset to retrieve more.'
        if self.cfg['posture']:
            self.instructions+=' Walk only when standing. Use RiseSit after Sit, StandUp after StandDown, Pose(false) after Euler.'
        if self.queries and self.window:
            self.instructions+=f' Query timestamps are simulation seconds. Retention is up to {self.window:g} s.'
        self.instructions+=' Request only the observations useful for the next move. Duplicate reads at the same time do not advance the simulation.'
        self.observation_instructions=self.instructions
        self.instructions=motion_instructions+self.instructions
        self.posture=PostureController(ep)
        self.reader=None
        if self.queries.intersection(STATE):
            self.reader=reader or StateReader.from_episode(ep,self.window)
        self.video=deque()
        self.scans=deque()
        self.latest=None
        self.next_video=self.next_scan=0.

    def manifest(self):
        return dict(interface='sdk2-sim-v1',settings=self.cfg,enabled_queries=sorted(self.queries),
                    fields=sorted(self.fields) if self.queries.intersection(STATE) else [],
                    actions=sorted(self.actions),history_s=self.window,tools=self.tools)

    def _append(self,queue,now,data):
        if queue and queue[-1][0]==now:
            queue.pop()
        queue.append((now,data))
        while queue[0][0]<now-self.window-1e-7:
            queue.popleft()

    def _read(self,queue,t):
        if not queue or t>self.ep.sim_time_s+1e-6 or t<self.ep.sim_time_s-self.window-1e-6:
            raise ValueError('No retained sample at this time.')
        for ts,item in reversed(queue):
            if ts<=t+1e-6:
                return ts,item
        raise ValueError('No retained sample at this time.')

    def capture(self):
        now=self.ep.sim_time_s
        if self.reader:
            self.reader.capture(now,self.posture.mode)
        if not self.window or self.ep.finished:
            return
        if ('GetFrontVideoFrame' in self.queries and self.cfg['video_hz'] and now>=self.next_video-1e-6):
            self._append(self.video,now,self.ep._camera_sample('front_camera')['camera_jpeg'])
            self.next_video+=1./self.cfg['video_hz']
        if self.queries.intersection(LIDAR) and self.cfg['scan_hz'] and now>=self.next_scan-1e-6:
            self._append(self.scans,now,self.scanner())
            self.next_scan+=1./self.cfg['scan_hz']

    def observe(self):
        raw=self.ep.observe()
        now=self.ep.sim_time_s
        self.latest=raw['camera_jpeg']
        if 'GetFrontVideoFrame' in self.queries:
            self._append(self.video,now,self.latest)
        return dict(camera_jpeg=self.latest,sensors={'time_s':now})

    def _command(self,name,args):
        if name in ('Move','StopMove'):
            if self.posture.mode!='stand':
                remedy={'pose':'Pose({"flag":false})','down':'StandUp({})','sit':'RiseSit({})'}.get(self.posture.mode)
                hint=f' Call {remedy} first.' if remedy else ''
                raise ValueError('Return to standing before locomotion.'+hint)
            move=VelocityAction(args.get('vx',0.),args.get('vy',0.),args.get('vyaw',0.),
                                args.get('duration_s',1. if name=='Move' else .60),False)
            outcome=self.ep.execute(move)
        else:
            values=([args['flag']] if name=='Pose' else [args[k] for k in ('roll','pitch','yaw')]
                    if name=='Euler' else [])
            outcome=self.ep.after_action(self.posture.execute(name,values))
        # Do not leak disabled IMU/velocity via action telemetry.
        feedback=outcome['feedback']
        public={k:feedback[k] for k in ('elapsed_sim_s','applied_velocity_command') if k in feedback}
        return dict(finished=outcome['finished'],feedback=dict(public,method=name))

    def invoke(self,name,args):
        if name not in self.schemas:
            raise ValueError('Unavailable tool.')
        validate(self.schemas[name],args)
        if name in self.actions:
            return self._command(name,args)
        now=self.ep.sim_time_s
        t=args.get('time_s',now)
        if t>now+1e-6 or t<now-self.window-1e-6:
            raise ValueError(f'Time outside sensor retention window. Use time_s between '
                             f'{max(0.,now-self.window):g} and {now:g}, or omit it for the latest sample.')
        if name in STATE:
            return self.reader.query(name,args,self.fields)
        if name in CAMERA:
            if name=='GetImageSample':
                ts,img=now,self.latest
            else:
                ts,img=self._read(self.video,t)
            if not img:
                raise ValueError('No image available yet')
            return dict(topic=CAMERA[name],time_s=ts,encoding='jpeg',camera_jpeg=img)
        if name in LIDAR:
            if t==now and (not self.scans or self.scans[-1][0]!=now):
                self._append(self.scans,now,self.scanner())
            _,scan=self._read(self.scans,t)
            result=read_lidar(LIDAR[name],scan,{k:v for k,v in args.items() if k!='time_s'})
            if name=='GetLidarState':
                result={k:v for k,v in result.items() if v is not None}
                result['sampling']='simulation: periodic history plus on-demand snapshots'
                result['sim_periodic_hz']=self.cfg['scan_hz'] if self.window else 0
            return result
        if name=='ServiceList':
            services=['sim_sport','sim_front_camera']
            if self.reader:
                services.append('sim_proprioception')
            if self.queries.intersection(LIDAR):
                services.append('sim_lidar')
            return dict(time_s=now,source='simulation_only',services=[
                dict(name=s,status=1,protect=None) for s in services])
        return dict(time_s=now,method=DEVICE[name],enable=False,source='inactive_in_simulation',
                    running=False)
