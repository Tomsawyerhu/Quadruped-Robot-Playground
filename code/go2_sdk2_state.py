"""Read-only SDK2-shaped state in a local gravity-aligned frame. No scene or goal data."""
from __future__ import annotations
from collections import deque
from math import asin, atan2, cos, sin
from pole_lidar import MOUNT_POSITION_M
from pole_sensor_history import (_conjugate, _cross, _foot_kinematics_body, _numbers,
                                 _quat_product, _rotate, _unit_quaternion, create_episode_history)

LEGS = ("FR", "FL", "RR", "RL")
JOINTS = tuple(f"{leg}_{j}_joint" for leg in LEGS for j in ("hip","thigh","calf"))
FEET = (1,0,3,2)  # pole_sensor_history reads FL,FR,RL,RR
STATE = {
    "GetSportModeState": "rt/sportmodestate", "GetLowState": "rt/lowstate",
    "GetLFSportModeState": "rt/lf/sportmodestate", "GetLFLowState": "rt/lf/lowstate",
    "GetRobotPose": "rt/utlidar/robot_pose", "GetRobotOdom": "rt/utlidar/robot_odom",
    "GetLidarImu": "rt/utlidar/imu",
}


def rpy(quat):
    w,x,y,z = quat
    return [atan2(2*(w*x+y*z), 1-2*(x*x+y*y)), asin(max(-1.,min(1.,2*(w*y-z*x)))),
            atan2(2*(w*z+x*y), 1-2*(y*y+z*z))]


def _delta(a, b, dt):
    return [(x-y)/dt for x,y in zip(a,b)]


def _flat(v):
    return [x for i in FEET for x in v[i]]


def _sub(a,b):
    return [x-y for x,y in zip(a,b)]


class StateReader:
    def __init__(self, history, window_s):
        self.raw=history
        self.indices=tuple(history.joint_names.index(name) for name in JOINTS)
        self.records=deque()
        self.window=window_s
        self.previous=None

    @classmethod
    def from_episode(cls, ep, window_s):
        return cls(create_episode_history(ep),window_s)

    def capture(self, now, mode):
        if self.records and now<=self.records[-1][0]:
            return
        raw=self.raw.take_sample()
        if self.previous is None:
            self.origin=raw.position_w
            # Do not subtract pitch/roll or expose the position/yaw of the spawn in USD.
            yaw=rpy(_unit_quaternion(raw.quaternion_w))[2]
            self.start_inv=(cos(.5*yaw),0.,0.,-sin(.5*yaw))
        self.records.append((now,raw,self.previous,mode))
        self.previous=(now,raw)
        # Keep at least one LF sample even when historical queries are disabled.
        while self.records[0][0] < now-max(.12,self.window)-1e-7:
            self.records.popleft()

    def _format(self, entry, name, fields):
        t,s,prev,mode=entry
        q=_unit_quaternion(s.quaternion_w)
        inv=_conjugate(q)
        relative=_quat_product(self.start_inv,q)
        rotation=_numbers(relative,6)
        position=_numbers(_rotate(self.start_inv,_sub(s.position_w,self.origin)))
        velocity=_numbers(_rotate(inv,s.linear_velocity_w))
        gyro=_rotate(inv,s.angular_velocity_w)
        stamp=round(t*1e9)
        head=dict(time_s=t,stamp=dict(sec=stamp//10**9,nanosec=stamp%10**9))
        if name in ('GetRobotPose','GetRobotOdom'):
            head.update(position=position,orientation_wxyz=rotation)
            if name=='GetRobotOdom':
                head.update(linear_velocity_body=velocity,angular_velocity_body=_numbers(gyro))
            return head
        if prev:
            pt,p=prev
            dt=t-pt
            acc=_sub(_delta(s.linear_velocity_w,p.linear_velocity_w,dt),self.raw.gravity_w)
            acc=_rotate(inv,acc)
            if name=='GetLidarImu':
                # Rigid mount: a_P = a_O + alpha x r + omega x (omega x r).
                alpha=_rotate(inv,_delta(s.angular_velocity_w,p.angular_velocity_w,dt))
                tangent=_cross(alpha,MOUNT_POSITION_M)
                normal=_cross(gyro,_cross(gyro,MOUNT_POSITION_M))
                acc=[a+b+c for a,b,c in zip(acc,tangent,normal)]
        imu=dict(quaternion=rotation,rpy=_numbers(rpy(relative),6),gyroscope=_numbers(gyro,5),
                 accelerometer=_numbers(acc,5) if prev else None)
        if name=='GetLidarImu':
            return dict(head,**imu,mount_offset_m=list(MOUNT_POSITION_M))
        if 'imu' in fields:
            head['imu_state']=imu
        if 'feet' in fields:
            head['foot_force']=[int(round(s.foot_support_force[i])) for i in FEET]
        if 'SportModeState' in name:
            head.update(position=position,velocity=velocity,yaw_speed=round(gyro[2],5),
                        sim_posture=mode)
            if 'feet' in fields:
                pos,vel=_foot_kinematics_body(s,inv)
                contact=[(s.position_w[2]-p[2]) for i,p in enumerate(s.foot_position_w)
                         if s.foot_support_force[i]>=1.]
                head.update(foot_position_body=_flat(pos),foot_speed_body=_flat(vel),
                            body_height=round(sum(contact)/len(contact),4) if contact else None)
        else:
            head['tick']=round(1000*t)
            if 'motors' in fields:
                head['motor_state']=[dict(q=round(s.joint_position[i],5),dq=round(s.joint_velocity[i],5),
                                          ddq=round((s.joint_velocity[i]-p.joint_velocity[i])/dt,4) if prev else None,
                                          tau_est=round(s.applied_joint_torque[i],4)) for i in self.indices]
        return head

    def query(self,name,args,fields):
        lf=name.startswith('GetLF')
        samples=[r for r in self.records if not lf or abs(round(10*r[0])-10*r[0])<1e-6]
        if not samples:
            raise ValueError('No samples on this channel yet.')
        when=args.get('time_s',self.records[-1][0])
        start=args.get('start_time_s')
        if when>self.records[-1][0]+1e-6 or when<samples[0][0]-1e-6:
            raise ValueError('Time outside retained samples.')
        rows=[s for s in samples if s[0]<=when+1e-6 and (start is None or s[0]>=start-1e-6)]
        if not rows or (start is not None and start<self.records[-1][0]-self.window-1e-6):
            raise ValueError('No such window in retained sensor data.')
        n=args.get('max_samples',1 if start is None else 4)
        rows=rows[-n:] if start is None or n==1 else (
            [rows[round(i*(len(rows)-1)/(n-1))] for i in range(n)] if len(rows)>n else rows)
        info=dict(topic=STATE[name],source='simulated_proprioception',period_s=.10 if lf else .02,
                  frame='local since spawn, gravity aligned. Twists in body +x forward +y left +z up',
                  units='m, s, rad, m/s, rad/s, specific force m/s^2, wxyz')
        if 'feet' in fields and name.endswith(('SportModeState','LowState')):
            info.update(foot_order=list(LEGS),foot_force_unit='N, peak vertical support over contact buffer')
        if 'motors' in fields and name.endswith('LowState'):
            info.update(motor_order=list(JOINTS),motor_units='rad, rad/s, rad/s^2, Nm')
        readings=[self._format(row,name,fields) for row in rows]
        return dict(info,**readings[0]) if len(rows)==1 else dict(info,samples=readings)
