"""Local SITL-only MAVLink flight control and raw estimator recording."""
import math
import time
import subprocess
import threading
import os
from concurrent.futures import ThreadPoolExecutor
from .scene import route


def climb_command(desired, vertical_until_m, position, armed, released):
    """Optional SITL intervention using the same local estimate as the position controller."""
    if not 0 <= vertical_until_m < desired[2]:
        raise ValueError('Vertical departure must end below observation altitude')
    released = released or vertical_until_m == 0 or (armed and -position[2] >= vertical_until_m)
    return (desired if released else (0., 0., desired[2], desired[3])), released


class Flight:
    def __init__(self,recorder):
        os.environ['MAVLINK20']='1'
        from pymavlink import mavutil
        self.mavutil=mavutil; self.recorder=recorder
        self.connection=mavutil.mavlink_connection('udpin:127.0.0.1:14540',source_system=245)
        self.target=None; self.position=None; self.armed=False; self.last_request=0
        self.processes=[]
        self.last_heartbeat=0
        self.stop=threading.Event(); self.receiver_error=None
        self.receiver=threading.Thread(target=self._receive,daemon=True)
        self.receiver.start()

    def _receive(self):
        try:
            while not self.stop.is_set():
                msg=self.connection.recv_match(blocking=True,timeout=.01)
                received=time.monotonic()
                self.recorder.poll_sync()
                if msg is None: continue
                kind=msg.get_type()
                if kind=='HEARTBEAT' and msg.autopilot==self.mavutil.mavlink.MAV_AUTOPILOT_PX4:
                    self.target=(msg.get_srcSystem(),msg.get_srcComponent()); self.armed=bool(msg.base_mode&128)
                if self.target != (msg.get_srcSystem(),msg.get_srcComponent()): continue
                if kind in ('ODOMETRY','LOCAL_POSITION_NED','ATTITUDE_QUATERNION','GLOBAL_POSITION_INT','GPS_GLOBAL_ORIGIN','HOME_POSITION','SYSTEM_TIME','COMMAND_ACK','STATUSTEXT','HEARTBEAT'):
                    self.recorder.add_telemetry(msg,received)
                if kind=='LOCAL_POSITION_NED': self.position=(msg.x,msg.y,msg.z)
        except Exception as exc:
            self.receiver_error=exc

    def poll(self):
        if self.receiver_error: raise RuntimeError(f'Telemetry receiver failed: {self.receiver_error}')
        if any(p.poll() is not None for p in self.processes):
            raise RuntimeError('Owned simulator/PX4 process exited; see logs')
        if self.target and time.monotonic()-self.last_heartbeat>1:
            self.connection.mav.heartbeat_send(6,8,0,0,4)
            self.last_heartbeat=time.monotonic()
        if self.target and time.monotonic()-self.last_request>3:
            for mid in (32,31,33,49,242): self.command(511,mid,20000,0,0,0,0,0)
            # Request every physics tick. PX4 publishes joint odometry at about
            # 125 Hz here; requesting 100 Hz can skip alternating 8 ms samples.
            self.command(511,331,4000,0,0,0,0,0)
            self.last_request=time.monotonic()

    def command(self,cmd,*params):
        self.connection.mav.command_long_send(*self.target,cmd,0,*params)

    def setpoint(self,desired):
        x,y,z,yaw=desired
        self.connection.mav.set_position_target_local_ned_send(0,*self.target,1,0b100111111000,
            y,x,-z,0,0,0,0,0,0,math.radians(yaw),0)

    def prepare(self,scenario,duration,deadline):
        # Pre-stream position setpoints before switching into Offboard.
        desired=route(scenario,0,duration); stream_start=None; last_arm=0; stable=None
        vertical_until = scenario.get('vertical_until_m', 0.)
        released = False
        transition = None
        while time.monotonic()<deadline:
            self.poll()
            if self.recorder.errors: raise RuntimeError(self.recorder.errors[-1])
            if self.target and self.position is not None:
                position = self.position
                command, allow_xy = climb_command(desired, vertical_until, position, self.armed, released)
                if allow_xy and not released and vertical_until:
                    transition = dict(sim_s=self.recorder.sim_time, ned_m=list(position))
                released = allow_xy
                self.setpoint(command)
                if stream_start is None: stream_start=time.monotonic()
                if time.monotonic()-stream_start>2 and time.monotonic()-last_arm>2:
                    self.command(176,1,6,0,0,0,0,0)  # PX4 custom main mode OFFBOARD
                    if not self.armed: self.command(400,1,0,0,0,0,0,0)
                    last_arm=time.monotonic()
                n,e,d=self.position; x,y,z,_=desired
                if self.armed and released and math.dist((e,n,-d),(x,y,z))<1:
                    if stable is None: stable=self.recorder.sim_time
                    if stable is not None and self.recorder.sim_time-stable>2: return transition
                else: stable=None
            time.sleep(.05)
        raise TimeoutError('PX4 did not arm/reach observation position before wall timeout; inspect telemetry_raw STATUSTEXT/COMMAND_ACK')

    def record_route(self,scenario,duration,deadline):
        # Keep offboard setpoints alive while the service client starts/discovers.
        with ThreadPoolExecutor(max_workers=1) as executor:
            future=executor.submit(subprocess.run,['gz','service','-s','/dataset/start','--reqtype','gz.msgs.Boolean',
                '--reptype','gz.msgs.Boolean','--timeout','5000','--req','data: true'],capture_output=True,text=True,timeout=10)
            while not future.done():
                self.poll(); self.setpoint(route(scenario,0,duration)); time.sleep(.03)
            result=future.result()
        if result.returncode or 'data: true' not in result.stdout:
            raise RuntimeError(f'Target motion start service failed: {result.stdout} {result.stderr}')
        wait_deadline=min(deadline,time.monotonic()+10)
        while self.recorder.motion_start is None and time.monotonic()<wait_deadline:
            self.poll(); self.setpoint(route(scenario,0,duration)); time.sleep(.03)
        start=self.recorder.motion_start
        if start is None: raise RuntimeError('No measured target motion epoch')
        if self.recorder.sim_time>=start: raise RuntimeError('Missed scheduled capture start; retry required')
        self.recorder.start=start; self.recorder.end=start+duration
        while time.monotonic()<deadline:
            self.poll()
            if self.recorder.errors: raise RuntimeError(self.recorder.errors[-1])
            t=self.recorder.sim_time-start
            self.setpoint(route(scenario,max(0,min(t,duration)),duration))
            if t>=duration+.3: return
            time.sleep(.03)
        raise TimeoutError('Observation wall timeout; partial capture preserved')

    def close(self):
        self.stop.set(); self.receiver.join(timeout=2)
        if self.receiver.is_alive(): raise RuntimeError('Telemetry receiver failed to stop')
        self.connection.close()
