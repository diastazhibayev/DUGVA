"""Causal metric CV Kalman filtering, independent per confirmed image track.

Raw geolocation is never replaced. No target reference or future frame is used.
Continuous white acceleration Q follows the standard constant-velocity model;
the algorithm is a simpler baseline motivated by Liu & Zhang (2021), not IMM-PF.
"""
import math
import numpy as np
from .geolocation import FlatGroundGeolocator


def local_offset(latitude,longitude,origin):
    lat=math.radians(origin[0]); e2=6.69437999014e-3
    d=math.sqrt(1-e2*math.sin(lat)**2)
    n=6378137/d; m=6378137*(1-e2)/d**3
    return np.array([math.radians((longitude-origin[1]+180)%360-180)*n*math.cos(lat),
                     math.radians(latitude-origin[0])*m])


class GeoTrackFilter:
    def __init__(self,measurement_sigma_m=2.,acceleration_psd=4.,max_gap_s=1.):
        if not all(math.isfinite(v) and v>0 for v in (measurement_sigma_m,acceleration_psd,max_gap_s)):
            raise ValueError('Filter noise and gap parameters must be finite and positive')
        self.r=measurement_sigma_m**2; self.q=acceleration_psd; self.max_gap=max_gap_s
        self.tracks={}

    def prune(self,timestamp):
        self.tracks={k:v for k,v in self.tracks.items() if 0<=timestamp-v['timestamp']<=self.max_gap}

    def update(self,track_id,timestamp,latitude,longitude):
        if track_id is None: return {'status':'untracked'}
        if not all(math.isfinite(v) for v in (timestamp,latitude,longitude)):
            raise ValueError('Nonfinite geographic observation')
        previous=self.tracks.get(track_id)
        reset=previous is None or not 0<timestamp-previous['timestamp']<=self.max_gap
        if reset:
            previous=dict(origin=(latitude,longitude),x=np.zeros(4),
                          p=np.diag([self.r,self.r,25.,25.]),timestamp=timestamp)
        else:
            dt=timestamp-previous['timestamp']; identity=np.eye(2)
            f=np.block([[identity,identity*dt],[np.zeros((2,2)),identity]])
            q=self.q*np.block([[identity*dt**3/3,identity*dt**2/2],
                              [identity*dt**2/2,identity*dt]])
            x=f@previous['x']; p=f@previous['p']@f.T+q
            h=np.hstack([identity,np.zeros((2,2))]); r=identity*self.r
            z=local_offset(latitude,longitude,previous['origin'])
            gain=np.linalg.solve(h@p@h.T+r,h@p).T
            previous['x']=x+gain@(z-h@x)
            residual=np.eye(4)-gain@h
            previous['p']=residual@p@residual.T+gain@r@gain.T
            previous['timestamp']=timestamp
        self.tracks[track_id]=previous
        x,p=previous['x'],previous['p']
        lat,lon=FlatGroundGeolocator._offset_wgs84(*previous['origin'],x[1],x[0])
        return dict(status='initialized' if reset else 'updated',latitude=lat,longitude=lon,
                    east_velocity_m_s=float(x[2]),north_velocity_m_s=float(x[3]),
                    position_covariance_en_m2=p[:2,:2].tolist(),
                    note='Filter covariance conditional on assumed white noise; excludes systematic pose/GPS errors.')
