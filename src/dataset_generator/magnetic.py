"""Physical ENU magnetic field from the installed PX4 WMM tables.

No vehicle/target ground truth or measured heading correction enters this model.
The parser deliberately refuses unknown table layouts rather than guessing units.
"""
import math
from pathlib import Path
import re


def world_field(px4_root, latitude, longitude):
    source = Path(px4_root)/'src/lib/world_magnetic_model/geo_magnetic_tables.hpp'
    text = source.read_text()
    if not -80 <= latitude < 80 or not -180 <= longitude < 180:
        raise ValueError('WMM adapter currently supports interior nonpolar coordinates')
    def lookup(name, scale_name):
        section = text.split(name+'[19][37]')[1].split('};')[0]
        rows = re.findall(r'/\* LAT:.*?\*/\s*\{([^}]+)\}', section)
        table = [[int(v) for v in re.findall(r'-?\d+', row)] for row in rows]
        if len(table)!=19 or any(len(row)!=37 for row in table):
            raise ValueError('Unsupported WMM table layout')
        x,y=(latitude+90)/10,(longitude+180)/10
        i,j=math.floor(x),math.floor(y); a,b=x-i,y-j
        value=(1-a)*((1-b)*table[i][j]+b*table[i][j+1])+a*((1-b)*table[i+1][j]+b*table[i+1][j+1])
        scale=float(re.search(scale_name+r'\s*=\s*([\d.eE+-]+)',text).group(1))
        return value*scale
    decl=lookup('declination_table','WMM_DECLINATION_SCALE_TO_DEGREES')
    incl=lookup('inclination_table','WMM_INCLINATION_SCALE_TO_DEGREES')
    strength=lookup('totalintensity_table','WMM_TOTALINTENSITY_SCALE_TO_NANOTESLA')*1e-9
    d,i=math.radians(decl),math.radians(incl)
    field=[strength*math.cos(i)*math.sin(d),strength*math.cos(i)*math.cos(d),-strength*math.sin(i)]
    return dict(enu_tesla=field,declination_deg=decl,inclination_deg=incl,
                strength_tesla=strength,source=str(source),latitude=latitude,longitude=longitude)
