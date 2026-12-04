"""Compact scenes with original low-poly textured assets; no network required."""
from __future__ import annotations
import copy
import math
from pathlib import Path
import xml.etree.ElementTree as E
import numpy as np
import cv2
from .common import write_json


CAR_PAINT_BGR = {'red': (55, 70, 200), 'blue': (200, 70, 55)}


def car_colors(scenario):
    count = 2 if int(scenario['id']) == 6 else 1
    colors = scenario.get('car_colors', ('red',) * count)
    if (not isinstance(colors, (list, tuple)) or len(colors) != count
            or any(color not in tuple(CAR_PAINT_BGR) for color in colors)):
        raise ValueError(f'car_colors must contain {count} entries chosen from red and blue')
    return colors


def lane_separation(scenario):
    separation = float(scenario.get('lane_separation_m', 2.1))
    if not math.isfinite(separation) or separation <= 0:
        raise ValueError('lane_separation_m must be positive and finite')
    return separation


def target_positions(scenario, t, duration):
    sid = int(scenario['id'])
    if sid == 4:
        return [(scenario.get('speed_m_s',3)*(t-duration/2),0,0)]
    if sid == 5:
        a=.035*t+.0015*t*t
        return [(14*math.sin(a),14*(1-math.cos(a)),0)]
    if sid == 6:
        half_spacing = lane_separation(scenario) / 2
        x = (t - duration / 2) * .65
        return [(x, -half_spacing, 0), (-x, half_spacing, 0)]
    return [(0,0,0)]


def route(scenario, t, duration):
    """ENU xyz and NED yaw degrees, desired PX4 position."""
    h=scenario['altitude_m']; sid=int(scenario['id'])
    if sid == 2:
        return (scenario.get('speed_m_s',1)*(t-duration/2),0,h,0)
    if sid == 3:
        a=-.5+t/duration
        radius=h*math.tan(math.radians(scenario['camera_tilt_deg']))
        return (radius*math.sin(a),-radius*math.cos(a),h,-math.degrees(a))
    if sid == 5:
        x,y,_=target_positions(scenario,t,duration)[0]
        return (x,y,h,0)
    if sid == 6:
        return (0,-h*math.tan(math.radians(scenario['camera_tilt_deg'])),h,0)
    return (0,0,h,0)


def camera_rotation(yaw_ned, tilt):
    # Camera sensor Gazebo axes: forward +X, left +Y, up +Z.
    yaw=math.pi/2-math.radians(yaw_ned); p=math.pi/2-math.radians(tilt)
    cz,sz,cp,sp=math.cos(yaw),math.sin(yaw),math.cos(p),math.sin(p)
    return np.array([[cz*cp,-sz,cz*sp],[sz*cp,cz,sz*sp],[-sp,0,cp]])


def project(point, camera_position, rotation, K):
    local=rotation.T@(np.asarray(point)-camera_position)
    if local[0]<=0: raise ValueError('target behind camera')
    return (K[0][2]-K[0][0]*local[1]/local[0], K[1][2]-K[1][1]*local[2]/local[0])


def calibration(profile,hfov,tilt):
    w,h=profile['width'],profile['height']; f=w/(2*math.tan(math.radians(hfov)/2))
    return {'kind':'simulation calibration','K':[[f,0,w/2],[0,f,h/2],[0,0,1]],
        'width':w,'height':h,'hfov_deg':hfov,'distortion_model':'none',
        'near_m':.1,'far_m':300,'body_frame':'FLU','world_frame':'ENU',
        'px4_body_frame':'FRD','px4_world_frame':'NED','quaternion_order':'wxyz',
        'rotation_direction':'local to world','camera_sensor_axes':'X forward Y left Z up',
        'optical_axes':'X right Y down Z forward',
        'camera_translation_body_flu_m':[0,0,.1],
        'camera_pitch_body_flu_rad':math.pi/2-math.radians(tilt),
        'ground_plane_enu':[0,0,1,0],
        'origin':{'latitude':47.397742,'longitude':8.545594,'elevation_m':488,'datum':'Gazebo spherical WGS84 elevation'},
        'target_reference':'model origin at ground-centre; roof/bbox centre is not the same point'}


def preflight(scenario,profile,hfov,duration):
    car_colors(scenario)
    cal=calibration(profile,hfov,scenario['camera_tilt_deg']); pixels=[]
    for t in np.linspace(0,duration,121):
        x,y,z,yaw=route(scenario,t,duration)
        for point in target_positions(scenario,t,duration):
            u,v=project(point,np.array([x,y,z+.1]),camera_rotation(yaw,scenario['camera_tilt_deg']),cal['K'])
            if not (8<u<profile['width']-8 and 8<v<profile['height']-8):
                raise ValueError(f"Scenario {scenario['id']}: target leaves frame at {t:.2f}s ({u:.1f},{v:.1f}); adjust route/FOV/height")
            pixels.append(cal['K'][0][0]*1.8/z)
    return {'minimum_nominal_car_width_px':min(pixels),'samples':121,
            'note':'ideal planned poses only; actual recorded visibility checked separately'}


def element(parent,tag,text=None,**attrs):
    node=E.SubElement(parent,tag,attrs)
    if text is not None: node.text=str(text)
    return node


def box(world,name,xyz,size,color,collision=False):
    model=element(world,'model',name=name); element(model,'static','true')
    element(model,'pose',' '.join(map(str,(*xyz,0,0,0))))
    link=element(model,'link',name='link')
    visual=element(link,'visual',name='visual'); geometry=element(visual,'geometry')
    element(element(geometry,'box'),'size',' '.join(map(str,size)))
    material=element(visual,'material'); element(material,'diffuse',color); element(material,'ambient',color)
    if collision:
        c=element(link,'collision',name='collision'); c.append(copy.deepcopy(geometry))
    return visual


def car_mesh(folder,seed,color='red'):
    """Original ~100 triangle car mesh: tapered cabin, body, windows, wheels."""
    rng=np.random.default_rng(seed)
    texture=np.full((128,128,3),CAR_PAINT_BGR[color],np.uint8)
    texture[:64]=np.clip(texture[:64].astype(float)+rng.normal(0,3,(64,128,1)),0,255)
    texture[64:96]=(40,35,30); texture[96:]=(22,22,22)
    cv2.imwrite(str(folder/'car.png'),texture)
    lines=['mtllib car.mtl','usemtl car']; count=0; uv_count=0; normal_count=0
    dae_positions=[]; dae_normals=[]; dae_uv=[]; dae_indices=[]
    # Each part contributes an actual mesh; no simulator primitive vehicles.
    parts=[((0,0,.55),(4.4,1.8,.65),1), ((-.15,0,1.12),(2.3,1.55,.65),2)]
    parts += [((x,y,.32),(.65,.22,.65),3) for x in (-1.35,1.35) for y in (-.87,.87)]
    for (x,y,z),(lx,ly,lz),mat in parts:
        vertices=[(x+a*lx/2,y+b*ly/2,z+c*lz/2) for c in (-1,1) for b in (-1,1) for a in (-1,1)]
        if mat==2:
            vertices=[(vx*.78,vy*.83,vz) if i>=4 else (vx,vy,vz) for i,(vx,vy,vz) in enumerate(vertices)]
        lines += [f'v {a} {b} {c}' for a,b,c in vertices]
        for face_index,face in enumerate(((1,3,4,2),(5,6,8,7),(1,2,6,5),(3,7,8,4),(1,5,7,3),(2,4,8,6))):
            texture_v=.75 if mat==1 or (mat==2 and face_index==1) else (.38 if mat==2 else .1)
            # Nondegenerate UVs and explicit face normals are required by
            # Ogre's tangent generation; one UV for a whole face is invalid.
            for u,v in ((.1,texture_v-.05),(.9,texture_v-.05),(.9,texture_v+.05),(.1,texture_v+.05)):
                lines.append(f'vt {u} {v}')
            a,b,c=(np.array(vertices[index-1]) for index in face[:3])
            normal=np.cross(b-a,c-a); normal=normal/np.linalg.norm(normal)
            lines.append('vn '+' '.join(map(str,normal))); normal_count+=1
            for triangle in ((0,1,2),(0,2,3)):
                lines.append('f '+' '.join(f'{count+face[j]}/{uv_count+j+1}/{normal_count}' for j in triangle))
                dae_indices.extend([len(dae_positions)+j for j in triangle])
            dae_positions.extend([vertices[index-1] for index in face])
            dae_normals.extend([normal.tolist()]*4)
            dae_uv.extend([(.1,texture_v-.05),(.9,texture_v-.05),(.9,texture_v+.05),(.1,texture_v+.05)])
            uv_count+=4
        count+=8
    (folder/'car.obj').write_text('\n'.join(lines)+'\n')
    (folder/'car.mtl').write_text('newmtl car\nKa 1 1 1\nKd 1 1 1\nmap_Kd car.png\n')
    # COLLADA explicitly declares metres and Z-up, avoiding OBJ importer
    # ambiguities across Ogre render engines.
    dae=E.Element('COLLADA',xmlns='http://www.collada.org/2005/11/COLLADASchema',version='1.4.1')
    asset=element(dae,'asset'); element(asset,'unit',name='meter',meter='1'); element(asset,'up_axis','Z_UP')
    images=element(dae,'library_images'); element(element(images,'image',id='paint'),'init_from','car.png')
    effect=element(element(dae,'library_effects'),'effect',id='paint-effect'); profile=element(effect,'profile_COMMON')
    surface=element(element(profile,'newparam',sid='paint-surface'),'surface',type='2D'); element(surface,'init_from','paint')
    sampler=element(element(profile,'newparam',sid='paint-sampler'),'sampler2D'); element(sampler,'source','paint-surface')
    phong=element(element(profile,'technique',sid='common'),'phong')
    element(element(phong,'diffuse'),'texture',texture='paint-sampler',texcoord='UVSET0')
    element(element(phong,'ambient'),'color','0.4 0.4 0.4 1')
    material=element(element(dae,'library_materials'),'material',id='paint-material'); element(material,'instance_effect',url='#paint-effect')
    mesh=element(element(element(dae,'library_geometries'),'geometry',id='car-geometry'),'mesh')
    for name,data,params in [('positions',dae_positions,('X','Y','Z')),('normals',dae_normals,('X','Y','Z')),('uv',dae_uv,('S','T'))]:
        source=element(mesh,'source',id=name); flat=[str(v) for row in data for v in row]
        element(source,'float_array',' '.join(flat),id=name+'-array',count=str(len(flat)))
        accessor=element(element(source,'technique_common'),'accessor',source='#'+name+'-array',count=str(len(data)),stride=str(len(params)))
        for param in params: element(accessor,'param',name=param,type='float')
    element(element(mesh,'vertices',id='car-vertices'),'input',semantic='POSITION',source='#positions')
    triangles=element(mesh,'triangles',material='paint-symbol',count=str(len(dae_indices)//3))
    for semantic,source,offset in [('VERTEX','#car-vertices','0'),('NORMAL','#normals','1'),('TEXCOORD','#uv','2')]:
        item=element(triangles,'input',semantic=semantic,source=source,offset=offset)
        if semantic=='TEXCOORD': item.set('set','0')
    element(triangles,'p',' '.join(str(i) for index in dae_indices for i in (index,index,index)))
    visual_scene=element(element(dae,'library_visual_scenes'),'visual_scene',id='Scene')
    instance=element(element(visual_scene,'node',id='Car'),'instance_geometry',url='#car-geometry')
    binding=element(element(element(instance,'bind_material'),'technique_common'),'instance_material',symbol='paint-symbol',target='#paint-material')
    element(binding,'bind_vertex_input',semantic='UVSET0',input_semantic='TEXCOORD',input_set='0')
    element(element(dae,'scene'),'instance_visual_scene',url='#Scene')
    E.ElementTree(dae).write(folder/'car.dae',encoding='utf-8',xml_declaration=True)


def build(folder,scenario,profile,suite,plugin):
    colors = car_colors(scenario)
    folder=Path(folder).resolve(); assets=folder/'assets'; assets.mkdir()
    car_mesh(assets,suite['seed'])
    car_assets = {'red': assets / 'car.dae'}
    if 'blue' in colors:
        blue_folder = assets / 'blue'
        blue_folder.mkdir()
        car_mesh(blue_folder, suite['seed'], 'blue')
        car_assets['blue'] = blue_folder / 'car.dae'
    rng=np.random.default_rng(suite['seed'])
    for name,base in [('asphalt',(110,110,110)),('ground',(85,115,95)),('facade',(155,161,168))]:
        image=np.clip(np.array(base)+rng.normal(0,7,(256,256,1)),0,255).astype(np.uint8)
        cv2.imwrite(str(assets/f'{name}.png'),image)
    sdf=E.Element('sdf',version='1.9'); world=element(sdf,'world',name='dataset')
    physics=element(world,'physics',name='physics',type='ignored')
    element(physics,'max_step_size',.004); element(physics,'real_time_factor',1)
    spherical=element(world,'spherical_coordinates')
    for k,v in dict(surface_model='EARTH_WGS84',world_frame_orientation='ENU',latitude_deg=47.397742,longitude_deg=8.545594,elevation=488,heading_deg=0).items(): element(spherical,k,v)
    for name,filename in [('Physics','physics'),('UserCommands','user-commands'),('SceneBroadcaster','scene-broadcaster'),('Imu','imu'),('AirPressure','air-pressure'),('NavSat','navsat'),('Magnetometer','magnetometer'),('Sensors','sensors')]:
        if name=='Magnetometer' and suite.get('magnetic_model')=='px4_wmm_physical': continue
        p=element(world,'plugin',filename=f'gz-sim-{filename}-system',name=f'gz::sim::systems::{name}')
        if name=='Sensors': element(p,'render_engine',suite.get('renderer','ogre'))
    if suite.get('magnetic_model') not in (None,'legacy','px4_wmm_physical'):
        raise ValueError('Unknown magnetic sensor model')
    if suite.get('magnetic_model')=='px4_wmm_physical':
        from .magnetic import world_field
        import hashlib
        field=world_field(suite['px4_root'],47.397742,8.545594)
        field['source_sha256']=hashlib.sha256(Path(field['source']).read_bytes()).hexdigest()
        field['contract']='Physical ENU -> sensor FLU -> FRD gauss -> inverse installed legacy GZBridge mapping'
        field['noise_sigma_gauss']=.0001
        field['spatial_approximation']='Uniform field evaluated at world origin for this local flight'
        write_json(folder/'magnetic_model.json',field)
        p=element(world,'plugin',filename=str(Path(plugin).parent/'libPhysicalMagnetometerSystem.so'),name='PhysicalMagnetometerSystem')
        element(p,'field_enu_tesla',' '.join(map(str,field['enu_tesla'])))
        element(p,'seed',suite['seed'])
        element(p,'topic','/world/dataset/model/dataset_uav/link/base_link/sensor/magnetometer_sensor/magnetometer')
    p=element(world,'plugin',filename=str(plugin),name='DatasetSystem')
    element(p,'scenario',int(scenario['id'])); element(p,'duration',suite['duration_s']); element(p,'speed',scenario.get('speed_m_s',3))
    if int(scenario['id']) == 6:
        element(p, 'lane_separation_m', lane_separation(scenario))
    light=element(world,'light',name='sun',type='directional')
    element(light,'pose','0 0 100 0 0 0'); element(light,'diffuse','.85 .85 .82 1'); element(light,'direction','-.3 .2 -1'); element(light,'cast_shadows','true')
    scene=element(world,'scene'); element(scene,'ambient','.5 .5 .5 1'); element(scene,'background','.7 .8 .9 1')
    for name,xyz,size,col,texture in [('ground',(0,0,-.15),(180,130,.2),'1 1 1 1','ground'),('road',(0,0,-.015),(140,65,.03),'1 1 1 1','asphalt')]:
        visual=box(world,name,xyz,size,col,True)
        pbr=element(visual.find('material'),'pbr'); metal=element(pbr,'metal'); element(metal,'albedo_map',str(assets/f'{texture}.png')); element(metal,'roughness',.9)
    for i in range(-12,13): box(world,f'line_{i}',(i*5,0,.008),(2.5,.12,.01),'.9 .9 .85 1')
    for i in range(-5,6): box(world,f'parking_{i}',(i*3,10,.009),(.1,5,.01),'.9 .9 .85 1')
    for i in (-1,1):
        box(world,f'curb{i}',(0,i*33,.15),(140,.3,.3),'.6 .6 .6 1')
        visual=box(world,f'building{i}',(i*30,45,3),(15,9,6),'.6 .6 .6 1')
        metal=element(element(visual.find('material'),'pbr'),'metal'); element(metal,'albedo_map',str(assets/'facade.png'))
        for j in range(4): box(world,f'tree{i}_{j}',(i*(40+j*7),-42,2),(2,2,4),'.18 .32 .12 1')
    points = target_positions(scenario, 0, suite['duration_s'])
    for i, (point, color) in enumerate(zip(points, colors, strict=True), 1):
        model=element(world,'model',name=f'car_{i:02d}'); element(model,'static','false'); element(model,'pose',' '.join(map(str,(*point,0,0,0))))
        body=element(model,'link',name='body'); element(body,'gravity','false'); element(body,'kinematic','true')
        inertial=element(body,'inertial'); element(inertial,'mass',1)
        inertia=element(inertial,'inertia')
        for axis in ('ixx','iyy','izz'): element(inertia,axis,1)
        visual=element(body,'visual',name='car')
        mesh=element(element(visual,'geometry'),'mesh'); element(mesh,'uri',str(car_assets[color]))
        # Use the COLLADA embedded diffuse texture. An SDF PBR override on
        # Ogre 1 makes the body disappear away from the camera centre.
    # Copy sensor link from installed model, and use the installed x500 physics.
    px4=Path(suite['px4_root']); models=px4/'Tools/simulation/gz/models'
    uav=element(world,'model',name='dataset_uav'); element(uav,'pose','0 0 .3 0 0 1.5707963267948966')
    inc=element(uav,'include',merge='true'); element(inc,'uri',str(models/'x500/model.sdf'))
    link=copy.deepcopy(E.parse(models/'mono_cam/model.sdf').getroot().find('model/link'))
    tilt=scenario['camera_tilt_deg']; element(link,'pose',f'0 0 .1 0 {math.pi/2-math.radians(tilt)} 0')
    sensor=link.find('sensor'); sensor.find('update_rate').text=str(profile['fps']); sensor.find('visualize').text='false'
    camera=sensor.find('camera'); camera.find('horizontal_fov').text=str(math.radians(suite['hfov_deg']))
    camera.find('image/width').text=str(profile['width']); camera.find('image/height').text=str(profile['height']); camera.find('clip/far').text='300'
    uav.append(link); joint=element(uav,'joint',name='camera_fixed',type='fixed'); element(joint,'parent','base_link'); element(joint,'child','camera_link')
    E.indent(sdf); E.ElementTree(sdf).write(folder/'world.sdf',encoding='utf-8',xml_declaration=True)
    write_json(folder/'calibration.json',calibration(profile,suite['hfov_deg'],tilt))
    write_json(folder/'assets_manifest.json',{'assets':[{'name':'procedural scene and low-poly car','author':'project dataset generator','source':'src/dataset_generator/scene.py','license':'CC0-1.0','attribution_required':False},{'name':'PX4 x500 and mono_cam','source':str(models),'license':'BSD-3-Clause; see installed PX4 LICENSE','author':'PX4 contributors'}], 'limitations':['Stylized original car; YOLO performance requires measurement','Wheels do not rotate','Kinematic targets, no vehicle dynamics']})
    return folder/'world.sdf'
