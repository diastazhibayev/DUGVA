"""Optional target-independent UAV-to-basemap geolocation.

Classical SIFT/RANSAC baseline motivated by Novikov et al. (2024) and
Zhang et al. (2019); not a reproduction of their learned matchers/BoW.
Only drone GPS selects the search window. Vehicle reference GPS is never input.
"""
from dataclasses import dataclass
import math
import numpy as np


@dataclass
class MapSolution:
    homography: np.ndarray
    transform: object
    crs: object
    diagnostics: dict

    def locate(self,u,v):
        from rasterio.warp import transform
        p=self.homography@np.array([u,v,1.])
        if not np.all(np.isfinite(p)) or abs(p[2])<1e-10:
            raise ValueError('Invalid map projection')
        x,y=self.transform*(p[0]/p[2]+.5,p[1]/p[2]+.5)
        lon,lat=transform(self.crs,'EPSG:4326',[x],[y])
        return dict(latitude=float(lat[0]),longitude=float(lon[0]))


class MapRegistrar:
    def __init__(self,path):
        import cv2
        import rasterio
        self.dataset=rasterio.open(path)
        if self.dataset.crs is None or self.dataset.count<3:
            self.dataset.close(); raise ValueError('Reference map requires CRS and three colour bands')
        self.sift=cv2.SIFT_create(nfeatures=6000)
        self.cache={}

    def close(self):
        self.dataset.close()

    def register(self,frame,latitude,longitude,yaw_deg=None):
        import cv2
        from rasterio.warp import transform
        from rasterio.windows import Window
        x,y=transform('EPSG:4326',self.dataset.crs,[longitude],[latitude])
        row,col=self.dataset.index(x[0],y[0])
        if not (0<=row<self.dataset.height and 0<=col<self.dataset.width):
            raise ValueError('Drone GPS outside reference map')
        # Fixed 1024-pixel reference search neighbourhood, quantised for caching.
        key=(int(row//256),int(col//256))
        if key not in self.cache:
            r,c=key[0]*256,key[1]*256
            w=Window(max(0,c-512),max(0,r-512),1024,1024).intersection(Window(0,0,self.dataset.width,self.dataset.height))
            rgb=self.dataset.read([1,2,3],window=w)
            gray=cv2.cvtColor(np.moveaxis(rgb,0,-1),cv2.COLOR_RGB2GRAY)
            kp,desc=self.sift.detectAndCompute(gray,None)
            self.cache={key:(kp,desc,self.dataset.window_transform(w))}
        reference_kp,reference_desc,affine=self.cache[key]
        h,w=frame.shape[:2]; scale=min(1.,640/w)
        gray=cv2.cvtColor(cv2.resize(frame,None,fx=scale,fy=scale),cv2.COLOR_BGR2GRAY)
        kp,desc=self.sift.detectAndCompute(gray,None)
        if desc is None or reference_desc is None:
            raise ValueError('Map registration: missing descriptors')
        pairs=cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc,reference_desc,k=2)
        matches=[a for pair in pairs if len(pair)==2 for a,b in [pair] if a.distance<.75*b.distance]
        if len(matches)<15: raise ValueError(f'Map registration: only {len(matches)} ratio matches')
        source=np.float32([kp[m.queryIdx].pt for m in matches])/scale
        target=np.float32([reference_kp[m.trainIdx].pt for m in matches])
        matrix,mask=cv2.findHomography(source,target,cv2.RANSAC,3.,maxIters=3000,confidence=.999)
        if matrix is None or mask is None: raise ValueError('Map registration: RANSAC failed')
        keep=mask.ravel().astype(bool); count=int(keep.sum()); ratio=count/len(matches)
        coverage=cv2.contourArea(cv2.convexHull(source[keep]))/(w*h) if count>=3 else 0.
        if count<15 or ratio<.4 or coverage<.03:
            raise ValueError(f'Map registration: rejected inliers={count}, ratio={ratio:.3f}, coverage={coverage:.3f}')
        corners=np.float32([[[0,0],[w,0],[w,h],[0,h]]])
        projected=cv2.perspectiveTransform(corners,matrix)[0]
        if not np.all(np.isfinite(projected)) or not cv2.isContourConvex(projected):
            raise ValueError('Map registration: invalid projected footprint')
        area=cv2.contourArea(projected)
        if not .001<area/(1024**2)<2:
            raise ValueError('Map registration: implausible footprint area')
        # Homography must preserve orientation in image/map pixel coordinates.
        if cv2.contourArea(projected,oriented=True)*cv2.contourArea(corners[0],oriented=True)<=0:
            raise ValueError('Map registration: reflected footprint')
        residual=cv2.perspectiveTransform(source[keep,None,:],matrix)[:,0,:]-target[keep]
        median=float(np.median(np.linalg.norm(residual,axis=1)))
        if median>3: raise ValueError('Map registration: reprojection residual')
        return MapSolution(matrix,affine,self.dataset.crs,dict(inliers=count,matches=len(matches),
               inlier_ratio=ratio,source_coverage=coverage,median_reprojection_px=median))


class LoFTRMapRegistrar(MapRegistrar):
    """Explicit-weight outdoor LoFTR; no download or training inside pipeline."""
    def __init__(self,path,weights):
        super().__init__(path)
        import torch
        from kornia.feature import LoFTR
        self.matcher=LoFTR(pretrained=None).eval()
        self.matcher.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True)['state_dict'])
        self.image_cache={}

    def register(self,frame,latitude,longitude,yaw_deg=None):
        import cv2
        import torch
        from rasterio.warp import transform
        from rasterio.windows import Window
        if yaw_deg is None or not math.isfinite(yaw_deg):
            raise ValueError('LoFTR map registration requires externally prepared heading')
        x,y=transform('EPSG:4326',self.dataset.crs,[longitude],[latitude])
        row,col=self.dataset.index(x[0],y[0])
        if not (0<=row<self.dataset.height and 0<=col<self.dataset.width):
            raise ValueError('Drone GPS outside reference map')
        key=(int(row//256),int(col//256))
        if key not in self.image_cache:
            r,c=key[0]*256,key[1]*256
            window=Window(max(0,c-512),max(0,r-512),1024,1024).intersection(Window(0,0,self.dataset.width,self.dataset.height))
            rgb=np.moveaxis(self.dataset.read([1,2,3],window=window),0,-1)
            gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
            tensor=torch.from_numpy(cv2.resize(gray,(512,512))).float()[None,None]/255.
            self.image_cache={key:(tensor,self.dataset.window_transform(window),gray.shape)}
        reference,affine,shape=self.image_cache[key]
        h,w=frame.shape[:2]; scale=512/math.hypot(w,h)
        a=cv2.getRotationMatrix2D((w/2,h/2),-yaw_deg,scale)
        a[:,2]+=np.array([256-w/2,256-h/2])
        query=cv2.warpAffine(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),a,(512,512))
        tensor=torch.from_numpy(query).float()[None,None]/255.
        with torch.inference_mode():
            result=self.matcher(dict(image0=tensor,image1=reference))
        keep=result['confidence'].cpu().numpy()>=.5
        source=result['keypoints0'].cpu().numpy()[keep]
        target=result['keypoints1'].cpu().numpy()[keep]
        if len(source)<15: raise ValueError(f'LoFTR: only {len(source)} confident matches')
        source=cv2.transform(source[:,None,:],cv2.invertAffineTransform(a))[:,0,:]
        valid=(source[:,0]>=0)&(source[:,0]<w)&(source[:,1]>=0)&(source[:,1]<h)
        source=source[valid].astype(np.float32); target=target[valid].astype(np.float32)
        target*=np.array([shape[1]/512,shape[0]/512],np.float32)
        if len(source)<15: raise ValueError('LoFTR: too few matches inside unpadded query')
        matrix,mask=cv2.findHomography(source,target,cv2.RANSAC,3.,maxIters=3000,confidence=.999)
        if matrix is None or mask is None: raise ValueError('LoFTR: RANSAC failed')
        inliers=mask.ravel().astype(bool); count=int(inliers.sum()); ratio=count/len(source)
        coverage=cv2.contourArea(cv2.convexHull(source[inliers]))/(w*h) if count>=3 else 0.
        if count<15 or ratio<.4 or coverage<.03:
            raise ValueError(f'LoFTR: rejected inliers={count}, ratio={ratio:.3f}, coverage={coverage:.3f}')
        corners=np.float32([[[0,0],[w,0],[w,h],[0,h]]])
        projected=cv2.perspectiveTransform(corners,matrix)[0]
        area=cv2.contourArea(projected)
        if not np.all(np.isfinite(projected)) or not cv2.isContourConvex(projected) or not .001<area/(1024**2)<2 or cv2.contourArea(projected,oriented=True)<=0:
            raise ValueError('LoFTR: invalid/reflected projected footprint')
        residual=cv2.perspectiveTransform(source[inliers,None,:],matrix)[:,0,:]-target[inliers]
        median=float(np.median(np.linalg.norm(residual,axis=1)))
        if median>3: raise ValueError('LoFTR: reprojection residual')
        return MapSolution(matrix,affine,self.dataset.crs,dict(inliers=count,matches=len(source),inlier_ratio=ratio,
                   source_coverage=coverage,median_reprojection_px=median,query_affine=a.tolist(),method='LoFTR outdoor'))
