"""CPU rejection tests for automatic floor orientation; no model assets needed."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
import numpy as np
from mocap.mamma_floor import fit_plane, consensus, validate_reprojection
from mocap.mamma_gravity import angular


class FloorTests(unittest.TestCase):
    def scene(self, normal):
        h,w=192,320
        y,x=np.mgrid[:h,:w]
        k=np.array([[240.,0,w/2],[0,240.,h/2],[0,0,1.]])
        rays=np.stack((x,y,np.ones_like(x)),-1)@np.linalg.inv(k).T
        normal=np.array(normal,float);normal/=np.linalg.norm(normal)
        denominator=rays@normal
        depth=-1/np.minimum(denominator,-.01)
        confidence=1+np.random.default_rng(3).random((h,w))
        return depth,confidence,k,np.ones((3,h,w)),normal

    def test_floor_with_outliers(self):
        d,c,k,im,n=self.scene([0,-.8,-.6])
        rng=np.random.default_rng(5)
        bad=rng.random(d.shape)<.1;d[bad]*=1.5
        estimated,_=fit_plane(d,c,k,im)
        self.assertLess(float(angular(n,estimated)),.2)

    def test_wall_rejected(self):
        d,c,k,im,_=self.scene([0,0,-1])
        with self.assertRaises(ValueError):fit_plane(d,c,k,im)

    def test_masked_floor_rejected(self):
        d,c,k,im,_=self.scene([0,-.8,-.6]);im[:]=0
        with self.assertRaises(ValueError):fit_plane(d,c,k,im)

    def test_nonplanar_depth_rejected(self):
        d,c,k,im,_=self.scene([0,-.8,-.6])
        d*=np.random.default_rng(7).uniform(.6,1.4,d.shape)
        with self.assertRaises(ValueError):fit_plane(d,c,k,im)

    def test_consensus_and_bad_camera_or_time(self):
        rows=[dict(camera=c,frame=f,up=[0,0,1]) for c in ['a','b'] for f in [0,30,60]]
        consensus(rows,['a','b'],[0,30,60])
        with self.assertRaises(ValueError):consensus(rows[:-1],['a','b'],[0,30,60])
        rows[-1]['up']=[0,.5,.866]
        with self.assertRaises(ValueError):consensus(rows,['a','b'],[0,30,60])

    def test_motion_validation_rejects_bad_geometry(self):
        rng=np.random.default_rng(12)
        points=rng.uniform(-.5,.5,(30,1,24,3));points[...,2]+=4
        rotations=np.repeat(np.eye(3)[None],2,axis=0)
        translations=np.array([[0,0,0],[-1,0,0.]])
        intrinsics=np.repeat(np.array([[500,0,320],[0,500,240],[0,0,1.]])[None],2,axis=0)
        uv=[]
        for r,t,k in zip(rotations,translations,intrinsics):
            p=(points@r.T+t)@k.T;uv.append(p[...,:2]/p[...,2,None])
        uv=np.stack(uv,-2);vis=np.ones(uv.shape[:-1]);sizes=[[640,480]]*2
        validate_reprojection(points,uv,vis,rotations,translations,intrinsics,sizes)
        translations[1,1]=1
        with self.assertRaises(ValueError):
            validate_reprojection(points,uv,vis,rotations,translations,intrinsics,sizes)
        translations[:]=0
        uv[...,1,:]=uv[...,0,:]
        with self.assertRaises(ValueError):
            validate_reprojection(points,uv,vis,rotations,translations,intrinsics,sizes)


if __name__=='__main__':unittest.main()
