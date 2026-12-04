import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from mocap.gvhmr_camera import pair_rotation, angular_velocity


class BackgroundCameraTests(unittest.TestCase):
    def setUp(self):
        self.k=np.array([[700.,0,320],[0,700,240],[0,0,1]])
        self.rng=np.random.default_rng(7)
        self.a=self.rng.uniform([20,20],[620,460],(240,2))

    def test_stationary(self):
        r,report=pair_rotation(self.a,self.a+self.rng.normal(0,.04,self.a.shape),self.k,(640,480))
        self.assertEqual(report['mode'],'stationary')
        np.testing.assert_array_equal(r,np.eye(3))

    def test_rotation_sign_and_scale(self):
        expected=Rotation.from_euler('xyz',[1,3,-.5],degrees=True).as_matrix()
        rays=np.c_[self.a,np.ones(len(self.a))]@np.linalg.inv(self.k).T
        q=rays@expected.T@self.k.T;b=q[:,:2]/q[:,2:]
        r,report=pair_rotation(self.a,b,self.k,(640,480))
        self.assertTrue(report['accepted'])
        self.assertLess(Rotation.from_matrix(r@expected.T).magnitude(),1e-4)

    def test_parallax(self):
        r0=Rotation.from_euler('y',3,degrees=True).as_matrix()
        xyz=np.c_[self.a,np.ones(len(self.a))]@np.linalg.inv(self.k).T*self.rng.uniform(3,12,(len(self.a),1))
        q=(xyz@r0.T+[.4,.02,.1])@self.k.T;b=q[:,:2]/q[:,2:]
        r,report=pair_rotation(self.a,b,self.k,(640,480))
        self.assertEqual(report['mode'],'parallax')
        self.assertLess(Rotation.from_matrix(r@r0.T).magnitude(),1e-3)

    def test_insufficient_evidence_is_not_static(self):
        r,report=pair_rotation(self.a[:5],self.a[:5],self.k,(640,480))
        self.assertIsNone(r)
        self.assertEqual(report['mode'],'unknown')

    def test_angvel_rows_direction_and_last_padding(self):
        r=Rotation.from_euler('y',[0,2,5],degrees=True).as_matrix()
        v=angular_velocity(r)
        expected=Rotation.from_euler('y',[2,3,3],degrees=True).as_matrix()[:,:2].reshape(3,6)
        np.testing.assert_allclose(v,expected,atol=1e-7)
        np.testing.assert_array_equal(angular_velocity(np.eye(3)[None]),[[1,0,0,0,1,0]])

    def test_receipt_rejects_replaced_motion(self):
        import tempfile,json
        from pathlib import Path
        from mocap.storage import sha256
        from mocap.gvhmr_camera import commit,validate_saved
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);motion=p/'hmr4d_results.pt';motion.write_bytes(b'original')
            np.save(p/'rotation.npy',np.eye(3)[None])
            report=dict(rotations_file='rotation.npy',rotations_sha256=sha256(p/'rotation.npy'))
            (p/'gvhmr_camera.json').write_text(json.dumps(report))
            with self.assertRaises(ValueError):validate_saved(p,report)
            commit(p,motion)
            report=json.loads((p/'gvhmr_camera.json').read_text())
            validate_saved(p,report)
            motion.write_bytes(b'replacement')
            with self.assertRaises(ValueError):validate_saved(p,report)


if __name__=='__main__':unittest.main()
