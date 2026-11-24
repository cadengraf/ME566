"""Validate dense depth against known geometry and ensure holes stay open."""
import unittest
import numpy as np
from homeworks.homework_5.utils.reconstruction import Reconstruction3D
from homeworks.homework_5.utils.dense_reconstruction import DenseReconstruction


class DenseTests(unittest.TestCase):
    def test_known_plane_depth(self):
        K=np.array([[600.,0,160],[0,600,120],[0,0,1]])
        model=DenseReconstruction(Reconstruction3D(K,np.zeros(5)))
        left=np.random.default_rng(566).integers(0,256,(240,320,3),dtype=np.uint8)
        # f*baseline/depth = 600*0.1/5 = 12 pixels.
        right=np.zeros_like(left);right[:,:-12]=left[:,12:]
        mask=np.full(left.shape[:2],255,np.uint8)
        result=model.stereo_depth(left,right,mask,mask,np.eye(3),[-.1,0,0])
        z=result['xyz'][:,:,2][result['valid']]
        self.assertGreater(len(z),10000)
        self.assertAlmostEqual(float(np.median(z)),5.,delta=.03)
        self.assertLess(float(np.median(result['cycle_error'][result['valid']])),.25)

    def test_no_triangles_bridge_holes_or_depth_edges(self):
        y,x=np.indices((8,8))
        xyz=np.stack([x*.01,y*.01,np.ones_like(x)],axis=-1).astype(float)
        xyz[:,4:,2]=2.
        valid=np.ones((8,8),bool);valid[3,:]=False
        vertices,faces,pixels=DenseReconstruction.mesh_from_depth(xyz,valid,step=1)
        self.assertGreater(len(faces),0)
        self.assertTrue((np.ptp(vertices[faces,2],axis=1)<.03).all())
        self.assertFalse(((pixels[faces,0].min(axis=1)<3)&(pixels[faces,0].max(axis=1)>3)).any())

    def test_zero_baseline_rejected(self):
        model=DenseReconstruction(Reconstruction3D(np.eye(3)))
        image=np.zeros((40,40,3),np.uint8);mask=np.ones((40,40),np.uint8)*255
        with self.assertRaises(ValueError):
            model.stereo_depth(image,image,mask,mask,np.eye(3),np.zeros(3))


if __name__=='__main__':unittest.main()
