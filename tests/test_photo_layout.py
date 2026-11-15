import sys, unittest
from pathlib import Path
import numpy as np
import mujoco
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab import Controller
from photo_layout import build_photo_scene, reset_photo, BLOCK_SIZES, sample_layout

class PhotoLayoutTests(unittest.TestCase):
 def test_random_blocks_separated_and_bounds(self):
  rng=np.random.default_rng(7)
  observed=[]
  for _ in range(200):
   layout=sample_layout(rng)
   observed.append(layout['red'][:2])
   for name,p in layout.items():
    self.assertTrue(.135<=p[0]<=.29)
    self.assertTrue(-.12<=p[1]<=.12)
   for i,a in enumerate(layout):
    for b in list(layout)[i+1:]:
     ra=np.linalg.norm(BLOCK_SIZES[a][:2])/2
     rb=np.linalg.norm(BLOCK_SIZES[b][:2])/2
     self.assertGreaterEqual(np.linalg.norm(np.array(layout[a][:2])-layout[b][:2]),ra+rb+.01)
  self.assertGreater(np.std(observed,axis=0).min(),.02)
 def test_reset_camera_black_materials_and_task(self):
  model=build_photo_scene(); data=mujoco.MjData(model); ctl=Controller(model)
  first=reset_photo(ctl,data,np.random.default_rng(3))
  self.assertEqual(set(first),set(BLOCK_SIZES))
  for cam in ['top','wrist_cam']: self.assertGreaterEqual(model.camera(cam).id,0)
  for name in BLOCK_SIZES:
   g=model.geom(name+'_cube').id
   self.assertTrue(np.allclose(model.geom_size[g],np.array(BLOCK_SIZES[name])/2))
  black=model.material('base_so101_v2_material').rgba
  self.assertLess(black[:3].max(),.2)
  self.assertTrue(np.isfinite(data.qpos).all())
  old=data.qpos.copy()
  reset_photo(ctl,data,np.random.default_rng(4))
  self.assertFalse(np.allclose(old[6:],data.qpos[6:]))

if __name__=='__main__': unittest.main()
