import sys,unittest
from pathlib import Path
import numpy as np,mujoco
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reference_layout import build_reference_scene,reset_reference,set_reference,ReferenceRecorder
from lab import Controller,COLORS
from hold_control import SPEED,button_at
class ReferenceTests(unittest.TestCase):
 def test_layout_and_colors(self):
  m=build_reference_scene();d=mujoco.MjData(m);c=Controller(m);rng=np.random.default_rng(8)
  for _ in range(4):
   arrangement=reset_reference(c,d,rng)
   self.assertEqual(len(arrangement),4)
   for name in arrangement:
    self.assertLess(d.xpos[m.body(name).id][1],-.005)
   self.assertGreater(d.xpos[m.body('reference').id][1],.1)
  for color in COLORS:
   before=d.qpos.copy();set_reference(m,color)
   self.assertTrue(np.allclose(m.geom('reference_geom').rgba,COLORS[color]))
   self.assertTrue(np.allclose(before,d.qpos))
 def test_speed_and_buttons(self):
  self.assertGreater(SPEED,.045)
  self.assertEqual(button_at(20,25,1100,780),'red')
  self.assertIsNone(button_at(100,250,1100,780))
if __name__=='__main__':unittest.main()
