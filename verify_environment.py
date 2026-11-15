import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np,mujoco
from PIL import Image
from lab import Controller
from reference_layout import build_reference_scene,reset_reference,randomize_right,set_reference
from environment_config import ENV
m=build_reference_scene(); d=mujoco.MjData(m); c=Controller(m)
for seed in range(8):
 layout=reset_reference(c,d,np.random.default_rng(seed))
 for name,p in layout.items():
  assert np.all(np.array(p[:2])>=ENV['pickup_center_bounds']['min'])
  assert np.all(np.array(p[:2])<=ENV['pickup_center_bounds']['max'])
 q=d.qpos[c.qids].copy(); ref=m.geom('reference_geom').rgba.copy()
 randomize_right(c,d,np.random.default_rng(seed+100))
 assert np.allclose(q,d.qpos[c.qids]);assert np.array_equal(ref,m.geom('reference_geom').rgba)
 for _ in range(250):mujoco.mj_step(m,d)
 assert np.isfinite(d.qpos).all()
a,b=m.geom('white_board_0'),m.geom('white_board_1')
assert np.isclose(2*a.size[0],.54)
assert np.isclose(2*(a.size[1]+b.size[1]),.78)
assert np.isclose(a.pos[1]+a.size[1],0)
assert np.isclose(b.pos[1]-b.size[1],0)
reset_reference(c,d,np.random.default_rng(12))
with mujoco.Renderer(m,height=480,width=640) as r:
 for cam in ['top','wrist_cam']:
  r.update_scene(d,camera=cam);r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=False
  pixels=r.render();assert pixels.std()>2
  Image.fromarray(pixels).save(str(Path(__file__).with_name('test_'+cam+'.png')))
print('PASS: board size/divider, 8 reachable resets, random keeps arm/reference, finite physics, both camera renders')
