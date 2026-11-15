"""One fixed color reference at left, four graspable randomized blocks at right."""
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from environment_config import ENV
from lab import COLORS, Recorder
from photo_layout import _photo_xml, BLOCK_SIZES, describe_layout

MATCH_TASK='Pick up the block on the right that matches the reference block on the left.'
HOME_JOINTS_DEG=[40.,-91.,94.,14.,0.]


def build_reference_scene():
    root=_photo_xml()
    root.set('model','so101_color_reference_pick')
    world=root.find('worldbody')
    world.find("body[@name='base']").set('pos',' '.join(map(str,ENV['robot_base_position'])))
    mount_pos=np.array(ENV['robot_base_position'])+[-.038,0.,-.005]
    world.find("geom[@name='arm_mount']").set('pos',' '.join(map(str,mount_pos)))
    camera=world.find("camera[@name='top']")
    camera.set('pos',' '.join(map(str,ENV['top_camera_position'])))
    # +X goes up in the image, +Y goes left: reference left, pickup region right.
    camera.set('xyaxes','0 -1 0 1 0 0')
    camera.set('fovy','48')
    for name,(x,y) in zip(BLOCK_SIZES,[(.15,-.13),(.23,-.13),(.15,-.045),(.23,-.045)]):
        world.find(f"body[@name='{name}']").set('pos',f'{x} {y} .008')
    reference=ET.SubElement(world,'body',name='reference',pos=' '.join(map(str,ENV['reference_position'])))
    ET.SubElement(reference,'geom',name='reference_geom',type='box',size='.013 .020 .0075',
                  rgba=' '.join(map(str,COLORS['green'])),contype='0',conaffinity='0')
    return mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))


def set_reference(model,color):
    if color not in COLORS:
        raise ValueError(color)
    model.geom('reference_geom').rgba[:]=COLORS[color]


def check_pick_pose(controller,x,y):
    """Check approach and grasp-height TCP IK; this is not a grasp-success oracle."""
    seed=np.array([0.,0.,.4732,1.17718,1.58438])
    orientation=getattr(controller,'pick_orientation',controller.orientation0)
    q,approach_error=controller.solve(np.array([x,y,.10]),orientation,seed)
    q,grasp_error=controller.solve(np.array([x,y,.012]),orientation,q)
    return max(approach_error,grasp_error) < .004, (approach_error,grasp_error)


def randomize_right(controller,data,rng):
    """Keep the arm and left reference unchanged; reset only 4 free blocks."""
    layout={}
    for name in rng.permutation(list(BLOCK_SIZES)):
        radius=np.linalg.norm(BLOCK_SIZES[name][:2])/2
        for _ in range(1500):
            pos=rng.uniform(ENV['pickup_center_bounds']['min'],ENV['pickup_center_bounds']['max'])
            if any(np.linalg.norm(pos-np.array(p[:2])) < radius+
                   np.linalg.norm(BLOCK_SIZES[other][:2])/2+.015 for other,p in layout.items()):
                continue
            ok,errors=check_pick_pose(controller,*pos)
            if ok:
                layout[str(name)]=[float(pos[0]),float(pos[1]),float(rng.uniform(-.25,.25))]
                break
        else:
            raise RuntimeError('No separated reachable arrangement found. Press reset to retry.')
    model=controller.m
    for name,(x,y,yaw) in layout.items():
        jid=model.joint(name+'_free').id
        adr=model.jnt_qposadr[jid]; vel=model.jnt_dofadr[jid]
        data.qpos[adr:adr+3]=[x,y,BLOCK_SIZES[name][2]/2+.0005]
        data.qpos[adr+3:adr+7]=[np.cos(yaw/2),0,0,np.sin(yaw/2)]
        data.qvel[vel:vel+6]=0
        data.qacc_warmstart[vel:vel+6]=0
    mujoco.mj_forward(model,data)
    return layout


def reset_reference(controller,data,rng):
    controller.reset(data)
    controller.pick_orientation=controller.orientation0
    q=np.deg2rad(HOME_JOINTS_DEG)
    controller.roll=controller.pitch=0.
    controller.command[:5]=q
    controller.command[5]=-.17453
    data.qpos[controller.qids[:5]]=q
    data.qvel[controller.qids]=0
    data.ctrl[controller.aids]=controller.command
    arrangement=randomize_right(controller,data,rng)
    for _ in range(100):
        mujoco.mj_step(controller.m,data)
    controller.target=data.site_xpos[controller.site].copy()
    controller.orientation0=Rotation.from_matrix(data.site_xmat[controller.site].reshape(3,3))
    return arrangement


class ReferenceRecorder(Recorder):
    def set_trial(self,color,data,seed):
        if self.active:
            raise RuntimeError('Cannot change target during recording.')
        self.task=MATCH_TASK
        self.trial={'layout':'color_reference_pick_v2','target_color':color,
            'reference_color':color,'reference_position_m':data.xpos[self.model.body('reference').id].tolist(),
            'environment_config':ENV,
            'session_seed':seed,'objects_at_record_start':describe_layout(self.model,data),
            'success_label_source':'human_K_or_B','pickup_region':'right of reference',
            'placement_check':'TCP approach z=.10m and grasp z=.012m IK error <.004m; no collision/grasp guarantee'}

    def write_meta(self,success,complete):
        super().write_meta(success,complete)
        path=self.path/'metadata.json'; meta=json.loads(path.read_text()); meta.update(self.trial)
        path.write_text(json.dumps(meta,indent=2),encoding='utf-8')
