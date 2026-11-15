"""Photo-inspired tabletop: black arm at right, random colored blocks at left.

Dimensions are approximations, not a measured digital twin. Physics uses the
original SO-101 collision model. Nothing connects to real robot hardware.
"""
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from lab import HERE, COLORS, Recorder

# Full dimensions (length, width, height), meters. Edit to match measured blocks.
from environment_config import ENV
BLOCK_SIZES = ENV['block_sizes']
WRIST_CAMERA_RIGHT_OFFSET_M = ENV['wrist_camera_right_offset']


def sample_layout(rng):
    """Independent color positions/yaw with conservative no-overlap margins."""
    layout = {}
    for name in rng.permutation(list(BLOCK_SIZES)):
        radius = np.linalg.norm(BLOCK_SIZES[name][:2])/2
        for _ in range(1000):
            pos = rng.uniform([.135,-.12],[.29,.12])
            if all(np.linalg.norm(pos-np.array(other[:2])) >= radius +
                   np.linalg.norm(BLOCK_SIZES[key][:2])/2 + .01
                   for key, other in layout.items()):
                layout[name] = [float(pos[0]),float(pos[1]),float(rng.uniform(-np.pi,np.pi))]
                break
        else:
            raise RuntimeError('Could not find separated block positions; enlarge the sampling area.')
    return layout


def _photo_xml():
    root = ET.parse(HERE/'model/so101.xml').getroot()
    root.set('model','so101_photo_pick')
    root.find('compiler').set('meshdir',str(HERE/'model/assets'))
    root.find('option').set('timestep','.002')
    root.find('option').set('iterations','50')
    for material in root.find('asset').findall('material'):
        original=np.fromstring(material.get('rgba','0 0 0 1'),sep=' ')
        if original[0] > .8 and original[1] > .5:
            material.set('rgba','.07 .075 .08 1')
    visual=root.find('visual')
    ET.SubElement(visual,'global',offwidth='640',offheight='480')
    ET.SubElement(visual,'headlight',ambient='.32 .32 .32',diffuse='.5 .5 .5',specular='.05 .05 .05')
    asset=root.find('asset')
    # Procedural wood; white mats are distinct non-overlapping table surfaces.
    ET.SubElement(asset,'texture',name='wood',type='2d',builtin='checker',
                  rgb1='.53 .36 .22',rgb2='.57 .40 .25',width='256',height='256')
    ET.SubElement(asset,'material',name='woodmat',texture='wood',texrepeat='24 2',reflectance='0')
    world=root.find('worldbody')
    mount=world.find(".//body[@name='camera_mount']")
    for element in list(mount):
        if element.tag=='camera' or element.get('name') in {
            'wrist_camera_pcb','wrist_camera_lens','camera_box1','camera_box2'}:
            pos=np.fromstring(element.get('pos','0 0 0'),sep=' ')
            pos[0]+=WRIST_CAMERA_RIGHT_OFFSET_M
            element.set('pos',' '.join(map(str,pos)))
    # After moving to the side, keep the grasping area near the image centre.
    # A fixed transform (not a world-target tracking camera) follows the wrist.
    wrist_camera=mount.find("camera[@name='wrist_cam']")
    camera_pos=np.fromstring(wrist_camera.get('pos'),sep=' ')
    forward=np.array([.012,-.000218,-.110])-camera_pos
    forward/=np.linalg.norm(forward)
    right=np.cross(forward,np.array([0.,1.,0.]));right/=np.linalg.norm(right)
    up=np.cross(right,forward)
    wrist_camera.attrib.pop('quat',None)
    wrist_camera.set('xyaxes',' '.join(map(str,np.r_[right,up])))
    ET.SubElement(world,'light',pos='.1 -.1 1.2',dir='0 0 -1',diffuse='.55 .55 .55',castshadow='false')
    board=ENV['board']
    x_center=board['near_x']+board['forward_length']/2
    y_min=board['right_edge_y']; y_max=y_min+board['lateral_width']
    ET.SubElement(world,'geom',name='wood_table',type='box',
        pos=f"{x_center} {(y_min+y_max)/2} -.035",
        size=f"{board['forward_length']/2+.05} {board['lateral_width']/2+.05} .025",
        material='woodmat',friction='1 .005 .0001')
    # Board top is z=0. Split at the measured divider, without a physical gap.
    for index,(lo,hi) in enumerate([(y_min,board['divider_y']),(board['divider_y'],y_max)]):
        ET.SubElement(world,'geom',name=f'white_board_{index}',type='box',
            pos=f"{x_center} {(lo+hi)/2} {-board['thickness']/2}",
            size=f"{board['forward_length']/2} {(hi-lo)/2} {board['thickness']/2}",
            rgba='.88 .88 .86 1',friction='1 .005 .0001')
    ET.SubElement(world,'geom',name='divider_line',type='box',
        pos=f"{x_center} {board['divider_y']} .0001",
        size=f"{board['forward_length']/2} .001 .0001",
        rgba='.12 .12 .12 1',contype='0',conaffinity='0')
    # A small mount behind the arm, out of the manipulation workspace.
    ET.SubElement(world,'geom',name='arm_mount',type='box',pos='-.038 0 -.005',
                  size='.035 .048 .005',rgba='.055 .055 .06 1',contype='0',conaffinity='0')
    # Global camera orientation makes +X point left on the displayed worktop.
    ET.SubElement(world,'camera',name='top',pos='.15 0 .77',xyaxes='-1 0 0 0 -1 0',fovy='48')
    initial={'red':(.18,-.09),'yellow':(.26,-.08),'blue':(.18,.07),'green':(.26,.09)}
    for name,size in BLOCK_SIZES.items():
        x,y=initial[name]
        body=ET.SubElement(world,'body',name=name,pos=f'{x} {y} {size[2]/2+.0005}')
        ET.SubElement(body,'freejoint',name=name+'_free')
        ET.SubElement(body,'geom',name=name+'_cube',type='box',
            size=' '.join(str(v/2) for v in size),rgba=' '.join(map(str,COLORS[name])),
            mass='.025',friction='1 .005 .0001',condim='4')
    return root


def build_photo_scene():
    return mujoco.MjModel.from_xml_string(ET.tostring(_photo_xml(),encoding='unicode'))


def reset_photo(controller,data,rng):
    controller.reset(data)
    model=controller.m
    # Park toward the near-right edge, keeping the overhead view of the
    # randomized pickup region clear before a demonstration starts.
    target=np.array([.08,-.20,.18])
    roll=-1.0
    q,error=controller.solve(target,Rotation.from_euler('z',roll)*controller.orientation0,
                             controller.command[:5])
    if error > .008:
        raise RuntimeError(f'Photo-scene parking pose IK failed: {error:.4f} m')
    controller.target=target
    controller.roll=roll
    controller.command[:5]=q
    data.qpos[controller.qids[:5]]=q
    data.ctrl[controller.aids]=controller.command
    layout=sample_layout(rng)
    for name,(x,y,yaw) in layout.items():
        joint=model.joint(name+'_free').id
        adr=model.jnt_qposadr[joint]
        vel=model.jnt_dofadr[joint]
        data.qpos[adr:adr+3]=[x,y,BLOCK_SIZES[name][2]/2+.0005]
        data.qpos[adr+3:adr+7]=[np.cos(yaw/2),0,0,np.sin(yaw/2)]
        data.qvel[vel:vel+6]=0
    mujoco.mj_forward(model,data)
    for _ in range(100):
        mujoco.mj_step(model,data)
    return layout


def describe_layout(model,data):
    objects={}
    for name,size in BLOCK_SIZES.items():
        body=model.body(name).id
        objects[name]={'position_m':data.xpos[body].tolist(),
                      'quaternion_wxyz':data.xquat[body].tolist(),'size_m':size}
    return objects


class PhotoRecorder(Recorder):
    """Preserve target and randomized arrangement separately from observations."""
    def set_trial(self,color,data,seed):
        if self.active:
            raise RuntimeError('Cannot change target/layout during recording.')
        self.task=f'Pick up the {color} block.'
        self.trial={'layout':'photo_pick_v1','target_color':color,
                    'session_seed':seed,'objects_at_record_start':describe_layout(self.model,data),
                    'success_label_source':'human_K_or_B',
                    'geometry_note':'Approximate from photo; adjust BLOCK_SIZES to measured values.'}

    def write_meta(self,success,complete):
        super().write_meta(success,complete)
        path=self.path/'metadata.json'
        meta=json.loads(path.read_text())
        meta.update(self.trial)
        path.write_text(json.dumps(meta,indent=2),encoding='utf-8')
