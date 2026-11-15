"""SO-101 simulation only. Never connects to physical motor ports."""
import argparse
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import imageio.v2 as imageio
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
NAMES = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
COLORS = {'red': (0.9, .07, .05, 1), 'yellow': (.95, .8, .04, 1),
          'blue': (.04, .18, .9, 1), 'green': (.04, .65, .12, 1)}
FPS = 20
STEP = .005


def build_scene():
    """Build a separate scene without altering the distributed robot model."""
    root = ET.parse(HERE / 'model/so101.xml').getroot()
    root.set('model', 'so101_keyboard_lab')
    root.find('compiler').set('meshdir', str(HERE / 'model/assets'))
    opt = root.find('option')
    opt.set('timestep', '.002')
    opt.set('iterations', '50')
    visual = root.find('visual')
    ET.SubElement(visual, 'global', offwidth='640', offheight='480')
    ET.SubElement(visual, 'headlight', ambient='.45 .45 .45', diffuse='.5 .5 .5')
    world = root.find('worldbody')
    ET.SubElement(world, 'light', pos='0 0 1.2', dir='0 0 -1', directional='true')
    # Work surface at z=0. Robot base remains in the original coordinate system.
    ET.SubElement(world, 'geom', name='table', type='box', pos='.15 0 -.025',
                  size='.45 .38 .025', rgba='.48 .48 .5 1', friction='1 .005 .0001')
    ET.SubElement(world, 'camera', name='top', pos='.18 0 .85',
                  xyaxes='1 0 0 0 1 0', fovy='50')
    for name, x, y in [('red', .20, -.11), ('yellow', .29, -.065),
                       ('blue', .20, .08), ('green', .29, .115)]:
        body = ET.SubElement(world, 'body', name=name, pos=f'{x} {y} .0155')
        ET.SubElement(body, 'freejoint', name=name + '_free')
        ET.SubElement(body, 'geom', name=name + '_cube', type='box', size='.015 .015 .015',
                      mass='.025', rgba=' '.join(map(str, COLORS[name])),
                      friction='1 .005 .0001', condim='4')
    # Decorative target patch; no collision and no hidden attachment of blocks.
    ET.SubElement(world, 'geom', name='target_patch', type='box',
                  pos='.28 .005 .0003', size='.025 .025 .0002', rgba='.8 .8 .8 1',
                  contype='0', conaffinity='0')
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


class Controller:
    def __init__(self, model):
        from environment_config import ENV
        self.workspace_min = np.array(ENV["cartesian_bounds"]["min"])
        self.workspace_max = np.array(ENV["cartesian_bounds"]["max"])
        self.m = model
        self.ik_data = mujoco.MjData(model)
        self.site = model.site('gripperframe').id
        self.qids = np.array([model.jnt_qposadr[model.joint(n).id] for n in NAMES])
        self.aids = np.array([model.actuator(n).id for n in NAMES])
        self.bounds = model.actuator_ctrlrange[self.aids[:5]].copy()
        self.pitch = 0.
        self.roll = 0.

    def solve(self, target, orientation, seed):
        d, m = self.ik_data, self.m
        seed = np.clip(seed, self.bounds[:, 0] + 1e-5, self.bounds[:, 1] - 1e-5)

        def residual(q):
            d.qpos[self.qids[:5]] = q
            mujoco.mj_forward(m, d)
            pos_error = d.site_xpos[self.site] - target
            current = Rotation.from_matrix(d.site_xmat[self.site].reshape(3, 3))
            rot_error = (orientation * current.inv()).as_rotvec()
            # SO-101 has 5 arm joints. Orientation is a soft preference, not
            # an assertion that all six Cartesian pose dimensions are feasible.
            return np.r_[pos_error, .015 * rot_error, .002 * (q - seed)]

        result = least_squares(residual, seed, bounds=(self.bounds[:, 0], self.bounds[:, 1]),
                               max_nfev=45, ftol=1e-5, xtol=1e-5, gtol=1e-5)
        residual(result.x)
        error = np.linalg.norm(d.site_xpos[self.site] - target)
        return result.x, float(error)

    def reset(self, data, rng=None):
        mujoco.mj_resetData(self.m, data)
        seed = np.array([0., 0., .4732, 1.17718, 1.58438])
        data.qpos[self.qids[:5]] = seed
        data.qpos[self.qids[5]] = -.17453
        mujoco.mj_forward(self.m, data)
        self.orientation0 = Rotation.from_matrix(data.site_xmat[self.site].reshape(3, 3))
        self.pitch = self.roll = 0.
        self.target = np.array([.21, .01, .16])
        q, _ = self.solve(self.target, self.orientation0, seed)
        data.qpos[self.qids[:5]] = q
        self.command = np.r_[q, -.17453]
        data.ctrl[self.aids] = self.command
        if rng is not None:
            for color in COLORS:
                adr = self.m.jnt_qposadr[self.m.joint(color + '_free').id]
                data.qpos[adr:adr+2] += rng.uniform(-.012, .012, 2)
        mujoco.mj_forward(self.m, data)
        for _ in range(150):
            mujoco.mj_step(self.m, data)
        self.error = 0.

    def move(self, delta=None, pitch=0., roll=0.):
        proposed = self.target + (np.zeros(3) if delta is None else delta)
        proposed = np.clip(proposed, self.workspace_min, self.workspace_max)
        new_pitch = np.clip(self.pitch + pitch, -.8, .8)
        new_roll = self.roll + roll
        orientation = Rotation.from_euler('z', new_roll) * self.orientation0 * Rotation.from_euler('z', new_pitch)
        q, self.error = self.solve(proposed, orientation, self.command[:5])
        if self.error > .012:
            print(f'IK target rejected ({self.error*1000:.1f} mm error); move back or change wrist angle.')
            return False
        self.target, self.pitch, self.roll = proposed, new_pitch, new_roll
        self.command[:5] = q
        return True


class Recorder:
    def __init__(self, output, task, model):
        self.output, self.task, self.model = Path(output), task, model
        self.active = False

    def start(self):
        self.output.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        self.path = self.output / ('episode_' + stamp)
        self.path.mkdir()
        self.writers = {}
        try:
            for camera in ('top', 'wrist'):
                self.writers[camera] = imageio.get_writer(str(self.path / (camera + '.mp4')),
                    fps=FPS, codec='libx264', quality=8, pixelformat='yuv420p', macro_block_size=1)
        except Exception:
            for writer in self.writers.values():
                writer.close()
            raise
        self.states, self.actions, self.times = [], [], []
        self.active = True
        self.write_meta(None, False)
        print('RECORDING:', self.path)

    def append(self, state, action, sim_time, frames):
        for camera, frame in frames.items():
            self.writers[camera].append_data(frame)
        self.states.append(state.copy())
        self.actions.append(action.copy())
        self.times.append(sim_time)

    def write_meta(self, success, complete):
        meta = dict(format='so101_keyboard_lab_raw_v1', fps=FPS,
                    task=self.task, success=success, complete=complete,
                    frames=len(self.states), joint_names=NAMES,
                    state_units='radians', action_units='radians',
                    action_semantics='absolute actuator position targets',
                    cameras=['top', 'wrist'], image_shape=[480, 640, 3],
                    simulation_only=True, mujoco_version=mujoco.__version__)
        (self.path / 'metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')

    def stop(self, success=None):
        if not self.active:
            return
        self.active = False
        for writer in self.writers.values():
            writer.close()
        np.savez_compressed(self.path / 'trajectory.npz',
            state=np.array(self.states, dtype=np.float32).reshape(-1, 6),
            action=np.array(self.actions, dtype=np.float32).reshape(-1, 6),
            timestamp=np.arange(len(self.states), dtype=np.float64)/FPS,
            sim_time=np.array(self.times))
        self.write_meta(success, True)
        print(f'SAVED {len(self.states)} frames; success={success}: {self.path}')


HELP = '''
SIMULATION ONLY / focus the MuJoCo window / use English keyboard layout
W/S: +X/-X (away from/toward robot base); A/D: +Y/-Y
R/F: up/down; Q/E: wrist roll; Z/X: wrist pitch
O: open gripper; C: close gripper (incremental)
1: top camera; 2: wrist camera; 3: orbit camera
T: start/stop recording (unlabelled); K: save as success; B: save as failure
N: reset; J: randomized reset (only when not recording)
H: help; Esc: quit (active recording saved as unlabelled)
P: pause/resume our simulation loop (do not use the viewer Run/Space controls)
Each key press moves 5 mm / 3 degrees. OS key repeat is not required.
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', default='Pick up the red block and place it on top of the blue block.')
    parser.add_argument('--output', type=Path, default=HERE / 'recordings')
    parser.add_argument('--headless-test', action='store_true')
    args = parser.parse_args()
    model = build_scene()
    data = mujoco.MjData(model)
    controller = Controller(model)
    controller.reset(data)
    if args.headless_test:
        renderer = mujoco.Renderer(model, height=480, width=640)
        for camera in ('top', 'wrist_cam'):
            renderer.update_scene(data, camera=camera)
            pixels = renderer.render()
            assert pixels.shape == (480, 640, 3)
            imageio.imwrite(str(HERE / ('test_' + camera + '.png')), pixels)
        renderer.close()
        print('Scene, physics and both camera renders passed.')
        return
    import mujoco.viewer as viewer_module
    recorder = Recorder(args.output, args.task, model)
    events = deque(maxlen=100)
    rng = np.random.default_rng()
    renderer = mujoco.Renderer(model, height=480, width=640)
    print(HELP)
    print('TASK:', args.task)
    try:
        with viewer_module.launch_passive(model, data, key_callback=events.append) as viewer:
            viewer.cam.lookat[:] = [.18, 0, .08]
            viewer.cam.distance = .75
            viewer.cam.azimuth = 140
            viewer.cam.elevation = -35
            for group in (3, 4):
                viewer.opt.geomgroup[group] = 0  # hide collision geometry visually only
            next_record = data.time
            paused = False
            while viewer.is_running():
                started = time.monotonic()
                while events:
                    key = events.popleft()
                    directions = {87: [STEP,0,0],83: [-STEP,0,0],65: [0,STEP,0],
                                  68: [0,-STEP,0],82: [0,0,STEP],70: [0,0,-STEP]}
                    if key in directions:
                        controller.move(np.array(directions[key]))
                    elif key in (81, 69):
                        controller.move(roll=np.deg2rad(3 if key == 81 else -3))
                    elif key in (90, 88):
                        controller.move(pitch=np.deg2rad(3 if key == 90 else -3))
                    elif key in (79, 67):
                        controller.command[5] = np.clip(controller.command[5] + (.12 if key == 79 else -.12), -.17453, 1.2)
                    elif key in (49, 50, 51):
                        if key == 51:
                            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                        else:
                            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                            viewer.cam.fixedcamid = model.camera('top' if key == 49 else 'wrist_cam').id
                    elif key == 84:
                        if recorder.active:
                            recorder.stop()
                        else:
                            recorder.start()
                            next_record = data.time
                    elif key in (75, 66):
                        recorder.stop(success=(key == 75))
                    elif key in (78, 74):
                        if recorder.active:
                            print('Stop/save recording before reset.')
                        else:
                            controller.reset(data, rng if key == 74 else None)
                    elif key == 72:
                        print(HELP)
                    elif key == 80:
                        paused = not paused
                        print('PAUSED' if paused else 'RUNNING')
                    elif key == 256:
                        viewer.close()
                # Record observation and the command about to be executed,
                # before stepping physics. Both cameras share the same state.
                if not viewer.is_running():
                    break
                if paused:
                    viewer.sync()
                    time.sleep(.02)
                    continue
                # launch_passive does not advance physics automatically.
                # Keep our own loop at 50 Hz; T records at 20 Hz simulation time.
                with viewer.lock():
                    data.ctrl[controller.aids] = controller.command
                    if recorder.active and data.time + 1e-8 >= next_record:
                        frames = {}
                        for camera, model_name in [('top', 'top'), ('wrist', 'wrist_cam')]:
                            renderer.update_scene(data, camera=model_name)
                            frames[camera] = renderer.render().copy()
                        recorder.append(data.qpos[controller.qids], controller.command, data.time, frames)
                        next_record += 1/FPS
                    for _ in range(10):
                        mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(max(0, .02 - (time.monotonic() - started)))
    finally:
        recorder.stop()
        renderer.close()


if __name__ == '__main__':
    main()
