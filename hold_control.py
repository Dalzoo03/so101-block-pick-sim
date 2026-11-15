"""Hold-to-move keyboard controller. Run with python, NOT mjpython.

Place next to lab.py. Uses GLFW's local window key state, no global keyboard
hooks or macOS Accessibility permission. All control is simulation-only.
"""
import argparse
import time

import glfw
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from lab import Controller, Recorder, build_scene, HERE, FPS

DT = .01
SPEED = .075  # m/s in simulation time; 1.67x the previous keyboard speed
TURN = .55  # rad/s
JOINT_SPEED = .8  # rad/s before Shift scaling


def joint_motion(keys,dt=DT):
    """Six independent joint velocities in motor order, from held key pairs."""
    pairs=[(65,68),(87,83),(82,70),(81,69),(90,88),(79,67)]
    scale=.25 if 340 in keys or 344 in keys else 1.
    return np.array([int(a in keys)-int(b in keys) for a,b in pairs])*JOINT_SPEED*dt*scale


def switch_to_cartesian(controller,data):
    """Anchor IK to the actual pose when leaving direct joint mode."""
    position=data.site_xpos[controller.site].copy()
    if np.any(position < controller.workspace_min) or np.any(position > controller.workspace_max):
        print('Current pose is outside the XYZ workspace; remain in joint mode and reposition first.')
        return False
    limits=controller.m.actuator_ctrlrange[controller.aids]
    controller.command=np.clip(data.qpos[controller.qids].copy(),limits[:,0],limits[:,1])
    controller.target=position
    controller.orientation0=Rotation.from_matrix(data.site_xmat[controller.site].reshape(3,3))
    controller.pitch=controller.roll=0.
    return True


def buttons(width):
    gap=8
    bw=(width-24-4*gap)/5
    return [(name,(12+i*(bw+gap),12,bw,56))
            for i,name in enumerate(['red','yellow','blue','green','random'])]


def button_at(x,y,width,height):
    """Hit test in framebuffer coordinates, origin at bottom left."""
    for name,(left,bottom,bw,bh) in buttons(width):
        if left <= x < left+bw and bottom <= y < bottom+bh:
            return name
    return None


def draw_buttons(width,target_color,locked,context):
    from lab import COLORS
    for name,(x,y,bw,bh) in buttons(width):
        rgba=COLORS.get(name,(.25,.29,.34,1))
        if locked:
            rgba=tuple(v*.45 for v in rgba[:3])+(1,)
        if name == target_color:
            mujoco.mjr_rectangle(mujoco.MjrRect(int(x-3),int(y-3),int(bw+6),int(bh+6)),1,1,1,1)
        label=name.upper()+(' *' if name == target_color else '')
        text=(.05,.05,.05) if name == 'yellow' else (1,1,1)
        mujoco.mjr_label(mujoco.MjrRect(int(x),int(y),int(bw),int(bh)),
            mujoco.mjtFont.mjFONT_NORMAL,label,*rgba,*text,context)


def motion(keys, dt=DT):
    """Compute continuous movement from local window key state."""
    axis = np.array([int(87 in keys)-int(83 in keys),
                     int(65 in keys)-int(68 in keys),
                     int(82 in keys)-int(70 in keys)], dtype=float)
    norm = np.linalg.norm(axis)
    if norm > 1:
        axis /= norm  # diagonal movement is not faster
    slow = .25 if 340 in keys or 344 in keys else 1.
    return (axis*SPEED*dt*slow,
            (int(90 in keys)-int(88 in keys))*TURN*dt*slow,
            (int(81 in keys)-int(69 in keys))*TURN*dt*slow,
            (int(79 in keys)-int(67 in keys))*.9*dt*slow)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', default='Pick up the red block and place it on top of the blue block.')
    parser.add_argument('--output', type=str, default=str(HERE / 'recordings'))
    parser.add_argument('--layout', choices=['basic','photo','reference'], default='reference')
    parser.add_argument('--target-color', choices=['red','yellow','blue','green'], default='green')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--control',choices=['joint','cartesian'],default='joint')
    args = parser.parse_args()
    photo = args.layout == 'photo'
    reference = args.layout == 'reference'
    if photo:
        from photo_layout import build_photo_scene, reset_photo, PhotoRecorder
    if reference:
        from reference_layout import build_reference_scene, reset_reference, randomize_right, set_reference, ReferenceRecorder, MATCH_TASK
    target_color = args.target_color
    # GLFW/AppKit must be created on the main thread: use ordinary python.
    if not glfw.init():
        raise SystemExit('GLFW initialization failed. On macOS use: python hold_control.py')
    window = glfw.create_window(1100, 780, 'SO101 | Hold keys to move | Simulation only', None, None)
    if window is None:
        glfw.terminate()
        raise SystemExit('Could not create OpenGL window.')
    renderer = context = scene = recorder = None
    try:
        glfw.make_context_current(window)
        glfw.swap_interval(1)
        model = build_reference_scene() if reference else build_photo_scene() if photo else build_scene()
        data = mujoco.MjData(model)
        controller = Controller(model)
        rng = np.random.default_rng(args.seed)
        if reference:
            reset_reference(controller,data,rng)
            set_reference(model,target_color)
        elif photo:
            reset_photo(controller,data,rng)
        else:
            controller.reset(data)
        option = mujoco.MjvOption()
        option.geomgroup[3:5] = 0
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [.18, 0, .08]
        camera.distance, camera.azimuth, camera.elevation = .75, 40 if photo else 140, -55 if photo else -35
        if photo or reference:
            camera.type=mujoco.mjtCamera.mjCAMERA_FIXED
            camera.fixedcamid=model.camera('top').id
        scene = mujoco.MjvScene(model, maxgeom=2000)
        context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        renderer = mujoco.Renderer(model, height=480, width=640)
        recorder = (ReferenceRecorder if reference else PhotoRecorder if photo else Recorder)(args.output, args.task, model)
        if photo or reference:
            recorder.task=MATCH_TASK if reference else f'Pick up the {target_color} block.'
        glfw.make_context_current(window)

        def scroll(_window, _x, y):
            if camera.type == mujoco.mjtCamera.mjCAMERA_FREE:
                camera.distance = np.clip(camera.distance * np.exp(-.08*y), .15, 2.)

        glfw.set_scroll_callback(window, scroll)
        last_mouse = glfw.get_cursor_pos(window)
        previous = set()
        mouse_was_down = False
        paused = False
        control_mode=args.control
        next_record = data.time
        steps = round(DT/model.opt.timestep)
        monitored = [87,83,65,68,82,70,81,69,90,88,79,67,340,344,
                     49,50,51,84,75,66,78,74,80,86,77,256]
        print('Hold W/S A/D R/F to move; Q/E rotate; Z/X tilt; O/C open/close.')
        print('Hold Shift for 1/4 speed. Release stops target motion.')
        print('1 top | 2 wrist | 3 orbit (left drag, scroll zoom)')
        print('T record | K save success | B save failure | N/J reset | P pause | Esc quit')
        print('TASK:', recorder.task)
        print('CONTROL:',control_mode,'| M toggles joint / Cartesian')
        print('JOINT: A/D shoulder pan; W/S shoulder lift; R/F elbow; Q/E wrist flex; Z/X wrist roll; O/C gripper')
        if photo or reference:
            print('PHOTO LAYOUT: V changes target color; N/J randomizes all block positions and yaw.')
        while not glfw.window_should_close(window):
            started = time.monotonic()
            glfw.poll_events()
            focused = bool(glfw.get_window_attrib(window, glfw.FOCUSED))
            keys = {k for k in monitored if glfw.get_key(window, k) == glfw.PRESS} if focused else set()
            pressed = keys - previous
            previous = keys
            mx,my=glfw.get_cursor_pos(window)
            ww,wh=glfw.get_window_size(window)
            fw,fh=glfw.get_framebuffer_size(window)
            mouse_down=focused and glfw.get_mouse_button(window,glfw.MOUSE_BUTTON_LEFT)==glfw.PRESS
            ui_action=None
            if reference and mouse_down and not mouse_was_down and ww>0 and wh>0:
                ui_action=button_at(mx*fw/ww,(wh-my)*fh/wh,fw,fh)
            mouse_was_down=mouse_down
            if reference and ui_action in ['red','yellow','blue','green']:
                if recorder.active:
                    print('Stop/save recording before changing reference color.')
                else:
                    target_color=ui_action
                    set_reference(model,target_color)
                    recorder.task=MATCH_TASK
                    print('REFERENCE / TASK:',recorder.task)
            if 256 in pressed:
                break
            if 80 in pressed:
                paused = not paused
            if 77 in pressed:
                if control_mode=='joint':
                    if switch_to_cartesian(controller,data):
                        control_mode='cartesian'
                else:
                    controller.command=np.clip(data.qpos[controller.qids],
                        model.actuator_ctrlrange[controller.aids,0],model.actuator_ctrlrange[controller.aids,1])
                    control_mode='joint'
                print('CONTROL:',control_mode)
            for key in pressed & {49,50,51}:
                camera.type = (mujoco.mjtCamera.mjCAMERA_FREE if key == 51
                               else mujoco.mjtCamera.mjCAMERA_FIXED)
                if key != 51:
                    camera.fixedcamid = model.camera('top' if key == 49 else 'wrist_cam').id
            if 84 in pressed:
                if recorder.active:
                    recorder.stop()
                else:
                    if photo or reference:
                        recorder.set_trial(target_color,data,args.seed)
                    recorder.start()
                    next_record = data.time
            if 75 in pressed or 66 in pressed:
                recorder.stop(success=75 in pressed)
            if pressed & {78,74} or ui_action == 'random':
                if recorder.active:
                    print('Save/stop recording before resetting.')
                else:
                    if reference:
                        if 78 in pressed:
                            reset_reference(controller,data,rng)
                        else:
                            randomize_right(controller,data,rng)
                    elif photo:
                        reset_photo(controller,data,rng)
                    else:
                        controller.reset(data, rng if 74 in pressed else None)
            if (photo or reference) and 86 in pressed:
                if recorder.active:
                    print('Save/stop recording before changing target color.')
                else:
                    colors=['red','yellow','blue','green']
                    target_color=colors[(colors.index(target_color)+1)%4]
                    if reference:
                        set_reference(model,target_color)
                    recorder.task=MATCH_TASK if reference else f'Pick up the {target_color} block.'
                    print('TASK:',recorder.task)

            # Freeze physics when window loses focus: no stale held keys or
            # unattended recordings while the user switches to another app.
            if not paused and focused:
                if control_mode=='joint':
                    limits=model.actuator_ctrlrange[controller.aids]
                    controller.command=np.clip(controller.command+joint_motion(keys),limits[:,0],limits[:,1])
                else:
                    delta, pitch, roll, grip = motion(keys)
                    if np.any(delta) or pitch or roll:
                        controller.move(delta, pitch=pitch, roll=roll)
                    controller.command[5] = np.clip(controller.command[5]+grip, -.17453, 1.2)
                data.ctrl[controller.aids] = controller.command
                if recorder.active and data.time+1e-8 >= next_record:
                    frames = {}
                    for name, sim_name in [('top','top'),('wrist','wrist_cam')]:
                        renderer.update_scene(data, camera=sim_name)
                        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                        frames[name] = renderer.render().copy()
                    recorder.append(data.qpos[controller.qids], controller.command, data.time, frames)
                    next_record += 1/FPS
                for _ in range(steps):
                    mujoco.mj_step(model, data)

            glfw.make_context_current(window)
            mouse = glfw.get_cursor_pos(window)
            if focused and camera.type == mujoco.mjtCamera.mjCAMERA_FREE:
                if mouse_down and (not reference or (wh-my)*fh/max(wh,1)>84):
                    camera.azimuth -= .3*(mouse[0]-last_mouse[0])
                    camera.elevation = np.clip(camera.elevation-.3*(mouse[1]-last_mouse[1]), -89, 0)
            last_mouse = mouse
            width, height = glfw.get_framebuffer_size(window)
            if width > 0 and height > 0:
                toolbar=84 if reference else 0
                viewport = mujoco.MjrRect(0,toolbar,width,max(1,height-toolbar))
                mujoco.mjv_updateScene(model,data,option,None,camera,mujoco.mjtCatBit.mjCAT_ALL,scene)
                scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                mujoco.mjr_render(viewport,scene,context)
                status = ('PAUSED' if paused else 'RUNNING') if focused else 'UNFOCUSED / PAUSED'
                if recorder.active:
                    status += f' | REC {len(recorder.states)} frames'
                if photo or reference:
                    status += f' | PICK: {target_color.upper()} | V: next color'
                controls=('JOINT: A/D base | W/S shoulder | R/F elbow | Q/E wrist flex | Z/X wrist roll | O/C gripper\n'
                          if control_mode=='joint' else 'XYZ: W/S A/D R/F move | Q/E Z/X wrist | O/C gripper\n')
                mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    viewport, controls+'M: joint / XYZ | '+
                    'Shift: slow | 1/2/3: camera | T: record | K/B: save success/failure\n'
                    'N/J: reset | P: pause | Esc: quit\n'+status, '', context)
                if reference:
                    draw_buttons(width,target_color,recorder.active,context)
                glfw.swap_buffers(window)
            time.sleep(max(0, DT-(time.monotonic()-started)))
    finally:
        if recorder is not None:
            recorder.stop()
        if renderer is not None:
            renderer.close()
        glfw.make_context_current(window)
        if context is not None:
            context.free()
        glfw.destroy_window(window)
        glfw.terminate()


if __name__ == '__main__':
    main()
