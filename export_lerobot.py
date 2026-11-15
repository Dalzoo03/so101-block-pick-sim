"""Run in a separate LeRobot training environment, not the lightweight Mac venv."""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np


def validate_episode(path):
    meta = json.loads((path / 'metadata.json').read_text())
    if not meta.get('complete'):
        raise ValueError(f'Incomplete recording: {path}')
    trajectory = np.load(path / 'trajectory.npz')
    n = len(trajectory['state'])
    if n == 0 or n != meta['frames'] or trajectory['action'].shape != (n, 6):
        raise ValueError(f'Invalid trajectory lengths: {path}')
    if not np.isfinite(trajectory['state']).all() or not np.isfinite(trajectory['action']).all():
        raise ValueError(f'Non-finite trajectory: {path}')
    for camera in ('top', 'wrist'):
        reader = imageio.get_reader(str(path / (camera + '.mp4')))
        try:
            count = reader.count_frames()
        finally:
            reader.close()
        if count != n:
            raise ValueError(f'{camera} has {count} frames, expected {n}: {path}')
    return meta, trajectory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=Path(__file__).parent / 'recordings')
    parser.add_argument('--root', type=Path, required=True, help='New output dataset directory (must not exist)')
    parser.add_argument('--repo-id', required=True, help='namespace/dataset-name')
    parser.add_argument('--include-unsuccessful', action='store_true')
    parser.add_argument('--push', action='store_true', help='Explicitly upload to Hugging Face as private')
    args = parser.parse_args()
    paths = []
    for path in sorted(args.input.glob('episode_*')):
        meta, _ = validate_episode(path)
        if meta['success'] is True or args.include_unsuccessful:
            paths.append(path)
    if not paths:
        raise SystemExit('No eligible episodes. K marks a recording as successful. Use --include-unsuccessful only intentionally.')
    if args.root.exists():
        raise SystemExit('--root must be a NEW directory; existing datasets are never overwritten.')
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    names = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
    features = {
        'observation.state': {'dtype': 'float32', 'shape': (6,), 'names': names},
        'action': {'dtype': 'float32', 'shape': (6,), 'names': names},
        'observation.images.top': {'dtype': 'video', 'shape': (480, 640, 3), 'names': ['height', 'width', 'channels']},
        'observation.images.wrist': {'dtype': 'video', 'shape': (480, 640, 3), 'names': ['height', 'width', 'channels']},
    }
    dataset = LeRobotDataset.create(repo_id=args.repo_id, fps=20, root=args.root,
        robot_type='so101_sim_radians', features=features, use_videos=True)
    for path in paths:
        meta, trajectory = validate_episode(path)
        readers = {camera: imageio.get_reader(str(path / (camera + '.mp4'))) for camera in ('top', 'wrist')}
        try:
            for i in range(meta['frames']):
                dataset.add_frame({
                    'observation.state': trajectory['state'][i],
                    'action': trajectory['action'][i],
                    'observation.images.top': readers['top'].get_next_data(),
                    'observation.images.wrist': readers['wrist'].get_next_data(),
                    'task': meta['task'],
                })
            dataset.save_episode()
            print('Exported:', path.name)
        finally:
            for reader in readers.values():
                reader.close()
    if hasattr(dataset, 'finalize'):
        dataset.finalize()
    (args.root / 'SIMULATION_UNITS.json').write_text(json.dumps({
        'state_units': 'radians', 'action_units': 'radians',
        'action_semantics': 'absolute simulation actuator position targets',
        'warning': 'Not physical SO101 normalized units. Calibrate/remap before any real-robot deployment.'
    }, indent=2))
    if args.push:
        dataset.push_to_hub(private=True)
    print('Done:', args.root)


if __name__ == '__main__':
    main()
