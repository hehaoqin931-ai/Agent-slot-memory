"""Capture trajectory-disjoint visual alignment probe frames from a pinned layout."""

import argparse
from dataclasses import asdict
from pathlib import Path
import random

import numpy as np
from PIL import Image

from .artifacts import write_json
from .environments import create_adapter
from .eval_diagnostics import _pose
from .navigation_slot_eval import DEFAULT_MANIFEST, episodes_for, load_manifest


def _goal_pixels(frame, domain):
    rgb = np.asarray(frame, dtype=np.int16)
    r, g, b = np.moveaxis(rgb[..., :3], -1, 0)
    if domain == 'minigrid':
        return int(((g > 80) & (g > r + 45) & (g > b + 45)).sum())
    return int(((r > 80) & (r > g + 45) & (r > b + 45)).sum())


def sample(args):
    manifest = load_manifest(args.manifest, domains=(args.environment,))
    specs = episodes_for(manifest, args.environment)
    label = 'green goal' if args.environment == 'minigrid' else 'red cube'
    rows = []
    root = args.output.parent
    for split, episodes in (('calibration', specs[::2]), ('evaluation', specs[1::2])):
        rng = random.Random(f'{args.seed}:{split}')
        frames = []
        for spec in episodes:
            adapter = create_adapter(args.environment, spec.options)
            try:
                packet = adapter.reset(asdict(spec))
                for step in range(12):
                    frame = packet['public']['frame']
                    cell, heading = _pose(args.environment, packet['audit'])
                    pixels = _goal_pixels(frame, args.environment)
                    frames.append((spec.episode_id, step, cell, heading, pixels, frame.copy()))
                    if packet.get('terminated') or packet.get('truncated'):
                        break
                    packet = adapter.step(rng.choice(('LEFT', 'RIGHT', 'FORWARD', 'FORWARD')))
            finally:
                adapter.close()
        # Retain both visible targets and background frames. A color mask is
        # an audit proxy and its pixel counts remain available for manual review.
        positive = [frame for frame in frames if frame[4] >= args.min_goal_pixels]
        negative = [frame for frame in frames if frame[4] < args.min_goal_pixels]
        if not positive or not negative or len(frames) < args.frames_per_split:
            raise ValueError(f'{split}: insufficient positive/negative frames for the requested probe')
        n_pos = max(1, min(len(positive), args.frames_per_split // 4))
        n_neg = min(len(negative), args.frames_per_split - n_pos)
        n_pos = args.frames_per_split - n_neg
        selected = rng.sample(positive, n_pos) + rng.sample(negative, n_neg)
        rng.shuffle(selected)
        for i, (eid, step, cell, heading, pixels, frame) in enumerate(selected):
            relative = Path(f'{args.output.stem}_frames') / split / f'{i:04d}.png'
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(frame).save(target)
            rows.append(dict(split=split, episode_id=eid, step=step, image=str(relative),
                             room_cell=cell, heading_quadrant=heading, goal_color_pixels=pixels,
                             visible_landmarks=[label] if pixels >= args.min_goal_pixels else []))
    write_json(args.output, {'frames': rows, 'queries': [label], 'task': f'Reach the {label}.',
                             'layout_sha256': specs[0].options['layout_sha256'],
                             'label_source': 'RGB color-mask proxy', 'seed': args.seed})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--environment', choices=('minigrid', 'miniworld'), required=True)
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20261210)
    parser.add_argument('--frames-per-split', type=int, default=200)
    parser.add_argument('--min-goal-pixels', type=int, default=12)
    args = parser.parse_args()
    if args.frames_per_split < 2 or args.min_goal_pixels < 1:
        parser.error('need at least two frames per split and a positive color threshold')
    sample(args)


if __name__ == '__main__':
    main()
