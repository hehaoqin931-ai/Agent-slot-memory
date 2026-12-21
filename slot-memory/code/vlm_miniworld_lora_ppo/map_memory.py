"""Immutable PNG snapshots for geometry-assisted PPO memory.

No goal coordinates, geometry object, or live renderer enter a policy history.
The PNG bytes and scalar reading conventions freeze the decision-time map.
"""
from __future__ import annotations

import hashlib
import io
import numpy as np
from PIL import Image


def is_map_memory(value):
    return isinstance(value, dict) and value.get('representation') == 'egocentric_map'


def snapshot_packet(packet):
    return {**packet['summary_map'], 'png': bytes(packet['summary_map_png'])}


def metadata(snapshot):
    return {key: value for key, value in snapshot.items() if key != 'png'}


def digest(snapshot):
    return hashlib.sha256(snapshot['png']).hexdigest()


def pixels(snapshot):
    with Image.open(io.BytesIO(snapshot['png'])) as image:
        array = np.asarray(image.convert('RGB')).copy()
    if array.shape[:2] != (snapshot['height_pixels'], snapshot['width_pixels']):
        raise ValueError('map PNG dimensions differ from snapshot metadata')
    return array


def protocol_history(history, cfg):
    """Largest supported synthetic map for preflight/fixed reload probes."""
    if cfg.memory_mode != 'egocentric_map':
        return history
    frames, actions, feedbacks, _, first = history
    t = first + len(frames) - 1
    side = cfg.map_max_pixels
    image = Image.new('RGB', (side, side), (23, 32, 41))
    stream = io.BytesIO()
    image.save(stream, format='PNG')
    snapshot = {'representation': 'egocentric_map',
                'source': 'synthetic_protocol_probe', 'through_step': t,
                'extent_m': 60.0, 'width_pixels': side, 'height_pixels': side,
                'source_resolution_m': .1, 'png': stream.getvalue()}
    return frames, actions, feedbacks, snapshot, first


def memory_contract(cfg):
    result = {'memory_mode': cfg.memory_mode}
    if cfg.memory_mode == 'egocentric_map':
        import inspect
        from langgraph_agent import egocentric_summary
        from . import exploration_map
        from pathlib import Path
        result.update(source='geometry_assisted_visible_history', map_max_pixels=cfg.map_max_pixels,
                      target_on_map=False, snapshot_format='immutable_png_and_metadata',
                      renderer_sources={module.__name__: hashlib.sha256(
                          Path(inspect.getfile(module)).read_bytes()).hexdigest()
                          for module in (egocentric_summary, exploration_map)})
    return result
