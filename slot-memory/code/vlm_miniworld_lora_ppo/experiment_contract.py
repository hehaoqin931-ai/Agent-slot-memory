"""Audit metadata for the physical environment, never actor prompt input."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from .maze import MazeGeometry


def environment_contract(cfg):
    geometry = MazeGeometry(cfg)
    result = {"env": asdict(cfg), "layout_sha256": geometry.layout_sha256}
    if cfg.action_mode == "junction":
        from . import junction_env
        markers = [{"cell": list(cell), **value} for cell, value in
                   sorted(junction_env.landmark_records(geometry).items())]
        result.update(marker_count=len(markers),
                      marker_sha256=hashlib.sha256(json.dumps(
                          markers, sort_keys=True).encode()).hexdigest(),
                      renderer_sha256=hashlib.sha256(
                          Path(junction_env.__file__).read_bytes()).hexdigest())
    return result
