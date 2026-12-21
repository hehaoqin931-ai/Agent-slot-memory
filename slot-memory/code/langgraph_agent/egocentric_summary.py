"""Adapt the manual Junction UI's exploration map to the actor interface.

This is geometry-assisted memory, not a map inferred from RGB by a VLM.
The renderer uses true pose and occlusion geometry, accumulates visible ground
and landmarks, and never receives a goal position or a route to the goal.
"""
from __future__ import annotations

import io
from PIL import Image


class EgocentricSummary:
    def __init__(self, env, max_pixels=512):
        from vlm_miniworld_lora_ppo.exploration_map import ExplorationMap
        self.env = env
        self.map = ExplorationMap(env.geometry, env.landmarks)
        self.max_pixels = max_pixels

    def observe(self):
        self.map.update(self.env.agent, self.env.wall_segs)
        data, extent = self.map.render_png(self.env.agent_xy, self.env.agent.dir)
        with Image.open(io.BytesIO(data)) as source:
            image = source.convert("RGB")
        # Keep multimodal prefill bounded; nearest preserves categorical colors.
        if image.width > self.max_pixels:
            image = image.resize((self.max_pixels, self.max_pixels), Image.Resampling.NEAREST)
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        return {"summary_map_png": stream.getvalue(), "summary_map": {
            "representation": "egocentric_map", "source": "geometry_assisted_visible_history",
            "through_step": int(self.env.step_count), "extent_m": float(extent),
            "width_pixels": image.width, "height_pixels": image.height,
            "source_resolution_m": 0.1,
        }}


def map_description(meta):
    return (
        "summary = egocentric exploration map (image immediately below).\n"
        f"Updated through frame {meta['through_step']}; square width = {meta['extent_m']:.1f} meters.\n"
        "The white triangle at the center is you; up is your current forward direction, "
        "right is your right, and down is behind you.\n"
        "Muted teal (RGB 89,134,124) marks ground observed during this episode. "
        "Dark blue-gray (RGB 23,32,41) means unrecorded or unknown; it does not mean a wall. "
        "Colored squares with white glyphs mark previously observed place landmarks.\n"
        "This is a geometry-assisted memory of observations through the current frame. "
        "It contains no target location or recommended route. Recorded ground is not "
        "a guarantee that the next movement is unobstructed.\n"
        "The numbered images after the map are first-person RGB observations, "
        "with executed actions and feedback between them. Use the latest RGB observation "
        "for the currently visible red cube and immediate obstacles."
    )


def attach_map(messages, paths, metadata, map_path):
    """Replace only the summary block; preserve the existing actor contract."""
    old_memory_note = (
        "The memory field is null or a summary of earlier experience. Interpret\n"
        "directional cues relative to their reference frames. Use the recent frames\n"
        "and actions to decide whether older cues still apply. last_place_hypothesis\n"
        "describes the possible location at the summary cutoff."
    )
    new_memory_note = (
        "The summary is an egocentric exploration map updated through the current\n"
        "frame. Its image and reading conventions appear before the RGB frames.\n"
        "Use the map as spatial memory and the recent RGB frames and action\n"
        "feedback to decide what is currently visible and reachable."
    )
    if old_memory_note not in messages[0]['content']:
        raise ValueError('existing actor memory paragraph changed; review map prompt binding')
    messages[0]['content'] = messages[0]['content'].replace(old_memory_note, new_memory_note, 1)
    content = messages[1]["content"]
    header = content[0]["text"]
    if "memory = null" not in header:
        raise ValueError("map summary must replace an empty structured memory")
    content[0]["text"] = header.replace("memory = null", map_description(metadata), 1)
    content.insert(1, {"type": "image"})
    return messages, [map_path, *paths]
