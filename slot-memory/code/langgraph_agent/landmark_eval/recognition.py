"""Isolated local-cue recognizers. No layout, position or answer at inference."""
import re
from functools import lru_cache

import numpy as np
from PIL import Image

from vlm_miniworld_lora_ppo.junction_env import PALETTE, SHAPES

COLORS = tuple(c for c, _ in PALETTE)
CODES = tuple(c+'_'+s for c in COLORS for s in SHAPES)+('none',)
VOCAB = ('Allowed colors: '+', '.join(COLORS)+'. Allowed shapes: '+', '.join(SHAPES)+
         '. Return only color_shape, for example blue_circle or gold_four_dots. '
         'Return none if the floor has no marker.')
FULL = ('Read the local floor tile at the bottom center. Ignore walls and other rooms. '+VOCAB)
CROP = ('Read the background color and the white symbol on this local floor tile. '+VOCAB)


def caption(code):
    """The text condition has explicit observable attributes, but no room or goal IDs."""
    if code == 'none':
        return 'The floor is unmarked.'
    color, shape = code.split('_', 1)
    return f'The floor is {color}. Its white symbol is a {shape.replace("_", " ")}.'


def text_prompt(description):
    return 'Read the local floor description. '+VOCAB+'\nDescription: '+description


def parse_code(raw):
    raw = raw.strip().lower()
    if raw in CODES:
        return raw
    # Never coerce prose, multiple candidates, missing fields or arbitrary synonyms.
    clean = re.sub(r'[ _-]+', '_', raw.strip('`"\' .\n'))
    return clean if clean in CODES else 'unknown'


def tile(rgb):
    h, w = rgb.shape[:2]
    if h != 224 or w != 224:
        raise ValueError('current camera calibration requires 224x224 RGB')
    return rgb[172:, 74:150]


def crop(rgb):
    # Keep aspect ratio and center-pad to a square. Never synthesize a missing symbol.
    arr = np.pad(tile(rgb), ((12, 12), (0, 0), (0, 0)), mode='edge')
    return np.asarray(Image.fromarray(arr).resize((256, 256), Image.Resampling.BICUBIC))


def mask(rgb):
    return tile(rgb).min(2) >= 225


@lru_cache(maxsize=1)
def calibrate():
    """A separate calibration scene, unrelated to any test seed. Run before opening test GL."""
    from .world import layout, marks, renderer, at
    g = layout(90731)
    markers = marks(g, 'L2')
    examples = []
    env = renderer(g, markers)
    try:
        for shape in SHAPES:
            c = next(c for c, m in markers.items() if m['shape'] == shape and m['color'] == 'blue')
            examples.append(np.stack([mask(at(env, c, h)) for h in range(4)]))
    finally:
        env.close()
        env.shadow_window.close()
    return np.stack(examples)


def color_evidence(rgb):
    patch = tile(rgb).astype(np.float32)
    palette = np.asarray([v for _, v in PALETTE])*255.
    coverage = (np.max(abs(patch[None]-palette[:, None, None, :]), axis=3) < 12).mean((1, 2))
    best = int(coverage.argmax())
    return COLORS[best], float(coverage[best])


def hybrid(rgb, raw):
    """Color from pixels only, shape from the model only. Never consult labels or shape masks."""
    color, area = color_evidence(rgb)
    result = parse_code(raw)
    name = result.split('_', 1)[1] if result not in ('unknown', 'none') else raw.strip().lower()
    name = re.sub(r'[ _-]+', '_', name.strip('`"\' .\n'))
    if area >= .25 and name in SHAPES:
        return color+'_'+name
    return result


def recognize(rgb, templates):
    color, area = color_evidence(rgb)
    white = mask(rgb)
    if area < .25:
        return ('none' if area < .03 else 'unknown'), dict(coverage=area)
    iou = (white & templates).sum((2, 3))/(white | templates).sum((2, 3)).clip(min=1)
    scores = iou.max(1)
    j, k = scores.argsort()[-2:]
    meta = dict(coverage=area, iou=float(scores[k]), margin=float(scores[k]-scores[j]))
    if scores[k] < .75 or scores[k]-scores[j] < .02:
        return 'unknown', meta
    return color+'_'+SHAPES[k], meta
