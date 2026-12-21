"""Quantize visible RGB patches, a center crop, and local brightness gradients."""
from base64 import b64decode
from io import BytesIO

import numpy as np
from PIL import Image


def visual_features(image_b64):
    with Image.open(BytesIO(b64decode(image_b64))) as image:
        rgb = image.convert("RGB")
        full = np.asarray(rgb.resize((8, 8), Image.Resampling.BOX), dtype=np.int32)
        width, height = rgb.size
        center = rgb.crop((width // 4, height // 4, width * 3 // 4, height * 3 // 4))
        fovea = np.asarray(center.resize((8, 8), Image.Resampling.BOX), dtype=np.int32)
    tokens = [f"g_{i}_{r // 32}_{g // 32}_{b // 32}" for i, (r, g, b) in enumerate(full.reshape(-1, 3))]
    tokens.extend(f"f_{i}_{r // 24}_{g // 24}_{b // 24}" for i, (r, g, b) in enumerate(fovea.reshape(-1, 3)))
    gray = full.mean(-1)
    gx, gy = (np.diff(gray, axis=axis) // 24 for axis in (1, 0))
    tokens.extend(f"gx_{i}_{int(val)}" for i, val in enumerate(gx.flat))
    tokens.extend(f"gy_{i}_{int(val)}" for i, val in enumerate(gy.flat))
    return " ".join(tokens)
