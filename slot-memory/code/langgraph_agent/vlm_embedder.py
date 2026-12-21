"""Frozen Qwen visual and text features for slot memory."""

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
from io import BytesIO
from threading import RLock

import torch
from PIL import Image
from torch.nn import functional as F


@dataclass(frozen=True)
class AlignedFeatures:
    semantic: torch.Tensor
    spatial: torch.Tensor


def canonical(semantic, spatial):
    return F.normalize(torch.cat((0.7 * semantic, 0.714 * spatial)), dim=0)


class VLMAlignedEncoder:
    def __init__(self, model_path, layer_index=12, device="cuda:0"):
        from transformers import AutoConfig, AutoModel, AutoProcessor

        config = AutoConfig.from_pretrained(model_path)
        text = config.text_config
        if not 0 <= layer_index <= text.num_hidden_layers:
            raise ValueError("encoder layer exceeds checkpoint depth")
        text.num_hidden_layers = layer_index
        if getattr(text, "layer_types", None) is not None:
            text.layer_types = text.layer_types[:layer_index]
        self.model = AutoModel.from_pretrained(
            model_path, config=config, torch_dtype=torch.bfloat16,
        ).to(device).eval().requires_grad_(False)
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.layer = layer_index
        self.device = device
        self.lock = RLock()
        rng = torch.Generator().manual_seed(20261210)
        width = text.hidden_size
        self.sem_projection = torch.linalg.qr(torch.randn(width, 256, generator=rng)).Q
        self.spatial_projection = torch.linalg.qr(torch.randn(5 * width, 256, generator=rng)).Q
        self.texts = OrderedDict()
        self.images = OrderedDict()

    @staticmethod
    def _project(value, projection):
        value = value.float().cpu()
        return F.normalize(F.layer_norm(value, value.shape) @ projection, dim=0)

    def _hidden(self, inputs):
        return self.model(**inputs, use_cache=False, output_hidden_states=True).hidden_states[self.layer][0]

    def _encode_text(self, text):
        ids = self.processor.tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids
        if not ids.numel():
            return torch.zeros(self.sem_projection.shape[1])
        ids = ids.to(self.device)
        hidden = self._hidden({"input_ids": ids}) if self.layer else self.model.get_input_embeddings()(ids)[0]
        return self._project(hidden.mean(dim=0), self.sem_projection)

    def _encode_image(self, data, task_prefix):
        with Image.open(BytesIO(data)) as image:
            rgb = image.convert("RGB")
        prompt = f"Task: {task_prefix}\n<|vision_start|><|image_pad|><|vision_end|>"
        inputs = self.processor(text=[prompt], images=[rgb], return_tensors="pt").to(self.device)
        grid = inputs["image_grid_thw"]
        if self.layer:
            hidden = self._hidden(inputs)
            patches = hidden[inputs.input_ids[0] == self.model.config.image_token_id]
        else:
            result = self.model.get_image_features(inputs.pixel_values, grid)
            features = getattr(result, "pooler_output", result)
            patches = torch.cat(features) if isinstance(features, (tuple, list)) else features
        merge = self.model.config.vision_config.spatial_merge_size
        _, height, width = grid[0].tolist()
        view = patches.reshape(height // merge, width // merge, -1)
        h, w = view.shape[:2]
        center = view[h // 4:max(h // 4 + 1, (3 * h + 3) // 4),
                      w // 4:max(w // 4 + 1, (3 * w + 3) // 4)]
        regions = (view[:, :max(1, w // 2)], center, view[:, w // 2:],
                   view[:max(1, h // 2)], view[h // 2:])
        semantic = self._project((view.mean((0, 1)) + center.mean((0, 1))) / 2, self.sem_projection)
        spatial = self._project(torch.cat([region.mean((0, 1)) for region in regions]),
                                self.spatial_projection)
        return AlignedFeatures(semantic, spatial)

    @torch.no_grad()
    def encode_text_semantic(self, text):
        with self.lock:
            if text not in self.texts:
                self.texts[text] = self._encode_text(text)
                if len(self.texts) > 8192:
                    self.texts.popitem(last=False)
            self.texts.move_to_end(text)
            return self.texts[text]

    def encode_text_full(self, text):
        semantic = self.encode_text_semantic(text)
        return torch.cat((semantic, torch.zeros_like(semantic)))

    @torch.no_grad()
    def encode_observation(self, image_path, text="", task_prefix=""):
        if image_path is None:
            semantic = self.encode_text_semantic(text)
            return AlignedFeatures(semantic, torch.zeros_like(semantic))
        # Cache by compact digest. Keep image bytes outside the cache keys.
        data = image_path.read_bytes()
        key = (hashlib.sha256(data).digest(), task_prefix)
        with self.lock:
            if key not in self.images:
                self.images[key] = self._encode_image(data, task_prefix)
                if len(self.images) > 8192:
                    self.images.popitem(last=False)
            self.images.move_to_end(key)
            features = self.images[key]
        if text:
            semantic = F.normalize(0.7 * features.semantic + 0.3 * self.encode_text_semantic(text), dim=0)
            return AlignedFeatures(semantic, features.spatial)
        return features
