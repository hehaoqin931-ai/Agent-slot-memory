from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import os
import time
from collections import OrderedDict
from pathlib import Path


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=lambda x: x.tolist()))
    os.replace(temp, path)


class EpisodeArchive:
    def __init__(self, root, episode_id, cache_size=64, *, existing=False):
        if Path(episode_id).name != episode_id or episode_id in {'.', '..'}:
            raise ValueError("episode_id must be a safe filename")
        self.root = Path(root) / 'episodes' / episode_id
        if existing:
            if not self.root.is_dir():
                raise FileNotFoundError(self.root)
        else:
            self.root.mkdir(parents=True, exist_ok=False)
        # Cache limit follows the actor window so a long-history prompt does not
        # re-read and re-encode every frame of the episode on each step.
        self._cache_size = max(64, int(cache_size))
        self.image_cache = {}
        # Hot-window caches so the per-step prompt builder does not re-read the
        # object-store mount for files this episode just wrote (keep bounded).
        self._observations = OrderedDict()
        self._transitions = OrderedDict()
        self._frames = OrderedDict()
        self._prompt_frames = OrderedDict()

    def observation(self, index, packet):
        from PIL import Image
        packet = copy.deepcopy(packet)
        public = packet['public']
        map_png = public.pop('summary_map_png', None)
        if map_png is not None:
            path = self.root / 'summary_maps' / f'{index:06d}.png'
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(map_png)
            public['summary_map_path'] = str(path.resolve())
            public['summary_map_sha256'] = hashlib.sha256(map_png).hexdigest()
        image = public.pop('frame', None)
        if image is not None:
            path = self.root / 'frames' / f'{index:06d}.png'
            path.parent.mkdir(exist_ok=True)
            buffer = io.BytesIO()
            Image.fromarray(image).save(buffer, format='PNG')
            data = buffer.getvalue()
            path.write_bytes(data)
            public['frame_path'] = str(path.resolve())
            public['frame_sha256'] = hashlib.sha256(data).hexdigest()
            self._remember(self._frames, index, image, self._cache_size)
        write_json(self.root / 'observations' / f'{index:06d}.json', packet)
        self._remember(self._observations, index, packet, self._cache_size)
        return public

    @staticmethod
    def _remember(cache, index, value, limit):
        cache[index] = value
        while len(cache) > limit:
            cache.popitem(last=False)

    def read_observation(self, index):
        cached = self._observations.get(index)
        if cached is not None:
            return cached
        return json.loads((self.root / 'observations' / f'{index:06d}.json').read_text())

    def frame(self, index):
        cached = self._frames.get(index)
        if cached is not None:
            return cached
        from PIL import Image
        import numpy as np
        with Image.open(self.read_observation(index)['public']['frame_path']) as image:
            return np.asarray(image.convert('RGB')).copy()

    def prompt_frames(self, start, end):
        """Frame arrays plus cached sha1 for the actor prompt window."""
        import numpy as np
        entries = []
        for index in range(start, end + 1):
            entry = self._prompt_frames.get(index)
            if entry is None:
                array = self.frame(index)
                sha1 = hashlib.sha1(np.ascontiguousarray(array, np.uint8).tobytes()).hexdigest()
                entry = (array, sha1)
                self._remember(self._prompt_frames, index, entry, self._cache_size)
            entries.append(entry)
        return entries

    def transition(self, index, data):
        path = self.root / 'transitions' / f'{index:06d}.json'
        if path.exists():
            old = json.loads(path.read_text())
            if old['action'] != data['action']:
                raise RuntimeError("recorded transition conflicts with replayed action")
            self._remember(self._transitions, index, old, self._cache_size)
            return old
        write_json(path, data)
        self._remember(self._transitions, index, data, self._cache_size)
        return data

    def read_transition(self, index):
        cached = self._transitions.get(index)
        if cached is not None:
            return cached
        return json.loads((self.root / 'transitions' / f'{index:06d}.json').read_text())

    def event(self, kind, data):
        with (self.root / 'events.jsonl').open('a') as handle:
            handle.write(json.dumps({'time': time.time(), 'kind': kind, **data},
                                    ensure_ascii=False, default=lambda x: x.tolist()) + '\n')

    def encode_images(self, messages, images):
        """Adapt existing image placeholders to HTTP without changing any prompt text."""
        encoded, audited = copy.deepcopy(messages), copy.deepcopy(messages)
        position = 0
        for message, audit in zip(encoded, audited):
            if not isinstance(message.get('content'), list):
                continue
            for i, item in enumerate(message['content']):
                if item.get('type') != 'image':
                    continue
                path = str(images[position])
                position += 1
                if path not in self.image_cache:
                    self.image_cache[path] = 'data:image/png;base64,' + base64.b64encode(Path(path).read_bytes()).decode()
                    while len(self.image_cache) > self._cache_size:
                        self.image_cache.pop(next(iter(self.image_cache)))
                message['content'][i] = {'type': 'image_url', 'image_url': {'url': self.image_cache[path]}}
                audit['content'][i] = {'type': 'image_reference', 'path': path,
                                       'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest()}
        if position != len(images):
            raise ValueError("image placeholder/reference count differs")
        return encoded, audited
