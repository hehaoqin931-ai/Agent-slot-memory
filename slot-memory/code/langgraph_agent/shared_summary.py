"""Fingerprint and reuse validated writer patches on identical observation windows."""

from dataclasses import asdict
from functools import lru_cache
import hashlib
import json


def window_digest(archive, goal, start, end):
    frames = []
    actions = []
    for step in range(start, end + 1):
        public = archive.read_observation(step)['public']
        frames.append([public.get('text') or '', public.get('frame_sha256')])
        if step > start:
            receipt = archive.read_transition(step - 1)
            feedback = public.get('feedback') or ''
            actions.append([receipt['action'], feedback, bool(receipt['terminated']),
                            bool(receipt['truncated'] or receipt.get('collector_truncated', False))])
    payload = json.dumps([archive.root.name, goal, start, end, frames, actions],
                         sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


class SummarySource:
    def __init__(self, root, cfg, manifest_sha256, scripted):
        self.root = root
        summary = json.loads((root / 'benchmark_summary.json').read_text())
        source = json.loads((root / 'run.json').read_text())['config']
        if (summary['manifest_sha256'] != manifest_sha256 or summary['scripted'] != scripted
                or summary['infra_errors'] or summary['arm'] != 'structured'
                or not cfg.uses_landmark_writer):
            raise ValueError('summary source must be a completed matched structured run')
        fields = ('slot_prompt_version', 'memory_batch', 'slot_writer_max_frames')
        if (any(source[key] != getattr(cfg, key) for key in fields)
                or source['summarizer'] != asdict(cfg.summarizer)
                or source['endpoints'][0]['policy_version'] != cfg.endpoints[0].policy_version
                or source['endpoints'][0]['model'] != cfg.endpoints[0].model):
            raise ValueError('summary source writer configuration or checkpoint differs')

    @lru_cache(maxsize=128)
    def events(self, episode_id):
        file = self.root / 'episodes' / episode_id / 'events.jsonl'
        records = (json.loads(line) for line in file.read_text().splitlines())
        return {(tuple(event['range']), event['window_sha256']): event for event in records
                if event['kind'] == 'slot_write' and 'window_sha256' in event}

    def lookup(self, episode_id, start, end, digest):
        return self.events(episode_id).get(((start, end), digest))
